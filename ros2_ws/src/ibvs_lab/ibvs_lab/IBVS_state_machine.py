import numpy as np
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from std_msgs.msg import Float64MultiArray
from std_msgs.msg import String
from std_msgs.msg import Int32
from geometry_msgs.msg import PointStamped
from image_geometry import PinholeCameraModel
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Empty

from .tools.kinematics import QArmUtilities
from .tools.hand_eye import HandEyeTransforms
from .tools.ibvs_helper import IBVS_Helper

class IBVS_State_Machine(Node):

    def __init__(self):
        super().__init__("IBVS_State_Machine_Node")

        self.QArm_kin = QArmUtilities()
        self.handeye_tf = HandEyeTransforms()
        self.helper = IBVS_Helper()

        self.camera_model = PinholeCameraModel()
        self.camera_values_retrieved = False
        self.info_sub = self.create_subscription(
            CameraInfo,
            '/camera/camera/color/camera_info',
            self.camera_info_callback,
            10
        )

        self.img_sub = self.create_subscription(
            PointStamped,
            '/IBVS_exercise/img_results',
            self.img_results_callback,
            10
        )

        self.img_area_sub = self.create_subscription(
            Int32,
            '/IBVS_exercise/img_area_results',
            self.img_area_results_callback,
            10
        )

        self.trigger_sub = self.create_subscription(
            Empty,
            'start_trigger',
            self.trigger_callback,
            10
        )

        self.arm_pos_sub = self.create_subscription(
            Float64MultiArray,
            '/QArm_core_func/read_pos',
            self.update_arm_pos,
            10
        )

        # Send a list of length 4 angles to set QArm pose
        self.arm_pos_cmd_pub = self.create_publisher(
            Float64MultiArray,
            '/QArm_core_func/pos_cmds',
            10
        )

        # Send "open" or "close" to set gripper
        self.arm_grip_cmd_pub = self.create_publisher(
            String,
            '/QArm_core_func/gripper_cmds',
            10
        )

        # TODO: Create a new topic for getting the contour area, and also create a new buffer below to store and average the value

        # TODO: Should I split the point topic into a (u, v) topic, and a Z topic so I can seperate the u, v (which I can always use) from the z (which need sto be > 0.4m)
        # This will also allow me to create a psuedo - Z value if I'm too close by estimating based on contour area.

        self.update_freq = 30
        self.control_timer = self.create_timer(1.0/self.update_freq, self.control_loop)

        self.state_watchdog_freq = 10
        self.stale_point_timer = self.create_timer(1.0/self.state_watchdog_freq, self.stale_buffer_watchdog)

        # ================================
        # === Tunable Robot Parameters ===
        # ================================
        self.drop_coords = np.array([0.5, -0.2, 0.25])    # 3D coordinates to drop the object
        # Prone pose: the template's [0, -1.15, 1.25, 0] only sees the table beyond x ~0.67 m (the
        # gripper hides the bottom of the image). This one (same as pbvs_lab) sees x 0.45-0.60 m.
        self.prone_pose = [0.0, -0.646, 1.187, 0.0]

        # Goal features s* = [x, y, Z] (normalized image coords + depth of the target).
        # The template used x = y = 0 (target in the image centre), but our camera is ~4 cm off the
        # jaw axis, so a centred target would miss the jaws. Instead the goals come from the hand-eye
        # calibration. GRAB = where the target is, in the camera, when it sits between the jaws:
        # grasp_point in the gripper frame {4} (origin at the FK tip). Its default is where the cube
        # was in pbvs_lab's working picks (FK tip 7 cm past the cube centre horizontally, cube at
        # x 0.45-0.55 m): about (-0.05, 0, -0.05) in {4}, within +-1 cm over the workspace.
        # SURVEY = further out along the approach axis z4, at depth survey_depth; GRAB servos on along
        # the same line towards depth pregrasp_depth.
        #
        # The final grasp cannot be image-based: with the cube between the jaws it projects below the
        # bottom of the image (the gripper hides it). So once the depth reading becomes invalid during
        # GRAB (camera closer than min_camera_dist), the cube's base-frame position from the last
        # valid depth readings is locked and the jaws make a short straight blind move onto it
        # (BLIND state, same recipe and tuning as pbvs_lab's blind grab), then close.
        self.grasp_point = np.array(self.declare_parameter('grasp_point', [-0.05, 0.0, -0.048]).value,
                                    dtype=float)
        self.survey_depth = float(self.declare_parameter('survey_depth', 0.45).value)
        self.pregrasp_depth = float(self.declare_parameter('pregrasp_depth', 0.30).value)
        self.desired_grab_xyz, self.desired_survey_xyz = self.compute_goal_features()

        # Blind grasp (BLIND state), as in pbvs_lab: the FK tip goes grab_depth past the seen front
        # face, horizontally; sag_offset_z higher beyond sag_reach; never below min_grab_z.
        # 0.085 as in pbvs_lab reached 1 cm too far here, so 0.075
        self.grab_depth = float(self.declare_parameter('grab_depth', 0.075).value)
        # sag_reach 0: the height correction applies at every reach (the grasp was too high at
        # 0.40 m as well as at 0.6 m)
        self.sag_reach = float(self.declare_parameter('sag_reach', 0.0).value)
        # 0.03 in pbvs_lab. Here, with the cube on the table at x ~0.53 m, 0.03 grasped 1.5 cm too high
        # and 0.015 still caught only the top edge of the cube, so 0.0 (the target is locked from a
        # closer depth reading, ~0.40 m, at a different arm pose than in pbvs_lab).
        # 0.0 then caught the cube's top corner (tip at the old server floor 0.011); -0.015 with the
        # lower server floor below was 5 mm too low (grasp at the -0.004 limit), so -0.007.
        self.sag_offset_z = float(self.declare_parameter('sag_offset_z', -0.007).value)
        # Lowest grasp point. The arm server rejects any command with the tip below its floor
        # (windows/qarm/QArm_calibration.py MIN_TIP_Z0, lowered from 0.011 to -0.005 = 6 mm above the
        # table), so stay just above it.
        self.min_grab_z = float(self.declare_parameter('min_grab_z', -0.0045).value)
        self.blind_step = 0.002          # m per control tick
        # Before closing, wait until the measured joints have settled (the arm lags the commands;
        # closing as soon as the last command was sent grabbed too high, especially at short reach
        # where the last part of the move is mostly downwards)
        self.settle_tol = 0.002          # rad per tick: below this the arm counts as still
        self.settle_ticks = 10           # still ticks in a row needed (~0.33 s at 30 Hz)
        self.settle_timeout = Duration(seconds=3.0)
        self.settle_start = None
        self.still_count = 0
        self.prev_meas_phi = None
        self.blind_grab_coords = None
        self.base_buffer = deque(maxlen=5)   # target in the base frame, from valid depth readings
        self.cube_base = None                # median of base_buffer
        self.error_gain = 1
        self.max_joint_step = 0.005     # rad per control tick (30 Hz): at most ~0.15 rad/s per joint

        self.step_size = 0.005      # size of steps along ray from EE origin to target point (object)
        self.survey_dist = 0.35     # distance to switch to grab state
        self.gripper_wait = Duration(seconds=1.0)   # let the gripper close/open before moving on
        # Note: At close range, larger objects will go out of frame and/or be partially obscured by the claw, which will mess with the distance estimate

        self.num_obj_coords = 3                                         # Store the last self.num_obj_coords to average
        self.stale_buffer_time = Duration(seconds = 0.5)                # number of seconds defining a tracking lost
        self.points_buffer = deque(maxlen = self.num_obj_coords)        # automatically maintains max length by dropping oldest element

        self.min_camera_dist = 0.4      # minimum camera distance - D415 struggles under this distance
        self.max_camera_dist = 2        # max camera distance - distances further than this are out of arm grasp or noise

        self.num_area = 10
        self.points_area_buffer = deque(maxlen = self.num_area)   # Running contour area values - for depth approximation

        # ========================================
        # === State Machine and Robot tracking ===
        # ========================================

        # State machine:
        #   - PRONE: curled up watching the envrionment, waiting for go command
        #   - SURVEY: Move to 0.4m away from object, observe until good distance measurement is found
        #   - GRAB: Move to object position and grab
        #   - DROP: Deposit item at drop zone
        # Then repeat
        self.STATE = "PRONE"

        self.is_ready = False       # stores if triggered yet
        self.is_tracking = False    # store if we are currently tracking an object, False if none detected for longer than self.stale_buffer_time
        
        self.latest_arm_phi = None  # to store live readings of the arm positon
        self.last_phi_cmd = None    # Store the last position commanded to move, used if we lose target lock to avoid affects of gravity skewing our position
    
        self.unit_ray = None        # stores the unit vector from the current EE position to the object position, used to step towards a destination

        # ============================================
        # === Sensors and Filtering Infrastructure ===
        # ============================================
        self.avg_obj_xyz = None             # store the last known average 3d coordinates of the object
        self.avg_obj_area = None            # store the last known average area of the object contour
        self.pre_blind_depth = None    # Stores the last known depth before a grab, corresponds with self.pre_blind_area
        self.pre_blind_area = None     # Store the last area with a known depth value, corrresponds with self.pre_blind_depth
        self.blind = False

        self.last_timestamp = None      # store most recent PointStamped message's timestamp
        self.hold_until = None          # don't move before this time (gripper closing/opening)
        self.startup_sent = False       # prone/open re-sent once the arm link is up
        self.last_prone_send = None     # PRONE re-sent at 1 Hz while waiting

        self.get_logger().info(
            f"Goal features [x, y, Z]: SURVEY {np.round(self.desired_survey_xyz, 3)}, "
            f"GRAB (pre-grasp) {np.round(self.desired_grab_xyz, 3)}, then blind grasp")

        # ==============================================
        # === Live view: goals + state for the image node ===
        # ==============================================
        # The image node draws these on the camera feed ("IBVS view" window, /IBVS_exercise/view).
        # goal_features = [survey x, y, Z, pre-grasp x, y, Z] (normalized image coords + depth).
        self.goal_pub = self.create_publisher(Float64MultiArray, '/IBVS_exercise/goal_features', 10)
        self.state_pub = self.create_publisher(String, '/IBVS_exercise/state', 10)
        self.viz_timer = self.create_timer(0.2, self.publish_viz)

        # ==================================
        # === Initial Arm Position Setup ===
        # ==================================
        self.arm_pos_cmd(self.prone_pose)
        self.open_gripper()

    def publish_viz(self):
        """Publishes the goal features and the current state for the live view (5 Hz)."""
        goals = Float64MultiArray()
        goals.data = [float(v) for v in np.concatenate([self.desired_survey_xyz, self.desired_grab_xyz])]
        self.goal_pub.publish(goals)
        state = String()
        state.data = self.STATE
        self.state_pub.publish(state)

    def compute_goal_features(self):
        '''
        Goal features [x, y, Z] for GRAB and SURVEY from the hand-eye calibration (see __init__).
        Gripper frame {4}: origin at the gripper tip (FK), z4 = approach axis.
        Camera -> gripper: p_grip = R p_cam + t, so p_cam = R^T (p_grip - t).
        '''
        R = self.handeye_tf.R_cam2EE
        t = np.asarray(self.handeye_tf.t_cam2EE, dtype=float).flatten()
        p_grasp = R.T @ (self.grasp_point - t)                            # target between the jaws
        approach = R.T @ np.array([0.0, 0.0, 1.0])                         # z4 in the camera frame

        # Same line, further out, at depth survey_depth
        s = (self.survey_depth - p_grasp[2]) / approach[2]
        p_survey = p_grasp + s * approach

        s_pre = (self.pregrasp_depth - p_grasp[2]) / approach[2]
        p_pregrasp = p_grasp + s_pre * approach

        def features(p):
            return np.array([p[0] / p[2], p[1] / p[2], p[2]])
        return features(p_pregrasp), features(p_survey)

    def trigger_callback(self, msg):
        """Arm waits prone until this trigger is called"""
        self.get_logger().info("Starting...")
        self.is_ready = True

    def img_area_results_callback(self, msg):
        '''
        Updates the target contour area deque and recalculates the median
        '''
        self.points_area_buffer.append(msg.data)
        self.avg_obj_area = np.median(self.points_area_buffer)

    def img_results_callback(self, point_stamped):
        '''
        Updates the target points deque and recalculates the median
        '''

        if self.latest_arm_phi is not None:

            self.last_timestamp = Time.from_msg(point_stamped.header.stamp)

            x, y = self.helper.pixel_to_normalized_from_model(point_stamped.point.x, point_stamped.point.y, self.camera_model)
            z = point_stamped.point.z

            if z < self.min_camera_dist or z > self.max_camera_dist:
                # No valid depth (too close, too far or a dropout): estimate it from the contour area,
                # scaled from the last reading that had a valid depth. Without one, skip the point
                # (the template appended Z = 0 here, which crashes the interaction matrix).
                if self.avg_obj_xyz is None or (self.avg_obj_area is None and self.pre_blind_area is None):
                    return
                if not self.blind:
                    self.pre_blind_area = self.avg_obj_area
                    self.pre_blind_depth = self.avg_obj_xyz[2]
                    self.blind = True
                z = self.estimate_z_by_area()
                if z is None:
                    return
            else:
                if self.STATE != "GRAB": # once blind in grab state, stay blind to prevent errors and artifacts due the close proximity
                    self.blind = False
                # Valid depth: also keep the target's base-frame position for the blind grasp
                p_cam = np.array([x * z, y * z, z, 1.0])
                T_0_cam = (self.QArm_kin.forward_kinematics(self.latest_arm_phi)
                           @ self.handeye_tf.cam2grip_tf_matrix(self.latest_arm_phi[3]))
                self.base_buffer.append((T_0_cam @ p_cam)[:3])
                self.cube_base = np.median(self.base_buffer, axis=0)

            point_detected = np.array([x, y, z])

            # self.get_logger().info(f"Point recieved: {point_detected}", throttle_duration_sec = 1.0)

            self.points_buffer.append(point_detected)
            self.avg_obj_xyz = np.median(self.points_buffer, axis = 0)
            self.is_tracking = True

    def estimate_z_by_area(self):
        """Returns an estimate of the distance based on contour area and last known values"""
        if not self.pre_blind_area or not self.avg_obj_area or not self.pre_blind_depth:
            return None
        return self.pre_blind_depth * np.sqrt(self.pre_blind_area / self.avg_obj_area)
        
    def stale_buffer_watchdog(self):
        """Continuously checks if target was lost. Clears the deque and resets self.is_tracking if so."""
        if self.last_timestamp is None:
            return

        now = self.get_clock().now()
        if (now - self.last_timestamp) > self.stale_buffer_time:
            if self.is_tracking:
                self.get_logger().warn('Target lost: clearing buffer.')
                self.points_buffer.clear()
                self.is_tracking = False
                self.points_area_buffer.clear()
                self.blind = False

        # self.get_logger().info(f"avg_coords: {self.avg_obj_xyz}; tracking: {self.is_tracking}")

    def camera_info_callback(self, msg: CameraInfo):
        '''
        Extract and save the camera calibration values from the D415
        Delete the subscriber after sincs the values are fixed
        '''

        if self.camera_values_retrieved:
            return

        # Load the message into ROS image_geometry PinholeCameraModel helper
        self.camera_model.fromCameraInfo(msg)

        # Extract intrinsic parameters directly from msg.k
        # msg.k is a 9-element array: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        K = np.array(msg.k).reshape((3, 3))
        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]

        self.get_logger().info(
            f"\n--- Camera Intrinsics Received ---"
            f"\nFocal Length (fx, fy): ({fx:.2f}, {fy:.2f})"
            f"\nPrincipal Point (cx, cy): ({cx:.2f}, {cy:.2f})"
            f"\nDistortion Model: {msg.distortion_model}"
            f"\nDistortion Coefficients (D): {msg.d}"
        )

        self.camera_values_retrieved = True

        # Optional: Unsubscribe after receiving the parameters once to save CPU
        self.destroy_subscription(self.info_sub)

    def update_arm_pos(self, msg):
        """Stores the live QArm joint position data"""
        self.latest_arm_phi = np.array(msg.data)

    def open_gripper(self):
        """Opens the gripper"""
        msg = String()
        msg.data = "open"
        self.arm_grip_cmd_pub.publish(msg)

    def close_gripper(self):
        """Closes the gripper"""
        msg = String()
        msg.data = "close"
        self.arm_grip_cmd_pub.publish(msg)

    def arm_pos_cmd(self, phi):
        '''
        Publishes a joint position command and updates self.last_phi_cmd

        Inputs:
            - phi: must be a regular python list of length 4
        '''
        self.last_phi_cmd = phi
        msg = Float64MultiArray()
        msg.data = phi
        self.arm_pos_cmd_pub.publish(msg)
    
    def get_cmd_pos(self):
        '''Position of the gripper tip for the last commanded joint angles (base frame)'''
        T = self.QArm_kin.forward_kinematics(np.asarray(self.last_phi_cmd, dtype=float))
        t, _ = self.handeye_tf.extract_from_tf_matrix(T)
        return t

    def get_gripper_pos(self):
        '''
        Returns the position of the gripper/EE in base coordinates
        '''
        T = self.QArm_kin.forward_kinematics(self.latest_arm_phi)
        t, _ = self.handeye_tf.extract_from_tf_matrix(T)
        return t

    def coords_reached(self, desired_coords, xy_thresh, z_thresh):
        '''
        Monitors movement progress. Returns true if xy and z distance thresholds are met.

        Inputs:
            - desired_coords: 3D coords of desired EE position
            - xy_thresh: acceptable distance on the xy (horizontal) plane
            - z_thresh: acceptable vertical distance

        Returns:
            - True if within thresholds, False otherwise
        '''
        t = self.get_gripper_pos()
        # self.get_logger().info(f"Current gripper pos: {t}, goal: {desired_coords}", throttle_duration_sec = 1.0)

        if(np.linalg.norm(desired_coords[:2] - t[:2]) < xy_thresh) and abs(desired_coords[2] - t[2]) < z_thresh:
            return True

        return False


    def is_target_tracking_stable(self):
        """Returns True if self.points_buffer is filled"""
        return ( len(self.points_buffer) >= self.points_buffer.maxlen )

    def phi_update(self, goal):
        """provides the change in joint angles needed to approach the (x, y, Z) goal"""
        J = self.helper.compute_task_jacobian(self.camera_model, self.latest_arm_phi, self.avg_obj_xyz[:2], self.avg_obj_xyz[2])
        delta_phi = -self.error_gain * ( np.linalg.pinv(J) @ (self.avg_obj_xyz - goal) ) * 1.0/self.update_freq
        # Velocity clamp. The template clipped each joint separately, which bends the direction of
        # the step and (in simulation) pushed the target off the bottom of the image during GRAB.
        # Scaling the whole step keeps its direction.
        biggest = np.max(np.abs(delta_phi))
        if biggest > self.max_joint_step:
            delta_phi = delta_phi * (self.max_joint_step / biggest)
        # self.get_logger().info(f"Delta Phi: {delta_phi}", throttle_duration_sec = 1.0)
        return np.append(delta_phi, [0])

    def control_loop(self):

        if self.latest_arm_phi is None:
            self.get_logger().info("Waiting for /QArm_core_func/read_pos ...", throttle_duration_sec=2.0)
            return

        if not self.startup_sent:
            # The prone/open commands from __init__ are usually published before qarm_comm_node is
            # connected and get lost: send them again now that joint readings prove the link is up.
            self.arm_pos_cmd(self.prone_pose)
            self.open_gripper()
            self.startup_sent = True
            self.get_logger().info("Arm connected: moving to PRONE. Send /start_trigger to start tracking.")
            return

        now = self.get_clock().now()
        if self.hold_until is not None and now < self.hold_until:
            return
        self.hold_until = None

        if self.STATE in ("SURVEY", "GRAB") and not self.is_tracking:
            # Target lost: hold still. The template kept stepping with the last (stale) error,
            # which drives the arm on in the same direction indefinitely.
            self.get_logger().warn(f"{self.STATE}: target lost, holding", throttle_duration_sec=1.0)
            return

        if self.STATE in ("SURVEY", "GRAB") and self.avg_obj_xyz is not None:
            goal = self.desired_survey_xyz if self.STATE == "SURVEY" else self.desired_grab_xyz
            self.get_logger().info(
                f"{self.STATE}: s = {np.round(self.avg_obj_xyz, 3)}, s* = {np.round(goal, 3)}"
                f"{' (Z from area)' if self.blind else ''}", throttle_duration_sec=1.0)

        if self.STATE == "PRONE":
            # Wait for go signal, only go when stable tracking is established
            if not self.is_ready and (self.last_prone_send is None or
                                      (now - self.last_prone_send) > Duration(seconds=1.0)):
                self.arm_pos_cmd(self.prone_pose)     # re-send at 1 Hz: one command can be lost
                self.last_prone_send = now

            if self.is_ready and self.is_target_tracking_stable():
                self.STATE = "SURVEY"
                self.get_logger().info("going to SURVEY state")
                self.is_ready = False

        elif self.STATE == "SURVEY":
            # Track the object, following at self.desired_survey_xyz, One go signal recieved, GRAB

            # phi_new = self.latest_arm_phi + self.phi_update()
            phi_new = self.last_phi_cmd + self.phi_update(self.desired_survey_xyz)
            # self.get_logger().info(f"New Phi: {phi_new}", throttle_duration_sec = 1.0)
            self.arm_pos_cmd(phi_new.tolist())

            if self.is_ready and self.is_tracking:
                self.STATE = "GRAB"
                self.get_logger().info("going to GRAB state")

        elif self.STATE == "GRAB":
            if self.blind or self.avg_obj_xyz[2] <= self.desired_grab_xyz[2] + 0.01:
                # Depth reading gone (too close) or pre-grasp reached: finish blind
                if self.cube_base is None:
                    self.get_logger().warn("GRAB: no valid depth reading of the target yet, holding",
                                           throttle_duration_sec=1.0)
                    return
                target = self.cube_base.copy()
                horiz = np.array([target[0], target[1], 0.0])
                self.blind_grab_coords = target + horiz / np.linalg.norm(horiz) * self.grab_depth
                if np.linalg.norm(target[:2]) > self.sag_reach:
                    self.blind_grab_coords[2] += self.sag_offset_z
                self.blind_grab_coords[2] = max(self.blind_grab_coords[2], self.min_grab_z)
                self.get_logger().info(f"GRAB -> BLIND: target {np.round(target, 3)}, "
                                       f"grasp at {np.round(self.blind_grab_coords, 3)}")
                self.STATE = "BLIND"
                return

            phi_new = self.last_phi_cmd + self.phi_update(self.desired_grab_xyz)
            self.arm_pos_cmd(phi_new.tolist())

        elif self.STATE == "BLIND":
            # Straight-line steps to the locked grasp point (the camera can't see the target here)
            t = self.get_cmd_pos()
            ray = self.blind_grab_coords - t
            dist = np.linalg.norm(ray)
            if dist > 1e-4:
                new_pos = t + ray / dist * min(self.blind_step, dist)
                _, phi = self.QArm_kin.inverse_kinematics(new_pos, 0, self.latest_arm_phi)
                if np.linalg.norm(phi) > 0:          # IK returns zeros when out of reach
                    self.arm_pos_cmd(np.asarray(phi).tolist())
                return

            # Last command sent: wait for the arm to actually get there and stop
            now = self.get_clock().now()
            if self.settle_start is None:
                self.settle_start = now
                self.still_count = 0
            moved = (np.inf if self.prev_meas_phi is None
                     else np.max(np.abs(self.latest_arm_phi - self.prev_meas_phi)))
            self.prev_meas_phi = self.latest_arm_phi.copy()
            self.still_count = self.still_count + 1 if moved < self.settle_tol else 0
            timed_out = (now - self.settle_start) > self.settle_timeout
            if self.still_count >= self.settle_ticks or timed_out:
                self.close_gripper()
                self.hold_until = now + self.gripper_wait   # let it close first
                self.STATE = "DROP"
                self.drop_sent = False
                self.settle_start = None
                self.prev_meas_phi = None
                self.get_logger().info(
                    f"BLIND -> DROP, gripper closed ({'timeout, ' if timed_out else ''}"
                    f"measured tip {np.round(self.get_gripper_pos(), 3)}, includes the server's sag lift)")

        elif self.STATE == "DROP":
            if not self.drop_sent:
                _, drop_phi = self.QArm_kin.inverse_kinematics(self.drop_coords, 0, self.prone_pose)
                self.arm_pos_cmd(np.asarray(drop_phi).tolist())
                self.drop_sent = True
                return

            # Wait for dropoff to be reached, then release and reset to Prone position
            if self.coords_reached(self.drop_coords, 0.04, 0.15):
                self.open_gripper()
                self.hold_until = self.get_clock().now() + self.gripper_wait
                self.STATE = "PRONE"
                self.is_ready = False
                self.blind = False
                self.points_buffer.clear()
                self.points_area_buffer.clear()
                self.base_buffer.clear()
                self.cube_base = None
                self.blind_grab_coords = None
                self.last_prone_send = None
                self.get_logger().info("going to PRONE state")

        else:
            self.get_logger().info("going to PRONE state")
            self.is_ready = False
            self.arm_pos_cmd(self.prone_pose)
            self.open_gripper()
            self.STATE = "PRONE"


def main(args=None):
    rclpy.init(args=args)
    node = IBVS_State_Machine()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()