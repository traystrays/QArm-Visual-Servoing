# Overview:
# This node contains a state machine and manages QArm positioning
# using Position-Based Visual Servoing (PBVS).

import numpy as np
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from std_msgs.msg import Float64MultiArray, String, Empty
from geometry_msgs.msg import PointStamped

from .tools.kinematics import QArmUtilities
from .tools.hand_eye import HandEyeTransforms


class PBVS_State_Machine(Node):

    def __init__(self):
        super().__init__("PBVS_State_Machine_Node")

        self.QArm_kin = QArmUtilities()
        self.handeye_tf = HandEyeTransforms()

        self.img_sub = self.create_subscription(
            PointStamped,
            '/PBVS_exercise/img_results',
            self.img_results_callback,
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

        self.update_freq = 30
        self.control_timer = self.create_timer(1.0/self.update_freq, self.control_loop)

        self.state_watchdog_freq = 10
        self.stale_point_timer = self.create_timer(1.0/self.state_watchdog_freq, self.stale_buffer_watchdog)

        # One-line status for the live view (drawn by the image node, shown by web_view)
        self.status_pub = self.create_publisher(String, '/PBVS_exercise/state', 10)
        self.status_timer = self.create_timer(0.2, self.publish_status)

        # ================================
        # === Tunable Robot Parameters ===
        # ================================
        self.drop_coords = np.array([0.5, -0.2, 0.25])    # 3D coordinates to drop the object
        # Joint commands for the prone pose. Template value [0.0, -1.15, 1.25, 0.0] looks almost
        # horizontally: everything the arm can reach (x < ~0.67 m) is hidden behind the gripper at the
        # bottom of the image. [0, -37, 68, 0] deg tilts the camera down so the pick zone
        # x 0.45-0.60 m, |y| <= 0.15 m is fully in view (>= 99 px inside the image, >= 0.54 m depth).
        self.prone_pose = [0.0, -0.646, 1.187, 0.0]

        self.step_size = 0.002       # Step size (meters) per iteration
        self.survey_dist = 0.35      # Distance (m) to stop survey and switch to grab
        # Extra reach past the front face of the object to enclose it. 0.08 in the template; first
        # real picks (cube at x~0.34 m): 0.08 slightly short, 0.10 overshot by 1.5 cm, so 0.085. Override with
        # --ros-args -p grab_depth:=0.12
        self.grab_depth = float(self.declare_parameter('grab_depth', 0.085).value)

        # Gravity sag compensation for long reaches (handout hint: +0.05 m beyond 0.55 m reach).
        # Our windows/QArm_windows_server.py runs QArm_Lab_interface(calibration=True), which already
        # raises every command by -0.0128 + 0.1074 * reach (about +4.6 cm at 0.55 m).
        # On the real arm that correction is not quite enough further out: a cube at reach 0.34 m
        # was picked at the right height, but at 0.48 m the jaws dragged on the surface under it
        # (still slightly with a 0.02 m offset, so 0.03).
        # So for targets beyond sag_reach the grasp is aimed sag_offset_z higher.
        # (With the ORIGINAL Lab 3 server, calibration off, use sag_reach 0.55, sag_offset_z 0.05.)
        # Override with --ros-args -p sag_reach:=0.40 -p sag_offset_z:=0.03
        self.sag_reach = float(self.declare_parameter('sag_reach', 0.40).value)        # m, target reach
        self.sag_offset_z = float(self.declare_parameter('sag_offset_z', 0.03).value)  # m

        # Lowest grasp height (base frame {0}: bottom of the arm's base, table at z = -0.011).
        # The calibrated server stops itself below 0.011 m; keep 5 mm above that.
        self.min_grab_z = 0.016

        self.gripper_wait = Duration(seconds=1.0)   # time to let the gripper open/close
        self.hold_until = None

        self.num_obj_coords = 10                                        
        self.stale_buffer_time = Duration(seconds=0.5)                
        self.obj_coords_buffer = deque(maxlen=self.num_obj_coords)    

        # ========================================
        # === State Machine and Robot Tracking ===
        # ========================================
        self.STATE = "PRONE"

        self.is_ready = False       # True when start trigger received
        self.is_tracking = False    # True when visual tracking is active
        
        self.latest_arm_phi = None  # Live readings of arm joint positions
        self.last_phi_cmd = None    # Last commanded joint position (prevents gravity drift)

        # ============================================
        # === Sensors and Filtering Infrastructure ===
        # ============================================
        self.avg_obj_coords = None      # Last known average 3D base coordinates of object
        self.blind_grab_coords = None   # Locked grasp coordinates for blind grab
        self.last_timestamp = None      # Most recent PointStamped timestamp

        # Initial arm setup (re-sent from control_loop once the arm is connected)
        self.startup_sent = False
        self.last_prone_send = None
        self.arm_pos_cmd(self.prone_pose)
        self.open_gripper()

    def publish_status(self):
        """Publishes the state and what it is doing, e.g. 'SURVEY: tip to target 0.42 m (lock at 0.35)'."""
        fmt = lambda p: "({:.3f}, {:.3f}, {:.3f})".format(*p)
        st = self.STATE
        target = fmt(self.avg_obj_coords) if self.is_tracking and self.avg_obj_coords is not None else "not seen"
        buf = f"buffer {len(self.obj_coords_buffer)}/{self.num_obj_coords}"
        if st == "PRONE":
            info = ("trigger received, waiting for a full buffer" if self.is_ready
                    else "waiting for /start_trigger") + f"  |  target {target}  {buf}"
        elif st == "SURVEY" and self.last_phi_cmd is not None and self.avg_obj_coords is not None:
            dist = np.linalg.norm(self.avg_obj_coords - self.get_cmd_pos())
            info = f"tip to target {dist:.3f} m (locks at {self.survey_dist})  |  target {target}"
        elif st == "GRAB" and self.blind_grab_coords is not None:
            info = f"blind move to locked grab point {fmt(self.blind_grab_coords)}"
        elif st == "DROP":
            info = f"carrying to drop point {fmt(self.drop_coords)}"
        else:
            info = f"target {target}"
        msg = String()
        msg.data = f"{st}: {info}"
        self.status_pub.publish(msg)

    def trigger_callback(self, msg):
        """Arm waits prone until this trigger is called"""
        self.get_logger().info("Start trigger received!")
        self.is_ready = True

    def img_results_callback(self, point_stamped):
        '''
        Updates the target points deque and recalculates the mean
        '''
        if self.latest_arm_phi is not None:
            self.last_timestamp = Time.from_msg(point_stamped.header.stamp)

            # =========================================================================
            # TODO: Transform Camera Point to Robot Base Frame
            # -------------------------------------------------------------------------
            # Given point_stamped in camera frame:
            # 1. Convert to 4x1 homogeneous coordinate vector: [x, y, z, 1.0]
            # 2. Get Camera -> Gripper transform: self.handeye_tf.cam2grip_tf_matrix(...)
            #    (Note: joint 4 / wrist angle is self.latest_arm_phi[3])
            # 3. Get Gripper -> Base transform: self.QArm_kin.forward_kinematics(self.latest_arm_phi)
            # 4. Chain transforms: p_base = T_grip2base @ T_cam2grip @ p_cam
            # 5. Append resulting 3D coordinates (first 3 elements) to self.obj_coords_buffer
            # =========================================================================

            # --- YOUR CODE HERE ---
            # 1. Homogeneous point in the camera frame
            p_cam = np.array([point_stamped.point.x,
                              point_stamped.point.y,
                              point_stamped.point.z,
                              1.0])

            # 2. Camera -> gripper (hand-eye calibration, corrected for the wrist angle phi4)
            T_cam2grip = self.handeye_tf.cam2grip_tf_matrix(self.latest_arm_phi[3])

            # 3. Gripper -> base (forward kinematics at the measured joint angles)
            T_grip2base = self.QArm_kin.forward_kinematics(self.latest_arm_phi)

            # 4. Chain: p_base = T_grip2base @ T_cam2grip @ p_cam
            p_base = T_grip2base @ T_cam2grip @ p_cam

            # 5. Keep (X, Y, Z) in the rolling buffer
            self.obj_coords_buffer.append(p_base[:3])
            # --- END CODE ---

            if len(self.obj_coords_buffer) > 0:
                # Median (per axis), as the handout describes: robust to single bad depth readings
                self.avg_obj_coords = np.median(np.array(self.obj_coords_buffer), axis=0)
                self.is_tracking = True

    def stale_buffer_watchdog(self):
        """Continuously checks if target was lost. Clears buffer and resets tracking flag."""
        if self.last_timestamp is None:
            return

        now = self.get_clock().now()
        if (now - self.last_timestamp) > self.stale_buffer_time:
            if self.is_tracking:
                self.get_logger().warn('Target lost: clearing buffer.')
                self.obj_coords_buffer.clear()
                self.is_tracking = False

    def update_arm_pos(self, msg):
        """Stores live QArm joint position data"""
        self.latest_arm_phi = np.array(msg.data)

    def get_ray(self, start_pos, end_pos):
        """Returns unit vector along ray and Euclidean distance"""
        ray = end_pos - start_pos
        ray_len = np.linalg.norm(ray)
        if ray_len < 1e-9:
            return np.zeros(3), 0.0
        return ray / ray_len, ray_len

    def get_step(self, unit_ray, gripper_pos_3d, step_size):
        """Returns new arm joint angles to complete a step along unit_ray"""
        new_pos_3d = gripper_pos_3d + unit_ray * step_size
        _, new_gripper_phi = self.QArm_kin.inverse_kinematics(new_pos_3d, 0, self.latest_arm_phi)
        if np.linalg.norm(new_gripper_phi) == 0:
            return np.array(self.prone_pose)
        return new_gripper_phi

    def step_towards(self, target_coords):
        """Helper: steps commanded position towards target_coords and returns remaining distance."""
        t = self.get_cmd_pos()
        unit_ray, dist = self.get_ray(t, target_coords)
        if dist < 1e-6:
            return dist  # already there (also avoids dividing by zero in get_ray)
        # never step past the target (prevents jitter once within one step of it)
        new_phi = self.get_step(unit_ray, t, min(self.step_size, dist))
        self.arm_pos_cmd(new_phi.tolist())
        return dist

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
        """Publishes a joint position command and records self.last_phi_cmd"""
        self.last_phi_cmd = phi
        msg = Float64MultiArray()
        msg.data = phi
        self.arm_pos_cmd_pub.publish(msg)

    def is_target_tracking_stable(self):
        """Returns True if self.obj_coords_buffer is full"""
        return len(self.obj_coords_buffer) >= self.obj_coords_buffer.maxlen

    def get_gripper_pos(self):
        """Returns actual measured gripper position in base coordinates"""
        T = self.QArm_kin.forward_kinematics(self.latest_arm_phi)
        t, _ = self.handeye_tf.extract_from_tf_matrix(T)
        return t

    def get_cmd_pos(self):
        """Returns commanded gripper position in base coordinates"""
        T = self.QArm_kin.forward_kinematics(self.last_phi_cmd)
        t, _ = self.handeye_tf.extract_from_tf_matrix(T)
        return t

    def coords_reached(self, desired_coords, xy_thresh=0.04, z_thresh=0.15):
        """Returns True if current gripper position is within tolerances of desired_coords."""
        t = self.get_gripper_pos()
        return (np.linalg.norm(desired_coords[:2] - t[:2]) < xy_thresh) and (abs(desired_coords[2] - t[2]) < z_thresh)

    def control_loop(self):
        """
        =========================================================================
        TODO: Implement the PBVS State Machine Transitions
        -------------------------------------------------------------------------
        States:
        - PRONE:
            Wait until self.is_ready is True and self.is_target_tracking_stable().
            When met, transition to 'SURVEY'.

        - SURVEY:
            Step towards self.avg_obj_coords using self.step_towards(...)
            When distance <= self.survey_dist and self.is_target_tracking_stable():
              1. Compute self.blind_grab_coords (see gravity sag / grab depth hint below).
              2. Transition to 'GRAB'.

        - GRAB:
            Step towards self.blind_grab_coords using self.step_towards(...).
            When self.coords_reached(self.blind_grab_coords):
              1. Close the gripper using self.close_gripper().
              2. Transition to 'DROP'.

        - DROP:
            Step towards self.drop_coords using self.step_towards(...).
            When self.coords_reached(self.drop_coords):
              1. Open the gripper using self.open_gripper().
              2. Return to 'PRONE' by commanding self.prone_pose.
              3. Reset self.is_ready = False.
        =========================================================================
        """

        # === START YOUR CODE ===
        if self.latest_arm_phi is None:
            # No joint readings from qarm_comm_node yet: nothing can be transformed or checked
            self.get_logger().info("Waiting for /QArm_core_func/read_pos ...", throttle_duration_sec=2.0)
            return

        if not self.startup_sent:
            # The prone/open commands from __init__ are usually published before qarm_comm_node is
            # connected and get lost. Joint readings now prove the link is up, so send them again.
            self.arm_pos_cmd(self.prone_pose)
            self.open_gripper()
            self.startup_sent = True
            self.get_logger().info("Arm connected: moving to PRONE. Send /start_trigger to pick.")
            return

        now = self.get_clock().now()
        if self.hold_until is not None and now < self.hold_until:
            return  # let the gripper finish opening/closing before moving on
        self.hold_until = None

        if self.STATE == "PRONE":
            # Keep re-sending the prone pose while waiting (1 Hz): a single command can be lost while
            # ROS is still connecting publishers and subscribers. Same target, so the arm doesn't jump.
            if not self.is_ready and (self.last_prone_send is None or
                                      (now - self.last_prone_send) > Duration(seconds=1.0)):
                self.arm_pos_cmd(self.prone_pose)
                self.last_prone_send = now

            # While waiting, report where the target is in the BASE frame (check against a ruler
            # before triggering: x forward from the base, y to the left, z up, metres)
            if self.is_tracking and self.avg_obj_coords is not None:
                self.get_logger().info(
                    f"PRONE: target in base frame x={self.avg_obj_coords[0]:.3f} y={self.avg_obj_coords[1]:.3f} "
                    f"z={self.avg_obj_coords[2]:.3f} m (buffer {len(self.obj_coords_buffer)}/{self.num_obj_coords})",
                    throttle_duration_sec=1.0)

            # Wait for the start trigger AND a full buffer of target readings
            if self.is_ready and self.is_target_tracking_stable():
                self.get_logger().info(f"PRONE -> SURVEY, target at {np.round(self.avg_obj_coords, 3)}")
                self.STATE = "SURVEY"

        elif self.STATE == "SURVEY":
            if not self.is_tracking or self.avg_obj_coords is None:
                # Target lost (watchdog cleared the buffer): hold position until it is seen again
                self.get_logger().warn("SURVEY: target lost, holding", throttle_duration_sec=1.0)
                return

            # Distance from the gripper tip to the (live, median-filtered) target
            dist = np.linalg.norm(self.avg_obj_coords - self.get_cmd_pos())

            if dist > self.survey_dist:
                # Still far: take one step towards the target, re-estimated every frame
                self.step_towards(self.avg_obj_coords)

            elif self.is_target_tracking_stable():
                # Close enough with a full buffer: lock in the grasp point. From here the camera
                # is too close for depth (< 0.4 m), so the grab is blind.
                target = self.avg_obj_coords.copy()

                # Push past the detected FRONT surface, horizontally, along the base -> object direction
                horiz = np.array([target[0], target[1], 0.0])
                grab_offset = horiz / np.linalg.norm(horiz) * self.grab_depth

                # Gravity sag: the arm droops ~4-5 cm on long reaches, so aim higher
                if np.linalg.norm(target[:2]) > self.sag_reach:
                    grab_offset[2] = self.sag_offset_z

                self.blind_grab_coords = target + grab_offset
                self.blind_grab_coords[2] = max(self.blind_grab_coords[2], self.min_grab_z)

                self.get_logger().info(
                    f"SURVEY -> GRAB, target {np.round(target, 3)}, "
                    f"grab at {np.round(self.blind_grab_coords, 3)}")
                self.STATE = "GRAB"

        elif self.STATE == "GRAB":
            # Move (blind) to the locked grasp coordinates, then close the gripper
            self.step_towards(self.blind_grab_coords)
            if self.coords_reached(self.blind_grab_coords):
                self.close_gripper()
                self.hold_until = now + self.gripper_wait
                self.get_logger().info("GRAB -> DROP, gripper closed")
                self.STATE = "DROP"

        elif self.STATE == "DROP":
            # Carry the object to the drop point, then release and go back to prone
            self.step_towards(self.drop_coords)
            if self.coords_reached(self.drop_coords):
                self.open_gripper()
                self.hold_until = now + self.gripper_wait
                self.arm_pos_cmd(self.prone_pose)
                self.obj_coords_buffer.clear()      # forget old readings taken before the pick
                self.is_tracking = False
                self.blind_grab_coords = None
                self.is_ready = False
                self.get_logger().info("DROP -> PRONE, object released. Send /start_trigger for the next pick.")
                self.STATE = "PRONE"

        # === END CODE ===

        else:  # Safety fallback
            self.get_logger().info("Unknown state, resetting to PRONE")
            self.is_ready = False
            self.arm_pos_cmd(self.prone_pose)
            self.open_gripper()
            self.STATE = "PRONE"

def main(args=None):
    rclpy.init(args=args)
    node = PBVS_State_Machine()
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
