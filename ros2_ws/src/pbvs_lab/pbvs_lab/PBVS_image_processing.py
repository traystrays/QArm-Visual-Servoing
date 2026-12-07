# Overview:
# This node will handle everything related to the realsense camera
# It will identify the object and deproject into a 3d point, then pass this on.

import numpy as np
from cv_bridge import CvBridge
import cv2

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from image_geometry import PinholeCameraModel
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import Image
from std_msgs.msg import String




class PBVS_Img_Node(Node):

    def __init__(self):

        super().__init__("PBVS_Img_Node")
        self.bridge = CvBridge()

        # ====================
        # == Tunable Values ==
        # ====================
        self.min_camera_dist = 0.4 # minimum camera distance - D415 struggles under this distance
        self.max_camera_dist = 1 # max camera distance - distances further than this are out of arm grasp or noise

        # HSV thresholds (OpenCV hue is 0-179). Pick the target with the 'target_color' parameter:
        #   ros2 launch pbvs_lab img_proc_test.launch.py target_color:=red
        # Red wraps around hue 0/180, so it needs two ranges; the masks of all ranges are OR'ed.
        self.hsv_presets = {
            'green': [(np.array([35, 100, 100]), np.array([85, 255, 255]))],
            # Blue: hue 85-130. Tuned on the real light-blue target under the lab's warm, dim light, where it
            # reads as hue ~96-100 and V ~45-100. S >= 90 keeps the grey table, green bin and cables out.
            'blue':  [(np.array([85, 90, 30]), np.array([130, 255, 255]))],
            'red':   [(np.array([0, 120, 70]),   np.array([10, 255, 255])),
                      (np.array([170, 120, 70]), np.array([179, 255, 255]))],
        }
        self.target_color = self.declare_parameter('target_color', 'blue').value
        if self.target_color not in self.hsv_presets:
            raise ValueError(f"target_color must be one of {list(self.hsv_presets)}, got '{self.target_color}'")
        self.hsv_ranges = self.hsv_presets[self.target_color]
        self.lower_hsv, self.upper_hsv = self.hsv_ranges[0]   # template names (first range)
        self.get_logger().info(f"Tracking a {self.target_color} target")

        self.morph_kernel = np.ones((5, 5), np.uint8)   # open/close kernel for the mask
        self.min_contour_area = 300                     # px^2; smaller blobs are treated as noise

        # ===================

        #* Image streams
        self.latest_color = None
        self.latest_depth = None
        self.filtered_image = None

        self.color_sub = self.create_subscription(
            Image,
            '/camera/camera/color/image_raw',
            self.color_callback,
            10
        )
        self.depth_sub = self.create_subscription(
            Image,
            '/camera/camera/aligned_depth_to_color/image_raw',
            self.depth_callback,
            10
        )

        #* to load camera calibration values
        self.camera_model = PinholeCameraModel()
        self.camera_values_retrieved = False
        self.info_sub = self.create_subscription(
            CameraInfo,
            '/camera/camera/color/camera_info',
            self.camera_info_callback,
            10
        )

        #* Public results of image processing to topic
        self.results_pub = self.create_publisher(
            PointStamped,
            '/PBVS_exercise/img_results',
            10
        )

        #* Live view (camera + detection + mask side by side, state banner) for the web view
        # (pbvs_lab web_view node, http://localhost:8080). Published only while something subscribes.
        self.view_pub = self.create_publisher(Image, '/PBVS_exercise/view', 1)
        self.sm_status = None
        self.create_subscription(String, '/PBVS_exercise/state', self.state_callback, 10)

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

    def color_callback(self, msg):
        # Convert ROS Image to OpenCV BGR image
        self.latest_color = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.process_frames()

    def depth_callback(self, msg):
        # Convert ROS Image to 16-bit depth image (depth in millimeters)
        self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

    def display_windows(self):
        '''
        Display the frames
        '''
        if not getattr(self, 'gui_ok', True):
            return  # no display: keep processing and publishing, just don't draw
        try:
            cv2.imshow("color cam", self.latest_color)
            cv2.imshow("filtered cam", self.filtered_image)
            cv2.waitKey(1)
        except cv2.error as e:
            # e.g. no X11/Wayland display in the container ("Can't initialize GTK backend")
            self.gui_ok = False
            self.get_logger().warn(
                f"No display for OpenCV windows, running headless: {str(e).strip().splitlines()[-1]}")

    def publish_point(self, point_as_list):
        '''
        Publishes a 3D point as a PointStamped object to self.results_pub

        Inputs:
        - point_as_list: The 3D point in the camera frame as a 3 element list

        Outputs:
        - p: the same point as a PointStamped Object with the camera frame and time included
        '''
        p = PointStamped()
        p.point.x = point_as_list[0]
        p.point.y = point_as_list[1]
        p.point.z = point_as_list[2]
        p.header.frame_id = 'cam'
        p.header.stamp = self.get_clock().now().to_msg()
        self.results_pub.publish(p)

        return p

    def get_patch_median_depth(self, depth_image, center, kernel_size=5):
            """
            Calculates median depth in a k x k neighborhood around a center point.
    
            Handles boundary clipping and RealSense invalid/zero-depth dropouts.
            """
            cx, cy = int(center[0]), int(center[1])
            h, w = depth_image.shape[:2]
    
            # Half-kernel radius (e.g., radius=2 for a 5x5 patch)
            r = kernel_size // 2
    
            # Clamp slice coordinates safely within image boundaries
            y_min = max(0, cy - r)
            y_max = min(h, cy + r + 1)
            x_min = max(0, cx - r)
            x_max = min(w, cx + r + 1)
    
            patch = depth_image[y_min:y_max, x_min:x_max]
    
            # RealSense cameras assign 0 (or NaN in float conversions) to unmeasured pixels
            valid_pixels = patch[(patch > 0) & np.isfinite(patch)]
    
            if valid_pixels.size == 0:
                return 0.0 
    
            return float(np.median(valid_pixels)) / 1000.0

    def process_frames(self):
        '''
        Perform image processing
        '''

        """
        TODO: Vision & Deprojection Pipeline
        -------------------------------------------------
        You have access to:
        - self.latest_color (OpenCV BGR image)
        - self.latest_depth (16-bit depth image in millimeters)
        - self.camera_model (PinholeCameraModel with loaded calibration)
        - self.publish_point (handles conversion to a PointStamped and publishing to self.results_pub)
        Your task:
        1. Isolate the target green object in HSV space and find its centroid pixel (u, v)
        2. Extract the depth Z in meters at (u, v) from the depth frame with a small local median filter
        3. Use self.camera_model.projectPixelTo3dRay to deproject (u, v, Z) into a 3D point in the camera frame
        4. Publish the result as a PointStamped message to self.results_pub using self.publish_point

        Outputs summary:
        - Store the masked image to self.filtered_image, this will show up as a video stream in its own window
        - Published PointStamped message with self.publish_point, only if distance > self.min_camera_dist
        """

        if self.latest_color is None or self.latest_depth is None or not self.camera_values_retrieved:
            return

        det = {}    # what was found this frame, for the live view

        # --- YOUR CODE HERE ---
        # 1. Colour segmentation: blur, BGR -> HSV, threshold, morphological open (specks) + close (holes)
        blurred = cv2.GaussianBlur(self.latest_color, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lower, upper in self.hsv_ranges:
            mask |= cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel)
        self.filtered_image = cv2.bitwise_and(self.latest_color, self.latest_color, mask=mask)

        # Largest contour -> centroid from image moments (u = m10/m00, v = m01/m00)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            M = cv2.moments(c)
            if M["m00"] >= self.min_contour_area:
                u = M["m10"] / M["m00"]
                v = M["m01"] / M["m00"]
                det.update(u=u, v=v, contour=c)
                cv2.drawContours(self.filtered_image, [c], -1, (0, 0, 255), 2)
                cv2.circle(self.filtered_image, (int(u), int(v)), 5, (0, 0, 255), -1)

                # 2. Robust depth: median of valid pixels in a 5x5 patch of the aligned depth image
                # (the depth image must be the same size as the colour image for (u, v) to match)
                Z = self.get_patch_median_depth(self.latest_depth, (u, v), 5)
                det['Z'] = Z

                # 3. Deproject only inside the D415's usable range (0 = no depth measured)
                if self.min_camera_dist < Z < self.max_camera_dist:
                    point_in_cam_frame = self.deproject_pixel_to_3d_ray(u, v, Z)
                    det['point'] = point_in_cam_frame

                    # 4. Publish the 3D point (camera frame: x right, y down, z forward)
                    self.publish_point(point_in_cam_frame)
                    cv2.putText(self.filtered_image,
                                "cam xyz = ({:.3f}, {:.3f}, {:.3f}) m".format(*point_in_cam_frame),
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                else:
                    cv2.putText(self.filtered_image, f"Z = {Z:.3f} m: out of range",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        # --- END CODE ---

        self.draw_view(det)
        self.display_windows()

    def state_callback(self, msg):
        self.sm_status = msg.data

    def draw_view(self, det):
        '''
        Live view for the web page: [camera with the detection | colour mask], state on top.
        Green outline/dot = detected target, text = its depth and 3D point in the camera frame.
        '''
        if self.view_pub.get_subscription_count() == 0:
            return
        left = self.latest_color.copy()
        right = self.filtered_image if self.filtered_image is not None else np.zeros_like(left)
        font = cv2.FONT_HERSHEY_SIMPLEX

        def text(img, t, org, colour, scale=0.55):
            cv2.putText(img, t, org, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, t, org, font, scale, colour, 1, cv2.LINE_AA)

        h = left.shape[0]
        if 'u' in det:
            u, v = int(det['u']), int(det['v'])
            cv2.drawContours(left, [det['contour']], -1, (0, 255, 0), 2)
            cv2.circle(left, (u, v), 5, (0, 255, 0), -1)
            Z = det.get('Z', 0.0)
            if 'point' in det:
                x, y, z = det['point']
                text(left, f"Z = {Z:.3f} m", (u + 30, v - 24), (0, 255, 0))
                text(left, f"camera xyz = ({x:.3f}, {y:.3f}, {z:.3f}) m", (10, h - 14), (0, 255, 0))
            else:
                why = "no depth" if Z == 0 else f"{Z:.2f} m, outside {self.min_camera_dist}-{self.max_camera_dist} m"
                text(left, f"Z: {why} (point not published)", (10, h - 14), (0, 165, 255))
        else:
            text(left, f"no {self.target_color} target", (10, h - 14), (0, 0, 255))

        view = np.hstack([left, cv2.resize(right, (left.shape[1], left.shape[0]))])
        cv2.rectangle(view, (0, 0), (view.shape[1], 34), (0, 0, 0), -1)
        status = self.sm_status or "state machine not running"
        cv2.putText(view, f"PBVS  |  {status}", (8, 18), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(view, f"{self.target_color} mask", (left.shape[1] + 8, 52), font, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        self.view_pub.publish(self.bridge.cv2_to_imgmsg(view, encoding='bgr8'))

    def deproject_pixel_to_3d_ray(self, u, v, Z):
        '''
        Deproject pixel (u, v) with depth Z (meters, distance along the optical axis) to a 3D
        point in the camera frame, using the CameraInfo intrinsics and distortion.

        Note: in ROS 2 Humble, PinholeCameraModel.projectPixelTo3dRay returns a UNIT vector,
        not a ray with z = 1, so it is rescaled to z = 1 before multiplying by Z.
        '''
        u_rect, v_rect = self.camera_model.rectifyPoint((u, v))   # remove lens distortion
        ray = np.array(self.camera_model.projectPixelTo3dRay((u_rect, v_rect)))
        ray = ray / ray[2]                                          # z = 1
        return [float(ray[0] * Z), float(ray[1] * Z), float(Z)]

    

    
def main(args=None):
    rclpy.init(args=args)
    node = PBVS_Img_Node()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()