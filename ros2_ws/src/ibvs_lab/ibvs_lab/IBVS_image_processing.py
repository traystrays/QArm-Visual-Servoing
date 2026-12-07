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
from std_msgs.msg import Int32, Float64MultiArray, String


class IBVS_Img_Node(Node):

    def __init__(self):

        super().__init__("IBVS_Img_Node")
        self.bridge = CvBridge()

        self.min_camera_dist = 0.4 # minimum camera distance - D415 struggles under this distance
        self.max_camera_dist = 1 # max camera distance - distances further than this are out of arm grasp or noise

        # HSV thresholds per target colour (OpenCV hue 0-179). Red wraps around hue 0, so it needs
        # two ranges. Choose with --ros-args -p target_color:=red (default blue; the handout uses green).
        self.hsv_presets = {
            'green': [(np.array([30, 40, 30]), np.array([90, 255, 255]))],
            # Blue: hue 85-130, S >= 90, V >= 30, same range as pbvs_lab (tuned on the real target).
            'blue':  [(np.array([85, 90, 30]), np.array([130, 255, 255]))],
            'red':   [(np.array([0, 120, 70]), np.array([10, 255, 255])),
                      (np.array([170, 120, 70]), np.array([179, 255, 255]))],
        }
        self.target_color = self.declare_parameter('target_color', 'blue').value
        if self.target_color not in self.hsv_presets:
            raise ValueError(f"target_color must be one of {list(self.hsv_presets)}")
        self.hsv_ranges = self.hsv_presets[self.target_color]

        # Smallest bounding-box area (px^2) accepted as the target. The template's 2500 only passes
        # our 3 cm cube closer than ~0.37 m; at 0.6 m it is ~950 px^2.
        self.min_area = int(self.declare_parameter('min_area', 500).value)
        self.get_logger().info(f"Tracking a {self.target_color} target (min box area {self.min_area} px^2)")

        #* Image streams
        self.latest_color = None
        self.latest_depth = None
        self.filtered_image = None
        self.filtered_image2 = None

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
            '/IBVS_exercise/img_results',
            10
        )

        self.results_area_pub = self.create_publisher(
            Int32,
            '/IBVS_exercise/img_area_results',
            10
        )

        #* Live view: camera feed with the cube (current features s) and the goals (s*) drawn on it.
        # Goals and state come from the state machine; the annotated frame is shown in the
        # "IBVS view" window and published on /IBVS_exercise/view (only while something subscribes),
        # so it can also be watched with:  ros2 run rqt_image_view rqt_image_view /IBVS_exercise/view
        self.goal_features = None       # [survey x, y, Z, pre-grasp x, y, Z]
        self.sm_state = None
        self.view_image = None
        self.create_subscription(Float64MultiArray, '/IBVS_exercise/goal_features', self.goal_callback, 10)
        self.create_subscription(String, '/IBVS_exercise/state', self.state_callback, 10)
        self.view_pub = self.create_publisher(Image, '/IBVS_exercise/view', 1)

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
            cv2.imshow("IBVS view", self.view_image if self.view_image is not None else self.latest_color)
            #cv2.imshow("LAB cam", self.filtered_image)
            cv2.imshow("HSV cam", self.filtered_image2)
            cv2.waitKey(1)
        except cv2.error as e:
            # e.g. no X11/Wayland display in the container ("Can't initialize GTK backend")
            self.gui_ok = False
            self.get_logger().warn(
                f"No display for OpenCV windows, running headless: {str(e).strip().splitlines()[-1]}")

    def publish_point(self, point_as_list, area):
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

        a = Int32()
        a.data = area 
        self.results_area_pub.publish(a)

        return p

    def process_frames(self):
        '''
        Perform image processing
        '''

        if self.latest_color is None or self.latest_depth is None or not self.camera_values_retrieved:
            return

        # --- YOUR CODE HERE ---
        

        #self.filter_image_LAB(self.latest_color)
        u, v, area = self.filter_image_HSV(self.latest_color)

        # self.get_logger().info(f"u, v: {u}, {v}")

        Z = None
        if u is not None and v is not None and area is not None:

            Z = self.get_patch_median_depth(self.latest_depth, (u, v))
            #self.get_logger().info(f"Area: {area}")
            self.publish_point([float(u), float(v), Z], area) # Make sure to check for Z limits

        # --- END CODE ---

        self.draw_view(u, v, Z)
        self.display_windows()

    def goal_callback(self, msg):
        self.goal_features = np.array(msg.data, dtype=float)

    def state_callback(self, msg):
        self.sm_state = msg.data

    def feature_to_pixel(self, x, y):
        """Normalized image coords -> pixel (same intrinsics as the state machine's conversion)."""
        m = self.camera_model
        return int(round(m.cx() + m.fx() * x)), int(round(m.cy() + m.fy() * y))

    def draw_view(self, u, v, Z):
        '''
        Live view for understanding the controller: the camera image with
          - the cube's current position s (green dot, depth below it),
          - the SURVEY goal (cyan) and the pre-grasp / GRAB goal (magenta) s*, the active one bold,
          - an arrow from s to the active goal (the image-plane error IBVS drives to zero),
          - the image centre (grey +) for reference, and the state machine's state.
        '''
        img = self.latest_color.copy()
        h, w = img.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        def text(t, org, colour, scale=0.5):
            # dark outline so the label stays readable on any background
            cv2.putText(img, t, org, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, t, org, font, scale, colour, 1, cv2.LINE_AA)
        grey, green = (160, 160, 160), (0, 255, 0)
        cyan, magenta = (255, 255, 0), (255, 0, 255)

        # Image centre (principal point): where the template aimed
        c = self.feature_to_pixel(0.0, 0.0)
        cv2.drawMarker(img, c, grey, cv2.MARKER_CROSS, 14, 1)

        # Which goal the controller is servoing on now
        state = self.sm_state or "?"
        active = {'PRONE': 0, 'SURVEY': 0, 'GRAB': 1}.get(state)   # None in BLIND / DROP

        goal_px = [None, None]
        if self.goal_features is not None and len(self.goal_features) >= 6:
            for i, (colour, name) in enumerate([(cyan, 'SURVEY'), (magenta, 'GRAB')]):
                gx, gy, gZ = self.goal_features[3 * i:3 * i + 3]
                p = self.feature_to_pixel(gx, gy)
                goal_px[i] = p
                bold = (i == active)
                cv2.drawMarker(img, p, colour, cv2.MARKER_TILTED_CROSS, 24 if bold else 14, 3 if bold else 1)
                cv2.circle(img, p, 12 if bold else 8, colour, 2 if bold else 1)
                text(f"{name} goal, Z={gZ:.2f} m", (p[0] + 18, p[1] + 5), colour)

        # The cube now, and the error vector to the active goal
        if u is not None and v is not None:
            cv2.circle(img, (int(u), int(v)), 6, green, -1)
            z_txt = f"Z={Z:.2f} m" if Z is not None and self.min_camera_dist < Z < self.max_camera_dist \
                else "Z: no depth (area estimate)"
            text(z_txt, (int(u) - 40, int(v) + 24), green)
            if active is not None and goal_px[active] is not None:
                g = goal_px[active]
                cv2.arrowedLine(img, (int(u), int(v)), g, (0, 200, 255), 2, tipLength=0.08)
                err = np.hypot(g[0] - u, g[1] - v)
                text(f"pixel error to {('SURVEY', 'GRAB')[active]} goal: {err:.0f} px", (10, h - 12),
                     (0, 200, 255), 0.6)
        else:
            text("target not detected", (10, h - 12), (0, 0, 255), 0.6)

        # State banner
        cv2.rectangle(img, (0, 0), (w, 26), (0, 0, 0), -1)
        cv2.putText(img, f"IBVS state: {state}   green = cube   cyan = SURVEY goal   magenta = GRAB goal",
                    (8, 18), font, 0.45, (255, 255, 255), 1)

        self.view_image = img
        if self.view_pub.get_subscription_count() > 0:
            self.view_pub.publish(self.bridge.cv2_to_imgmsg(img, encoding='bgr8'))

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
    
    def deproject_pixel_to_3d_ray(self, u: float, v: float, depth_in_meters: float):
        """
        Converts a 2D pixel coordinate (u, v) and depth value Z into a 3D point (X, Y, Z) 
        in the camera reference frame.
        """
        if not self.camera_values_retrieved:
            self.get_logger().warn("Camera values not loaded yet!")
            return None

        ray = self.camera_model.projectPixelTo3dRay((u, v))
        # Humble's projectPixelTo3dRay returns a UNIT ray; RealSense depth is the z distance,
        # so scale the ray to z = 1 before multiplying by depth.
        point_3d = np.array(ray) / ray[2] * depth_in_meters

        return point_3d


    def filter_image_HSV(self, img):

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # OR together the ranges for the target colour (two for red)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in self.hsv_ranges:
            mask |= cv2.inRange(hsv, lower, upper)
        output, cleaned_mask, u, v, area = self.detect_and_draw_target(img, mask, self.min_area)
        self.filtered_image2 = output

        #self.get_logger().info(f"u, v: {u}, {v}")

        return u, v, area

    def detect_and_draw_target(self, color_frame, mask, min_area=2500):
        output = color_frame.copy()
        
        # 1. Morphological clean-up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        cleaned_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel)
        
        # 2. Extract external contours
        contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        center_x, center_y = None, None
        bbox_area = None

        if contours:
            # Get the largest contour by area
            largest_cnt = max(contours, key=cv2.contourArea)
            
            # 3. Fit minimum-area bounding box
            rect = cv2.minAreaRect(largest_cnt)
            (w, h) = rect[1]
            bbox_area = int(round(w * h)) # Bounding box area
            
            if bbox_area >= min_area:
                box = cv2.boxPoints(rect)
                box = np.int32(box)
                
                # 4. Get center coordinates & depth
                center_x, center_y = int(rect[0][0]), int(rect[0][1])
                dist = self.get_patch_median_depth(self.latest_depth, (center_x, center_y))
                
                # Draw bounding box & center point
                cv2.drawContours(output, [box], 0, (0, 0, 255), 2)
                cv2.circle(output, (center_x, center_y), 4, (0, 255, 0), -1)
                
                cv2.putText(output, f"{dist}", (center_x - 40, center_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        return output, cleaned_mask, center_x, center_y, bbox_area

    
def main(args=None):
    rclpy.init(args=args)
    node = IBVS_Img_Node()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()