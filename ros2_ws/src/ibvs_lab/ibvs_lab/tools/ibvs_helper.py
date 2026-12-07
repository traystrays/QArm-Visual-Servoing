import numpy as np
from .kinematics import QArmUtilities
from .hand_eye import HandEyeTransforms
from image_geometry import PinholeCameraModel

class  IBVS_Helper(QArmUtilities, HandEyeTransforms):

    def __init__(self):

        self.R_3_c = self.R_cam2EE
        self.t_3_c = self.t_cam2EE + np.array([[0.0], [0.0], [self.LAMBDA_3]])

        self.T_3_c = self.create_tf_matrix(self.R_3_c, self.t_3_c)

    def exposed_forward_kinematics(self, phi):
        """ QUANSER_ARM_FPK v 1.0 - 30th August 2020 - modified

        Returns the homogenous transformation matrices of all frames 1 through 4

        """

        # From phi space to theta space
        theta = phi.copy()
        theta[0] = phi[0]
        theta[1] = phi[1] + self.BETA - np.pi/2
        theta[2] = phi[2] - self.BETA
        theta[3] = phi[3]

        # Transformation matrices for all frames:

        # T{i-1}{i} = quanser_arm_DH(  a, alpha,  d,     theta )
        T01 = self.quanser_arm_DH(            0, -np.pi/2, self.LAMBDA_1,  theta[0] )
        T12 = self.quanser_arm_DH( self.LAMBDA_2,        0,            0,  theta[1] )
        T23 = self.quanser_arm_DH(            0, -np.pi/2,            0,  theta[2] )
        T34 = self.quanser_arm_DH(            0,        0, self.LAMBDA_3,  theta[3] )

        T02 = T01@T12
        T03 = T02@T23
        T04 = T03@T34

        # # Position of end-effector Transformation

        # # Extract the Position vector
        # # p1   = T01(1:3,4);
        # # p2   = T02(1:3,4);
        # # p3   = T03(1:3,4);
        # p4   = T04[0:3,3]

        # # Extract the Rotation matrix
        # # R01 = T01(1:3,1:3);
        # # R02 = T02(1:3,1:3);
        # # R03 = T03(1:3,1:3);
        # R04 = T04[0:3,0:3]

        return [T01, T02, T03, T04]

    # def compute_forearm_camera_jacobian(self, phi):

    #     """
    #     Calculates the 6 x 3 geometric Jacobian in Camera Frame (we ignore the wrist joint)
    #     """

    #     T_3_cam = self.T_3_c
    #     active_transforms = self.exposed_forward_kinematics(phi)[:3] # Only joints 1, 2, 3 affect the camera

    #     # Total pose of the camera in base coordinates
    #     T_0_c = active_transforms[2] @ T_3_cam
    #     T_c_0 = np.linalg.inv(T_0_c)
        
    #     # 3 joints total (Base, Shoulder, Elbow)
    #     J_c = np.zeros((6, 3))
        
    #     for i, T_0_i in enumerate(active_transforms):
    #         T_c_i = T_c_0 @ T_0_i
    #         z_i_c = T_c_i[:3, 2]     # Joint axis in cam frame
    #         p_i_c = T_c_i[:3, 3]     # Joint position in cam frame
            
    #         J_c[:3, i] = np.cross(z_i_c, -p_i_c)
    #         J_c[3:, i] = z_i_c
            
    #     # Column index 3 (Joint 4 / Wrist) remains all zeros: J_c[:, 3] = 0
    #     return J_c

    def compute_forearm_camera_jacobian(self, phi):
        """
        Calculates the 6 x 3 geometric Jacobian in Camera Frame (we ignore the wrist joint)
        """
        T_3_cam = self.T_3_c
        fk = self.exposed_forward_kinematics(phi)
        T_0_3 = fk[2]  # T03 (frame 3)

        # Total pose of the camera in base coordinates
        T_0_c = T_0_3 @ T_3_cam
        T_c_0 = np.linalg.inv(T_0_c)
        
        # Joint 1 rotates about z0 (Frame 0 = Identity)
        # Joint 2 rotates about z1 (Frame 1 = T01)
        # Joint 3 rotates about z2 (Frame 2 = T02)
        joint_transforms = [np.eye(4), fk[0], fk[1]]
        
        J_c = np.zeros((6, 3))
        
        for i, T_0_i in enumerate(joint_transforms):
            T_c_i = T_c_0 @ T_0_i
            z_i_c = T_c_i[:3, 2]     # Correct joint axis in cam frame (z0, z1, z2)
            p_i_c = T_c_i[:3, 3]     # Correct joint position in cam frame
            
            J_c[:3, i] = np.cross(z_i_c, -p_i_c)
            J_c[3:, i] = z_i_c
            
        return J_c

    def compute_interaction_matrix_3d(self, x, y, Z):
        """
        Computes the 3x6 Image Interaction Matrix (L_s) for a feature point 
        s = [x, y, Z]^T in normalized camera coordinates.
        
        Parameters:
            x (float): Normalized horizontal image coordinate (x = (u - c_x) / f_x)
            y (float): Normalized vertical image coordinate   (y = (v - c_y) / f_y)
            Z (float): Metric depth along the optical axis (in meters)
            
        Returns:
            np.ndarray: 3x6 Interaction matrix mapping camera twist [v_x, v_y, v_z, w_x, w_y, w_z]^T -> [x_dot, y_dot, Z_dot]^T
        """
        if Z <= 1e-4:
            raise ValueError("Depth Z must be strictly positive and non-zero.")

        L_s = np.array([
            [-1.0 / Z,      0.0,  x / Z,       x * y, -(1.0 + x**2),      y],
            [     0.0, -1.0 / Z,  y / Z,  1.0 + y**2,        -x * y,     -x],
            [     0.0,      0.0,   -1.0,      -y * Z,         x * Z,    0.0]
        ], dtype=np.float64)
        
        return L_s

    def pixel_to_normalized_from_model(self, u, v, model: PinholeCameraModel):
        """
        Converts pixel coordinates (u, v) to normalized coordinates (x, y)
        using a PinholeCameraModel instance.
        """
        # Option A: Direct extraction of intrinsics
        fx = model.fx()
        fy = model.fy()
        cx = model.cx()
        cy = model.cy()
        
        x = (u - cx) / fx
        y = (v - cy) / fy
        return x, y

    def compute_task_jacobian(self, cam_model, phi, normalized_pixel_coords, depth):
        J_c = self.compute_forearm_camera_jacobian(phi)
        L_s = self.compute_interaction_matrix_3d(normalized_pixel_coords[0], normalized_pixel_coords[1], depth)

        return L_s @ J_c


