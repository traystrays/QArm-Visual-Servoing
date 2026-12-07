'''
Overview:
This file contains a class to be imported that allows for transforms between the camera and the gripper
as defined by the hand-eye calibration
'''

import numpy as np

class HandEyeTransforms():

    # To go from a point in cam frame to base frame, the full equation we want is: 
    # p_base = T_forwardkin @ T_wristrot @ T_cam2grip @ p_cam

    #region: hand-eye calibration
    #* From Hand eye calibration
    #* This should give the rotation and translation for when the wrist is fixed at angle = 0
    # Measured 2026-12-03 (windows/calibration/offline_hand_eye.py, DANIILIDIS, 9 poses,
    # factory 640x480 intrinsics = what /camera_info gives at runtime; board consistency 4.9 mm RMS, 1.14 deg).
    # Copy of ros2_ws/src/qarm_pick/config/hand_eye_intrinsic.npz.
    # Rotation Matrix (Camera to Gripper rotation)
    R_cam2EE = np.array([
        [ 0.02085166, -0.99582166, -0.08890688],
        [ 0.99974157,  0.01996276,  0.01087569],
        [-0.00905542, -0.08911068,  0.99598056]
    ])

    # Translation Vector (Gripper to Camera vector in gripper frame)
    t_cam2EE = np.array([
        [ 0.02386229],
        [-0.03797697],
        [-0.18297065]
    ])

    # endregion

    def create_tf_matrix(self, R, t):
        '''
        Create the homogenous transform matrix from the rotation matrix and translation vector
        '''
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3:] = t
        return T

    def extract_from_tf_matrix(self, T):
        '''
        Extract rotation matrix and origin vector from a homogenous transformation matrix
        '''
        p = T[0:3,3]
        R = T[0:3,0:3]

        return p, R

    def cam2grip_tf_matrix(self, wrist_phi_rad):
        '''
        Accounts for the extra rotation due to the wrist joint angle (which is between the camera and gripper)
        After this, the point will be in the EE frame, and you can use the forward kinematic function to find the position in base frame
        '''
        # =================================================================
        # Camera -> gripper/EE transform for the current wrist angle.
        #
        # The camera is on link 3, before the wrist. The course FK has T_3_4 = Rz(phi4) @ Tz(LAMBDA_3),
        # so with X = calibration result (T_4_cam at phi4 = 0):
        #   T_0_cam = T_0_3 @ Tz(LAMBDA_3) @ X                       (independent of phi4)
        #   T_4_cam = inv(T_0_4) @ T_0_cam = Rz(-phi4) @ X
        # i.e. the wrist rotation enters with a NEGATIVE angle (the handout's Rz(phi4) has the sign
        # flipped; both agree at phi4 = 0, which is all PBVS commands).

        # Extra rotation due to wrist joint angle (undo the wrist: rotate by -phi4)
        wrist_phi_rad = -wrist_phi_rad
        Rz = np.array([
            [np.cos(wrist_phi_rad), -np.sin(wrist_phi_rad), 0],
            [np.sin(wrist_phi_rad), np.cos(wrist_phi_rad), 0],
            [0, 0, 1]
        ])

        # Build the 4x4 Homogeneous Transformation Matrix
        T_z = np.eye(4)
        T_z[:3, :3] = Rz

        T_cam2EE = T_z @ self.create_tf_matrix(self.R_cam2EE, self.t_cam2EE)
        
        # =================================================================
        return T_cam2EE
        
