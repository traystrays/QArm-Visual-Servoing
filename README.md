# ELEC442 QArm Project: Perception x Control

# README.md file needs to be updated - December 8, 2026
Vision-guided pick-and-place on the Quanser QArm. Two ways of locating the object are
compared with two ways of driving the arm to it:

|                                   | PBVS (move to a 3D position) | IBVS (move until the image matches) |
| --------------------------------- | ---------------------------- | ----------------------------------- |
| **A: colour + one depth value** (Lab 3) | A-PBVS                 | A-IBVS                              |
| **B: colour + point cloud**       | B-PBVS                       | B-IBVS                              |

Built from Lab 3, which is left unchanged in `ELEC442_Lab_3`.
Plan: [QArm Pick-and-Place: Perception x Control Plan](https://claude.ai/artifact/K7rxc6au2NiK8n33hEAbVe)

**Status:** all code is written and tested in simulation (48 tests, including full simulated
picks for all four combinations). The hand-eye calibration in `config/hand_eye.npz` is a
**pseudo calibration** (your Lab 3 values) until you run Step 2 on the arm. Real trials are still to do.

## File structure

```text
ELEC442-QArm/
├── README.md
├── Dockerfile, .devcontainer/        course container (ROS 2 Humble); build volumes named qarm-proj-*
├── windows/                          runs on WINDOWS with $env:QARM_PYTHON
│   ├── QArm_windows_server.py        arm server for the container (port 5005); Lab 3 + calibration on
│   ├── qarm/                         this project's copy of lab-machine-env\QArm-control
│   │   ├── QArm_functions.py         QArm_Lab_interface (used by the server and hand-eye calibration)
│   │   ├── QArm_calibration.py       sag correction + floor constants (arm SN 63954): the values used here
│   │   └── QArm_keyboard_control.py  drive the arm with the keyboard
│   ├── realsense/
│   │   └── realsense_viewer.py       live RGB + point cloud from the D415 (q to quit)
│   ├── hand_eye_calibration.py       ChArUco calibration: records poses, solves, writes config/hand_eye.npz
│   ├── solve_hand_eye.py             re-solve saved poses offline; compares 5 methods by consistency
│   ├── constants.py                  finds QArm_functions.py through QARM_LAB_ENV
│   ├── charuco_gen.py, charuco_9x5_3cm.png
│   └── calib_data/                   (created) recorded calibration poses, *.npz
├── scripts/                          plain Python, run anywhere
│   ├── analyze_trials.py             success rate + 95% CI, grasp error, cycle time; picks winners
│   └── analyze_perception.py         A vs B position error, noise, detection rate
├── data/                             (written by the nodes) trials.csv, perception_log.csv, ibvs_goal_*.npz
└── ros2_ws/src/
    ├── qarm_core/                    from Lab 3, unchanged: qarm_comm_node (TCP link to the Windows server)
    └── qarm_pick/
        ├── qarm_pick/
        │   ├── perception_node.py    nodes perception_a / perception_b
        │   ├── pick_manager.py       node pick_manager (PBVS or IBVS + state machine)
        │   ├── target_logger.py      node target_logger (offline A vs B comparison)
        │   ├── tools/                ROS-free logic, all unit-tested
        │   │   ├── kinematics.py     course FK, joint limits
        │   │   ├── ik.py             Lab 2 geometric IK, fixed (elbow 75 deg, FK reach check)
        │   │   ├── hand_eye.py       camera pose T0c = T03 Tz(lambda3) X (wrist-independent)
        │   │   ├── vision.py         perception A and B
        │   │   ├── ibvs.py           interaction matrix, camera Jacobian, control law
        │   │   ├── motion.py         joint / straight-line moves, pre-grasp pose, wrist from yaw
        │   │   └── pick_core.py      the state machine for both controllers
        │   └── sim/                  RGB-D renderer + ideal arm for testing without hardware
        ├── config/
        │   ├── hand_eye.npz          camera-to-gripper calibration (PSEUDO until Step 2)
        │   └── params.yaml           colours, survey pose, bins, speeds, IBVS gains
        ├── launch/
        │   ├── pick.launch.py        one combination: perception:=A|B control:=pbvs|ibvs
        │   └── perception_test.launch.py   A and B side by side + logger (Step 5)
        └── test/                     pytest; runs without ROS (fake rclpy)
```

## Nodes and topics

| Node | Package | Subscribes | Publishes |
| --- | --- | --- | --- |
| `realsense2_camera` | (installed) | camera over USB/IP | `/camera/camera/color/image_raw`, `/camera/camera/aligned_depth_to_color/image_raw`, `/camera/camera/color/camera_info` |
| `qarm_comm_node` | `qarm_core` | `/QArm_core_func/pos_cmds`, `/QArm_core_func/gripper_cmds` | `/QArm_core_func/read_pos` |
| `perception_a` / `perception_b` | `qarm_pick` | colour, aligned depth, camera_info, `read_pos` | `/target/info`, `/target/cam`, `/target/base`, `/target/label` |
| `pick_manager` | `qarm_pick` | `/target/info`, `/target/label`, `read_pos`, camera_info, `/start_trigger`, `/pick/teach`, `/pick/park` | `pos_cmds`, `gripper_cmds`, `/pick/state` |
| `target_logger` | `qarm_pick` | `/target_a/info`, `/target_b/info` | `data/perception_log.csv` |

`/target/info` (`Float64MultiArray`): `[u, v, area, Z, yaw, height, table_z, px, py, pz, phi1..phi4, valid]`.
It carries the object point in the camera frame together with the joint angles at that image, so
the controller never mixes an image with the wrong arm pose.

## How a pick works

1. `/start_trigger` -> the arm moves to the **survey pose** `[0, -40, 70, 0]` deg, where the camera looks
   down at the work area (r = 0.40-0.62 m, |y| <= 0.18 m).
2. 10 stable detections while still.
3. **PBVS**: steps toward the pre-grasp point (object 0.28 m along the gripper axis), re-estimating the
   target every frame, and locks it when the camera is 0.48 m away.
   **IBVS**: drives joints 1-3 until the object's image features match the goal (x*, y*, Z*).
4. Wrist turns to the object's yaw (perception B, boxes only), straight-line descent of 0.28 m along
   the gripper axis, close, lift 10 cm, carry to the bin for its colour, open, back to the survey pose.

The last 0.28 m is blind in both controllers because the D415 has no depth closer than ~0.4 m.

## Windows Python environment (one-time)

All Windows-side QArm code (this repo's `windows/` and `scripts/`, and `lab-machine-env`) uses one
conda env, `qarm`, built to match the lab PCs (Python 3.13, Quanser API, pal/hal, opencv-contrib,
pyrealsense2, pygame, numpy<2.4). From an Anaconda/Miniconda PowerShell prompt:

```powershell
cd C:\Users\Tracy\Projects\ELEC442-QArm
powershell -ExecutionPolicy Bypass -File .\setup\setup_qarm_env.ps1
```

It checks everything first, removes the stray pygame from conda `base`, creates `qarm`, verifies
every import, sets `QARM_PYTHON` to the env's python.exe, and records the package list in
`setup/qarm-installed-packages.txt`. Rebuild with `-Recreate`. Then reopen VS Code and terminals,
and select the `qarm` interpreter in `lab-machine-env` once (Python: Select Interpreter).

## Running it

### 1. Windows: arm server (keep it running)
```powershell
cd C:\Users\Tracy\Projects\ELEC442-QArm
& $env:QARM_PYTHON windows\QArm_windows_server.py
```
The server is the Lab 3 file with one change, `QArm_Lab_interface(calibration=True)`. It asks for
1 (hardware) or 0 (simulation), sends the arm to its home pose (all joints 0) on start, applies the
`QArm_calibration.py` sag correction on hardware, and stops itself if a command puts the tip below
22 mm above the table (`floor_z: 0.016` in `params.yaml` keeps 5 mm above that).
The controller and calibration values come from `windows\qarm`, not `lab-machine-env`, so edit
`windows\qarm\QArm_calibration.py` to change them. Keyboard control:
`& $env:QARM_PYTHON windows\qarm\QArm_keyboard_control.py`.
Camera check (the RealSense must be attached to Windows, not WSL):
`& $env:QARM_PYTHON windows\realsense\realsense_viewer.py`. Drag to rotate the point cloud,
wheel to zoom, `r` to reset the view, `q` to quit.
Give the RealSense (not the arm) to the container: `usbipd attach --wsl --busid <BUSID> --auto-attach`.

### 2. Container: build and test
```bash
cd /workspaces/CV_lab/ros2_ws
colcon build --symlink-install && source install/setup.bash
python3 -m pytest src/qarm_pick/test -q          # 48 tests, about 3 minutes
ros2 run qarm_pick sim_pick --control ibvs --perception B --x 0.5 --y 0.1   # one simulated pick
```

### 3. Calibrate (plan Step 2), Windows
Measure a board square with calipers and set `SQUARE_LENGTH_M` / `MARKER_LENGTH_M` in
`windows/hand_eye_calibration.py`. Stop the arm server first (both use the arm), then:
```powershell
& $env:QARM_PYTHON windows\hand_eye_calibration.py --hardware 1
```
`n` next pose, `r` record (15-20 poses), `c` solve and write `config/hand_eye.npz`.
Pass: board consistency under 5 mm RMS and 1 deg. Re-solve saved data any time with
`python windows\solve_hand_eye.py windows\calib_data\handeye_<date>.npz`.

### 4. Compare A and B on the same frames (plan Step 5)
Place the object on a taped mark with known centre (x, y, z = table + half height, e.g. 0.019 for a 6 cm object):
```bash
ros2 launch qarm_pick perception_test.launch.py tag:=pos1 gt:='[0.45, 0.10, 0.019]'
ros2 topic pub -1 /pick/park std_msgs/msg/Empty {}          # arm to the survey pose
# wait ~10 s, Ctrl+C, move the object, repeat with a new tag and gt
python3 scripts/analyze_perception.py data/perception_log.csv
```
To compare on identical frames, record a bag instead and replay it with `camera:=false comm:=false`.

### 5. Teach the IBVS goal (once per perception method)
Put the object on a mark whose true centre you measured (jog the tip onto it and read FK, Step 2.7):
```bash
ros2 launch qarm_pick pick.launch.py perception:=A control:=ibvs
ros2 topic pub -1 /pick/teach geometry_msgs/msg/Point "{x: 0.45, y: 0.0, z: 0.019}"
```
The goal is saved to `data/ibvs_goal_A.npz` and used from then on. Without it, IBVS uses a goal
computed from the hand-eye matrix (works, but loses IBVS's tolerance to calibration error).

### 6. Pick trials (plan Step 8)
```bash
ros2 launch qarm_pick pick.launch.py perception:=B control:=pbvs
ros2 topic pub -1 /start_trigger std_msgs/msg/Empty {}
```
Each pick adds a row to `data/trials.csv`. Fill in `success` (1/0), `grasp_error_mm` and, for
calibration-stress runs, `notes: stress`. Then:
```bash
python3 scripts/analyze_trials.py data/trials.csv --exclude-notes stress
```

## Check on the real arm before trials

| Setting (`params.yaml`) | Why |
| --- | --- |
| `jaw_axis` (`y`) | which tip-frame axis the jaws close along; check by turning the wrist |
| `survey_pose` | the whole work area must be in view and > 0.4 m away |
| HSV ranges | tune under your lighting |
| `bin_*` | reachable drop points away from the work area |
| `object_radius` | half the object's width (perception A's surface-to-centre offset) |

## Simulation results (pseudo calibration, 1.5 mm depth noise)

| Combination | Picks | Grasp error x-y (mm) | Grasp error z (mm) |
| --- | --- | --- | --- |
| A-PBVS | 4/5 (one target inside the reach dead zone) | 0.1-0.3 | 22-23 |
| B-PBVS | 4/5 (same target) | 1.3-1.5 | 0.5-0.6 |
| A-IBVS (computed goal) | 5/5 | 5-10 | 10-12 |
| B-IBVS (computed goal) | 5/5 | 0.4-4.1 | 1.9-3.0 |

With the hand-eye matrix deliberately off by 2 cm and 5 deg: A-PBVS 0/3 (10-12 mm, 34-39 mm in z),
B-PBVS 3/3 but ~10 mm off, A-IBVS with a taught goal 3/3 within 1.6-2.6 mm, B-IBVS taught 3/3 within 0.9-3.3 mm.
A sees the near surface, so its height is ~2 cm high; B finds the true centre. Real results will differ:
these only show the code behaves as designed.
