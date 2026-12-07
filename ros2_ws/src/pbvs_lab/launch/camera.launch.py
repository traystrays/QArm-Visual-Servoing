"""
RealSense D415 for the Lab 3 launch files, started so that it recovers by itself.

Same settings as the original include of realsense2_camera/rs_launch.py (aligned depth, synced
colour + depth, topics under /camera/camera/...), but the camera node is started directly with
respawn=True, and camera_watchdog kills it if its stream dies (the D415 sometimes drops off the
bus at stream start over usbipd / USB 2). Included by nodes.launch.py, img_proc_test.launch.py
and the ibvs_lab launch files.

    ros2 launch pbvs_lab camera.launch.py            # camera alone
    ros2 launch pbvs_lab camera.launch.py fps:=6     # lower frame rate
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    # 640x480 at `fps`: 15 by default (30 is too much for colour + depth on the USB 2 link)
    profile = PythonExpression(["'640x480x' + str(int(", LaunchConfiguration('fps'), "))"])

    camera = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        namespace='camera',
        name='camera',
        output='screen',
        parameters=[{
            'align_depth.enable': True,
            'pointcloud.enable': False,          # not used in Lab 3
            'enable_sync': True,
            'enable_infra1': False,              # infrared streams: not used; off as in rs_launch.py,
            'enable_infra2': False,              # saves USB 2 bandwidth
            'rgb_camera.color_profile': profile,
            'depth_module.depth_profile': profile,
        }],
        respawn=True,                           # restarted after camera_watchdog kills it
        respawn_delay=4.0,                      # usbipd --auto-attach needs ~2 s to re-attach
    )

    watchdog = Node(
        package='pbvs_lab',
        executable='camera_watchdog',
        name='camera_watchdog',
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('fps', default_value='15', description='camera frame rate: 6, 15 or 30'),
        camera,
        watchdog,
    ])
