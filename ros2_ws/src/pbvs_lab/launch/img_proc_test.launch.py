import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():

    # Camera: pbvs_lab/camera.launch.py = the RealSense node (640x480, aligned depth) plus a watchdog
    # that restarts it if its stream dies (it sometimes drops off USB at start-up over usbipd)
    realsense_node = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('pbvs_lab'), 'launch', 'camera.launch.py')),
        launch_arguments={'fps': LaunchConfiguration('fps')}.items()
    )

    image_processor = Node(
        package='pbvs_lab',
        executable='img_pr',
        name='image_process_node',
        output='screen',
        parameters=[{'target_color': LaunchConfiguration('target_color')}],
    )


    # Browser view + recorder: http://localhost:8080 (pbvs_lab/web_view.py)
    web_view = Node(
        package='pbvs_lab',
        executable='web_view',
        name='web_view',
        output='screen',
        parameters=[{'topic': '/PBVS_exercise/view', 'title': 'PBVS image processing', 'fps': 15.0}],
    )

    return LaunchDescription([
        web_view,
        DeclareLaunchArgument('fps', default_value='15', description='camera frame rate'),
        DeclareLaunchArgument('target_color', default_value='blue',
                              description='colour of the target object: blue, green or red'),
        realsense_node,
        image_processor,
    ])