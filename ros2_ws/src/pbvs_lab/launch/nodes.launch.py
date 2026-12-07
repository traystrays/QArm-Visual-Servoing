import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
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

    state_machine = Node(
        package = 'pbvs_lab',
        executable = 'state_mac',
        name = 'state_machine_node',
        output = 'screen'
    )

    qarm_comm_node = Node(
        package = 'qarm_core',
        executable = 'comm_node',
        name = 'qarm_comm_node',
        output = 'screen'
    )

    # Browser view + recorder: http://localhost:8080 (pbvs_lab/web_view.py)
    web_view = Node(
        package='pbvs_lab',
        executable='web_view',
        name='web_view',
        output='screen',
        parameters=[{'topic': '/PBVS_exercise/view', 'title': 'PBVS live view', 'fps': 15.0}],
    )

    return LaunchDescription([
        web_view,
        DeclareLaunchArgument('fps', default_value='15', description='camera frame rate'),
        DeclareLaunchArgument('start_delay', default_value='6.0',
                              description='seconds between starting the camera and the other nodes'),
        DeclareLaunchArgument('target_color', default_value='blue',
                              description='colour of the target object: blue, green or red'),
        # Start the camera alone first: over usbip at USB 2 the D415 sometimes drops off the bus when
        # its stream comes up while the other nodes are starting. The rest follow once it is streaming.
        realsense_node,
        TimerAction(period=LaunchConfiguration('start_delay'),
                    actions=[qarm_comm_node, image_processor, state_machine]),
    ])