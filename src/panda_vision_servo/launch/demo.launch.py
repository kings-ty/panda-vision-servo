import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

PKG = 'panda_vision_servo'


def generate_launch_description():
    params = os.path.join(get_package_share_directory(PKG), 'config', 'params.yaml')
    sim_params = {
        'workspace': LaunchConfiguration('workspace'),
        'headless': ParameterValue(LaunchConfiguration('headless'), value_type=bool),
    }
    return LaunchDescription([
        DeclareLaunchArgument(
            'workspace', default_value=os.getcwd(),
            description='Absolute path of the repository root (models and mesh)'),
        DeclareLaunchArgument(
            'headless', default_value='false', description='Run without the viewer'),
        Node(package=PKG, executable='sim_node', name='sim_node', output='screen',
             parameters=[params, sim_params]),
        Node(package=PKG, executable='vision_node', name='vision_node', output='screen',
             parameters=[params]),
        Node(package=PKG, executable='servo_node', name='servo_node', output='screen',
             parameters=[params]),
    ])
