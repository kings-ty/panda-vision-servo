"""R1: sim_node + sorter_node. ros2 launch panda_core_ros sort.launch.py seeds:=9600:10 mu:=0.2
strategies:=early_max_tare,fixed_gentle out:=/out/ros_rows.json"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in
            (("seeds", "9600:10"), ("mu", "0.2"), ("strategies", "early_max_tare,fixed_gentle"),
             ("out", "/out/ros_rows.json"))]
    sim = Node(package="panda_core_ros", executable="sim_node", output="screen")
    sorter = Node(package="panda_core_ros", executable="sorter_node", output="screen",
                  parameters=[{k: LaunchConfiguration(k) for k in ("seeds", "out", "strategies")} |
                              {"mu": LaunchConfiguration("mu")}])
    stop = RegisterEventHandler(OnProcessExit(target_action=sorter, on_exit=[EmitEvent(event=Shutdown())]))
    return LaunchDescription(args + [sim, sorter, stop])
