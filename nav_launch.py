"""
ROS2 launch file for drone_nav navigation stack.

Usage:
  ros2 launch drone_nav nav_launch.py sim:=true
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    sim_arg = DeclareLaunchArgument(
        "sim",
        default_value="true",
        description="Run in simulation mode",
    )
    config_arg = DeclareLaunchArgument(
        "config",
        default_value="config/default.yaml",
        description="Path to navigation config YAML",
    )

    nav_node = Node(
        package="drone_nav",
        executable="main",
        name="drone_nav",
        parameters=[{
            "sim": LaunchConfiguration("sim"),
            "config": LaunchConfiguration("config"),
        }],
        output="screen",
    )

    return LaunchDescription([
        sim_arg,
        config_arg,
        LogInfo(msg="Launching drone_nav navigation stack"),
        nav_node,
    ])
