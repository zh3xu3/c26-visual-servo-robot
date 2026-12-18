#!/usr/bin/env python3
"""C26 Full Pipeline Launch — 启动完整任务链路

启动:
  1. cmd_vel_bridge (cmd_vel → STM32)
  2. full_pipeline (搜索 → 导航 → 抓取 → 返回)

用法:
  ros2 launch c26_full_pipeline.launch.py target:="red cup" server:="100.74.x.x:5555"
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # 参数
        DeclareLaunchArgument('target', default_value='red cup',
                              description='目标描述'),
        DeclareLaunchArgument('server', default_value='',
                              description='台式机 LocateAnything 服务器 (host:port)'),
        DeclareLaunchArgument('nav_model', default_value='c26_ppo_final.onnx'),
        DeclareLaunchArgument('grasp_model', default_value='grasp_actor.onnx'),
        DeclareLaunchArgument('dropoff', default_value='0.0 0.0',
                              description='放置位置 x y'),
        DeclareLaunchArgument('arm_port', default_value='/dev/ttyACM0'),
        DeclareLaunchArgument('cam_port', default_value='/dev/ttyACM1'),
        DeclareLaunchArgument('no_vision', default_value='false'),

        # 1. cmd_vel → STM32 桥接
        Node(
            package='',
            executable='python3',
            arguments=['c26_cmd_vel_bridge.py'],
            name='cmd_vel_bridge',
            output='screen',
        ),

        # 2. 完整任务管线
        Node(
            package='',
            executable='python3',
            arguments=[
                'c26_full_pipeline.py',
                '--target', LaunchConfiguration('target'),
                '--server', LaunchConfiguration('server'),
                '--nav-model', LaunchConfiguration('nav_model'),
                '--grasp-model', LaunchConfiguration('grasp_model'),
                '--arm-port', LaunchConfiguration('arm_port'),
                '--cam-port', LaunchConfiguration('cam_port'),
            ],
            name='c26_pipeline',
            output='screen',
        ),
    ])
