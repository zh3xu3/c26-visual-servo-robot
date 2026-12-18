#!/usr/bin/env python3
"""Expand C26 xacro to flat URDF, stripping Gazebo/ros2_control plugins."""
import subprocess
import sys
import re
import os

def expand_xacro(xacro_path, output_path):
    result = subprocess.run(['xacro', xacro_path], capture_output=True, text=True)
    if result.returncode != 0:
        print(f'xacro error: {result.stderr}', file=sys.stderr)
        sys.exit(1)
    urdf = result.stdout
    urdf = re.sub(r'<gazebo[^>]*>.*?</gazebo>', '', urdf, flags=re.DOTALL)
    urdf = re.sub(r'<gazebo\s*/>', '', urdf)
    urdf = re.sub(r'<ros2_control[^>]*>.*?</ros2_control>', '', urdf, flags=re.DOTALL)
    urdf = re.sub(r'<transmission[^>]*>.*?</transmission>', '', urdf, flags=re.DOTALL)
    urdf = re.sub(r'\n\s*\n\s*\n', '\n\n', urdf)
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(urdf)
    print(f'Written to {output_path} ({len(urdf)} bytes)')

if __name__ == '__main__':
    xacro_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'assets', 'urdf', 'c26.urdf.xacro')
    output_file = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), '..', 'assets', 'urdf', 'c26_flat.urdf')
    expand_xacro(xacro_file, output_file)
