#!/usr/bin/env python3
"""C26 视觉抓取树莓派部署脚本

硬件:
- 树莓派 + RGB 摄像头 (夹爪末端)
- STM32 控制板 (串口通信)
- C26 机械臂: 6 DOF + 1 夹爪 (共 7 维控制)

动作空间 (7):
- [0:6]: 6 关节增量 (rad)
- [6]: 夹爪命令 (0=张开, 1=闭合)

用法:
    python deploy_visual_rpi.py --model visual_grasp_ts.pt
    python deploy_visual_rpi.py --model visual_grasp_ts.pt --serial /dev/ttyUSB0
"""
import torch
import numpy as np
import cv2
import serial
import time
import argparse


class C26VisualController:
    """C26 视觉抓取控制器"""

    def __init__(self, model_path, serial_port='/dev/ttyUSB0', baudrate=115200):
        # 加载模型
        self.device = 'cpu'
        self.model = torch.jit.load(model_path, map_location=self.device)
        self.model.eval()
        print(f'Loaded model: {model_path}')

        # 串口连接 STM32
        try:
            self.serial = serial.Serial(serial_port, baudrate, timeout=0.1)
            print(f'Connected to STM32: {serial_port}')
        except Exception as e:
            print(f'Serial connection failed: {e}')
            self.serial = None

        # 摄像头
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print('Warning: Camera not found')
            self.cap = None

        # 状态
        self.joint_angles = np.zeros(6)
        self.joint_vels = np.zeros(6)
        self.prev_action = np.zeros(7)

        # 控制参数
        self.control_rate = 20  # Hz
        self.joint_limit = 2.356  # ±135°

    def get_camera_image(self):
        """获取摄像头图像

        Returns:
            image: (3, 128, 128) tensor
        """
        if self.cap is None:
            return torch.randn(3, 128, 128)

        ret, frame = self.cap.read()
        if not ret:
            return torch.randn(3, 128, 128)

        # 预处理
        frame = cv2.resize(frame, (128, 128))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame.astype(np.float32) / 255.0

        # 转换为 tensor
        image = torch.from_numpy(frame).permute(2, 0, 1)
        return image

    def get_joint_state(self):
        """从 STM32 获取关节状态

        Returns:
            proprio: (12,) tensor
        """
        if self.serial is None:
            return torch.zeros(12)

        # 发送查询指令
        self.serial.write(b'GET_JOINTS\n')
        response = self.serial.readline().decode().strip()

        try:
            # 解析: "j1,j2,j3,j4,j5,j6,v1,v2,v3,v4,v5,v6"
            values = [float(x) for x in response.split(',')]
            if len(values) == 12:
                self.joint_angles = np.array(values[:6])
                self.joint_vels = np.array(values[6:])
        except:
            pass

        return torch.tensor(np.concatenate([self.joint_angles, self.joint_vels]),
                            dtype=torch.float32)

    def send_joint_command(self, action):
        """发送关节命令到 STM32

        Args:
            action: (7,) array [joint_deltas(6), gripper(1)]
        """
        if self.serial is None:
            return

        # 计算目标角度
        joint_delta = action[:6] * 0.05  # 缩放
        target_angles = self.joint_angles + joint_delta
        target_angles = np.clip(target_angles, -self.joint_limit, self.joint_limit)

        # 夹爪
        gripper = 1.0 if action[6] > 0 else 0.0

        # 发送指令
        cmd = f"SET_JOINTS,{','.join([f'{x:.3f}' for x in target_angles])},{gripper:.1f}\n"
        self.serial.write(cmd.encode())

    def run(self, max_steps=1000):
        """运行控制循环"""
        print('Starting control loop...')
        print(f'Rate: {self.control_rate} Hz')

        for step in range(max_steps):
            start_time = time.time()

            # 获取观测
            image = self.get_camera_image()
            proprio = self.get_joint_state()

            # 模型推理
            with torch.no_grad():
                image_batch = image.unsqueeze(0)
                proprio_batch = proprio.unsqueeze(0)
                action = self.model(image_batch, proprio_batch).squeeze(0).numpy()

            # 执行动作
            self.send_joint_command(action)

            # 显示图像
            if self.cap is not None:
                cv2.imshow('Camera', cv2.cvtColor(
                    (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8),
                    cv2.COLOR_RGB2BGR
                ))
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # 控制频率
            elapsed = time.time() - start_time
            sleep_time = max(0, 1.0 / self.control_rate - elapsed)
            time.sleep(sleep_time)

            if step % 50 == 0:
                print(f'Step {step}: action={action[:3]}...')

        self.cleanup()

    def cleanup(self):
        """清理资源"""
        if self.cap is not None:
            self.cap.release()
        if self.serial is not None:
            self.serial.close()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='C26 Visual Grasp Deployment')
    parser.add_argument('--model', required=True, help='Model path')
    parser.add_argument('--serial', default='/dev/ttyUSB0', help='Serial port')
    parser.add_argument('--baudrate', type=int, default=115200)
    parser.add_argument('--steps', type=int, default=1000)
    args = parser.parse_args()

    controller = C26VisualController(args.model, args.serial, args.baudrate)
    controller.run(args.steps)


if __name__ == '__main__':
    main()
