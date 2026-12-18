#!/usr/bin/env python3
"""
视觉目标导航：OpenMV 找目标 → 设定导航目标 → PPO 模型导航

流程:
1. 机械臂归位（摄像头朝前看）
2. OpenMV 检测目标物体（红色）
3. 根据检测结果设定导航目标
4. 启动推理导航

用法:
  python3 vision_goal_nav.py --openmv /dev/ttyACM1 --c26 /dev/ttyUSB0
"""
import argparse
import math
import os
import struct
import threading
import time

import cv2
import numpy as np
import serial


# ===== 机械臂控制 =====

class ArmController:
    """C26 机械臂控制"""
    def __init__(self, port="/dev/ttyUSB0", baud=115200):
        self.ser = serial.Serial(port, baud, timeout=0.5)
        self.ser.write(b"$DJR!")
        time.sleep(0.3)
        self.ser.read(self.ser.in_waiting)
        print(f"[Arm] Connected: {port}")

    def set_servos(self, pwms, time_ms=500):
        """设置所有舵机 PWM"""
        parts = b"".join(
            f"#{i:03d}P{max(500, min(2500, int(p))):04d}T{time_ms:04d}!".encode()
            for i, p in enumerate(pwms)
        )
        self.ser.write(b"{" + parts + b"}")

    def home(self):
        """归位：摄像头朝前看"""
        # 0=底座 1500(中)
        # 1=大臂 1500(中)
        # 2=小臂 1500(中)
        # 3=腕部 1500(中)
        # 4=夹爪 1500(开)
        # 调整这些值让摄像头朝前看
        self.set_servos([1500, 1500, 1500, 1500, 1500], time_ms=800)
        time.sleep(1.0)
        print("[Arm] Home position")

    def close(self):
        self.ser.write(b"$DJR!")
        self.ser.close()


# ===== OpenMV 摄像头 =====

class OpenMVCamera:
    """OpenMV USB 串口 JPEG 流读取"""
    def __init__(self, port="/dev/ttyACM1", baud=115200):
        self.ser = serial.Serial(port, baud, timeout=0.1)
        self.ser.reset_input_buffer()
        self._latest = None
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        time.sleep(0.5)
        print(f"[OpenMV] Connected: {port}")

    def _read_loop(self):
        while self._running:
            try:
                b = self.ser.read(1)
                if not b or b != b'\xAA':
                    continue
                raw = self.ser.read(4)
                if len(raw) < 4:
                    continue
                length = struct.unpack("<I", raw)[0]
                if length > 50000 or length < 100:
                    continue
                data = b''
                while len(data) < length:
                    chunk = self.ser.read(length - len(data))
                    if not chunk:
                        break
                    data += chunk
                if len(data) == length:
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        self._latest = img
            except Exception:
                time.sleep(0.05)

    def read(self):
        return self._latest

    def close(self):
        self._running = False
        self.ser.close()


# ===== 目标检测 =====

def detect_red_target(img):
    """检测红色目标物体，返回 (cx, cy, area) 或 None"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 红色范围（两个区间覆盖红色）
    mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
    mask = mask1 | mask2

    # 形态学去噪
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 找最大轮廓
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 200:  # 太小忽略
        return None

    M = cv2.moments(c)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy, area)


def pixel_to_goal(cx, cy, img_w, img_h, base_dist=1.5):
    """
    把像素坐标转换为导航目标 (goal_x, goal_y)

    假设摄像头朝前看：
    - cx 偏左 → 目标在机器人左边 → goal_y > 0
    - cx 偏右 → 目标在机器人右边 → goal_y < 0
    - cy 在画面内 → 目标在前方 goal_x > 0

    base_dist: 基础前进距离
    """
    # 归一化到 [-1, 1]
    nx = (cx - img_w / 2) / (img_w / 2)  # -1(左) ~ +1(右)
    ny = (cy - img_h / 2) / (img_h / 2)  # -1(上) ~ +1(下)

    # 目标在前方，横向偏移转为 y 坐标
    goal_x = base_dist * (1.0 - abs(ny) * 0.3)  # 越靠边越近
    goal_y = -nx * base_dist * 0.5  # 横向偏移

    return goal_x, goal_y


# ===== 主流程 =====

def main():
    parser = argparse.ArgumentParser(description="视觉目标导航")
    parser.add_argument("--openmv", default="/dev/ttyACM1", help="OpenMV 串口")
    parser.add_argument("--c26", default="/dev/ttyUSB0", help="C26 串口")
    parser.add_argument("--dist", type=float, default=1.5, help="默认目标距离(m)")
    parser.add_argument("--headless", action="store_true", help="无显示模式")
    args = parser.parse_args()

    # 1. 初始化
    print("=== 视觉目标导航 ===\n")
    arm = ArmController(args.c26)
    cam = OpenMVCamera(args.openmv)

    # 2. 机械臂归位
    print("\n[1] 机械臂归位...")
    arm.home()

    # 3. 寻找目标
    print("[2] 寻找目标物体（红色）...")
    print("    请在摄像头视野内放置红色目标物")

    goal_x, goal_y = None, None
    for i in range(100):  # 最多等 10 秒
        img = cam.read()
        if img is None:
            time.sleep(0.1)
            continue

        result = detect_red_target(img)
        if result:
            cx, cy, area = result
            h, w = img.shape[:2]
            goal_x, goal_y = pixel_to_goal(cx, cy, w, h, args.dist)
            print(f"    目标找到! 像素=({cx},{cy}), 面积={area:.0f}")
            print(f"    导航目标: ({goal_x:.2f}, {goal_y:.2f})")

            if not args.headless:
                cv2.circle(img, (cx, cy), 10, (0, 255, 0), 2)
                cv2.putText(img, f"Goal: ({goal_x:.2f}, {goal_y:.2f})",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Target", img)
                cv2.waitKey(2000)
                cv2.destroyAllWindows()
            break

        if not args.headless:
            cv2.imshow("Searching...", img)
            if cv2.waitKey(50) & 0xFF == ord('q'):
                break
        time.sleep(0.1)

    if goal_x is None:
        print("    未找到目标，使用默认目标 (1.5, 0.0)")
        goal_x, goal_y = args.dist, 0.0

    cam.close()
    arm.close()

    # 4. 启动导航
    print(f"\n[3] 启动导航 -> ({goal_x:.2f}, {goal_y:.2f})")
    print("    运行: bash ~/start_nav.sh")
    print(f"    参数: -p goal_x:={goal_x:.2f} -p goal_y:={goal_y:.2f}")

    # 写入目标到文件，供 start_nav.sh 读取
    with open(os.path.expanduser("~/models/goal.txt"), "w") as f:
        f.write(f"{goal_x:.2f} {goal_y:.2f}")
    print("    目标已保存到 ~/models/goal.txt")


if __name__ == "__main__":
    main()
