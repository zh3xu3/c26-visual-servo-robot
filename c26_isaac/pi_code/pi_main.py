"""
========== 树莓派主程序 ==========
功能：人脸跟随小车 + 方块检测机械臂抓取

运行：python3 pi_main.py

工作模式：
  [1] 人脸跟随模式 - 小车跟着人脸走
  [2] 方块抓取模式 - 检测方块并机械臂抓取
  [q] 退出
================================
"""

import cv2
import time
import threading
from pathlib import Path

from pi_yolo import YOLODetector
from pi_control import FaceFollower, BlockPicker


# ====== 全局配置 ======
MODEL_PATH = "yolo26n_openvino_model/"    # OpenVINO 模型路径
CAMERA_ID = 0                             # 摄像头编号
FRAME_W, FRAME_H = 240, 240               # 推理尺寸
SHOW_VIEWER = True                        # 是否显示画面窗口


class CarArmRobot:
    """主控类：整合检测 + 控制 + 显示"""

    def __init__(self):
        print("=" * 50)
        print("人脸跟随 + 方块抓取机器人")
        print("=" * 50)

        # 初始化 YOLO
        print("[1/3] 加载 YOLO 模型...")
        self.detector = YOLODetector(MODEL_PATH)

        # 初始化摄像头
        print("[2/3] 打开摄像头...")
        self.cap = cv2.VideoCapture(CAMERA_ID)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        if not self.cap.isOpened():
            print("[错误] 摄像头打开失败！")
            exit(1)

        # 初始化控制器
        print("[3/3] 初始化控制器...")
        self.follower = FaceFollower(FRAME_W, FRAME_H)
        self.picker = BlockPicker(FRAME_W, FRAME_H)

        # 状态
        self.mode = "FOLLOW"    # FOLLOW / PICK
        self.running = True
        self.fps = 0

        print("\n系统就绪！")
        print("  按键 1 = 人脸跟随模式")
        print("  按键 2 = 方块抓取模式")
        print("  按键 q = 退出\n")

    def run(self):
        """主循环"""
        while self.running:
            t0 = time.time()

            # ====== 1. 采集图像 ======
            ret, frame = self.cap.read()
            if not ret:
                print("摄像头读取失败")
                break

            frame = cv2.flip(frame, 1)  # 镜像
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))

            # ====== 2. YOLO 检测 ======
            detections = self.detector.detect(frame, conf_thresh=0.5)

            # 提取人脸和方块
            faces = [d for d in detections if d['name'] == 'face']
            blocks = [d for d in detections if d['name'] == 'block']

            # 取最大目标
            face = self.detector.get_largest(detections, cls_id=0)
            block = self.detector.get_largest(detections, cls_id=1)

            # ====== 3. 控制逻辑 ======
            info_text = ""

            if self.mode == "FOLLOW":
                cmd = self.follower.update(face)
                info_text = f"MODE:FOLLOW turn:{cmd['turn']} speed:{cmd['speed']}"

                if face:
                    # 实际硬件控制（根据你的电机驱动修改）
                    # self.motor_left(cmd['speed'] + cmd['turn'])
                    # self.motor_right(cmd['speed'] - cmd['turn'])
                    pass

                # 显示人脸框
                if face:
                    cv2.rectangle(frame,
                                  (face['x1'], face['y1']),
                                  (face['x2'], face['y2']),
                                  (0, 255, 0), 2)
                    cv2.putText(frame, f"FACE {face['conf']:.2f}",
                                (face['x1'], face['y1']-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            elif self.mode == "PICK":
                info_text = f"MODE:PICK"

                if block:
                    pos = self.picker.get_pick_position(block)
                    should_pick = self.picker.should_pick(block)

                    if should_pick:
                        info_text += " GRAB!"
                        # 执行抓取（根据你的机械臂修改）
                        # self.arm_grab()
                    else:
                        # 移动机械臂对准方块
                        # self.arm_move_to(pos['x'], pos['y'])
                        info_text += f" x:{pos['x']:.2f} y:{pos['y']:.2f}"

                    # 显示方块框
                    cv2.rectangle(frame,
                                  (block['x1'], block['y1']),
                                  (block['x2'], block['y2']),
                                  (0, 255, 255), 2)
                    cv2.putText(frame, f"BLOCK {block['conf']:.2f}",
                                (block['x1'], block['y1']-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

            # ====== 4. 显示 ======
            # FPS
            self.fps = 0.9 * self.fps + 0.1 / (time.time() - t0 + 0.001)

            cv2.putText(frame, f"FPS:{self.fps:.1f}", (5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            cv2.putText(frame, info_text, (5, FRAME_H - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            # 画面中心十字
            cv2.line(frame, (FRAME_W//2, 0), (FRAME_W//2, FRAME_H), (50,50,50), 1)
            cv2.line(frame, (0, FRAME_H//2), (FRAME_W, FRAME_H//2), (50,50,50), 1)

            cv2.imshow("Robot Vision", frame)

            # ====== 5. 按键 ======
            key = cv2.waitKey(1) & 0xFF
            if key == ord('1'):
                self.mode = "FOLLOW"
                print(">>> 切换到: 人脸跟随模式")
            elif key == ord('2'):
                self.mode = "PICK"
                print(">>> 切换到: 方块抓取模式")
            elif key == ord('q'):
                self.running = False

        # 清理
        self.cap.release()
        cv2.destroyAllWindows()
        print("程序已退出")


# ====== 电机驱动接口（根据你的实际硬件修改）======

# def motor_left(pwm):
#     """左轮电机 PWM -255~255"""
#     # GPIO 或 PCA9685 控制
#     pass

# def motor_right(pwm):
#     """右轮电机 PWM -255~255"""
#     pass

# def arm_move_to(x, y):
#     """移动机械臂到归一化坐标"""
#     # 舵机角度映射
#     pass

# def arm_grab():
#     """执行抓取动作"""
#     pass


# ====== 启动 ======
if __name__ == "__main__":
    robot = CarArmRobot()
    robot.run()
