"""
小车控制 + 机械臂控制模块
以你实际硬件为准，这里提供 PID 控制逻辑
"""

import time
import math


# ====== 人脸跟随 PID 控制器 ======
class FaceFollower:
    """
    人脸跟踪 PID 控制
    根据人脸在画面中的位置，输出小车转向和速度
    """

    def __init__(self, frame_width=240, frame_height=240):
        self.cx = frame_width // 2    # 画面中心 x
        self.cy = frame_height // 2   # 画面中心 y

        # PID 参数（根据实际调试）
        self.Kp = 0.005    # 比例系数
        self.Ki = 0.0001   # 积分系数
        self.Kd = 0.001    # 微分系数

        self.prev_error_x = 0
        self.integral_x = 0
        self.prev_error_y = 0
        self.integral_y = 0

        # 死区（画面中心附近不响应）
        self.dead_zone = 15  # 像素

        # 速度限制
        self.max_speed = 80   # PWM 0-100
        self.min_speed = 20

    def update(self, face):
        """
        根据人脸位置计算控制指令
        face: {'cx': x, 'cy': y, 'w': w, 'h': h}

        返回: {'turn': -100~100, 'speed': 0~100}
              负 turn = 左转, 正 = 右转
        """
        result = {'turn': 0, 'speed': 0}

        if face is None:
            # 没检测到人脸 → 原地旋转搜索
            return {'turn': 30, 'speed': 0}

        # 偏移量（像素）
        error_x = face['cx'] - self.cx
        error_y = face['cy'] - self.cy

        # 人脸面积占比（判断距离）
        frame_area = self.cx * 2 * self.cy * 2
        face_area = face['w'] * face['h']
        face_ratio = face_area / frame_area

        # 死区过滤
        if abs(error_x) < self.dead_zone:
            error_x = 0
        if abs(error_y) < self.dead_zone:
            error_y = 0

        # PID 计算（水平方向 → 转向）
        self.integral_x += error_x
        self.integral_x = max(-100, min(100, self.integral_x))  # 积分限幅
        derivative_x = error_x - self.prev_error_x

        turn = self.Kp * error_x + self.Ki * self.integral_x + self.Kd * derivative_x
        turn = max(-self.max_speed, min(self.max_speed, turn))

        self.prev_error_x = error_x

        # 前后速度控制
        # 人脸太小 → 前进靠近；人脸太大 → 后退远离
        target_ratio = 0.15  # 目标占画面比例（调参）
        speed_error = target_ratio - face_ratio

        speed = speed_error * 300  # 系数调参
        speed = max(-self.max_speed, min(self.max_speed, speed))

        # 如果 speed 太小就不动
        if abs(speed) < self.min_speed:
            speed = 0

        return {'turn': int(turn), 'speed': int(speed), 'face_ratio': face_ratio}

    def update_arm_target(self, face, arm_reach=100):
        """
        计算机械臂指向人脸的角度
        arm_reach: 机械臂最大伸展距离(mm)
        """
        if face is None:
            return None

        # 将像素偏移转为角度
        dx = face['cx'] - self.cx
        dy = face['cy'] - self.cy

        # 水平角度（左右旋转）
        pan_angle = math.atan2(dx, self.cx) * 180 / math.pi
        pan_angle = max(-90, min(90, pan_angle))

        # 俯仰角度（上下）
        tilt_angle = math.atan2(dy, self.cy) * 180 / math.pi
        tilt_angle = max(-30, min(30, tilt_angle))

        return {'pan': pan_angle, 'tilt': tilt_angle}


# ====== 方块抓取控制器 ======
class BlockPicker:
    """
    机械臂方块抓取控制
    """

    def __init__(self, frame_width=240, frame_height=240):
        self.cx = frame_width // 2
        self.cy = frame_height // 2

    def get_pick_position(self, block):
        """
        根据方块位置，返回机械臂抓取坐标
        block: 方块检测结果 dict

        返回: {'x': 归一化 -1~1, 'y': 归一化 -1~1, 'size': 0~1}
        """
        if block is None:
            return None

        return {
            'x': (block['cx'] - self.cx) / self.cx,   # -1 ~ 1
            'y': (block['cy'] - self.cy) / self.cy,   # -1 ~ 1
            'size': (block['w'] * block['h']) / (self.cx * 2 * self.cy * 2),
        }

    def should_pick(self, block, pos_thresh=0.15):
        """
        判断是否应该抓取
        方块在画面中央且足够近 → 执行抓取
        """
        if block is None:
            return False

        pos = self.get_pick_position(block)
        if pos is None:
            return False

        # 方块在画面中央 ±15% 范围内
        center_dist = math.sqrt(pos['x']**2 + pos['y']**2)
        # 方块够大（够近）
        size_ok = pos['size'] > 0.05

        return center_dist < pos_thresh and size_ok


# ====== 简单测试 ======
if __name__ == "__main__":
    follower = FaceFollower()

    # 模拟人脸检测结果
    mock_face = {'cx': 80, 'cy': 100, 'w': 40, 'h': 50}
    cmd = follower.update(mock_face)
    print(f"控制指令: {cmd}")

    picker = BlockPicker()
    mock_block = {'cx': 160, 'cy': 120, 'w': 30, 'h': 30}
    print(f"抓取判断: {picker.should_pick(mock_block)}")
