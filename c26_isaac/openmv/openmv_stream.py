"""
OpenMV - 树莓派串口通信
OpenMV 负责：拍照 → 通过串口发 JPEG 给树莓派
            接收树莓派指令 → 控制电机/舵机（可选）

接线：OpenMV UART3 (P4 TX, P5 RX) → 树莓派 GPIO (RX, TX)
      或直接 USB 连接（使用 VCP 虚拟串口）
"""

import sensor, image, time, ustruct
from pyb import UART

# ====== 摄像头初始化 ======
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)   # 320x240
sensor.set_windowing((240, 240))    # 正方形，方便 YOLO 推理
sensor.skip_frames(time=2000)

# ====== 串口初始化 ======
# USB 虚拟串口（插线即用，无需额外接线）
uart = UART(3, 921600)   # P4 TX, P5 RX 或 USB VCP
time.sleep(1)

print("OpenMV 已就绪，等待树莓派连接...")

# ====== 主循环 ======
while True:
    img = sensor.snapshot()

    # 压缩为 JPEG（质量 50，平衡速度和画质）
    img_jpeg = img.compress(quality=50)

    # 发送格式：[帧头 0xAA] [数据长度 4字节] [JPEG数据]
    data = img_jpeg.to_bytes()
    length = len(data)

    # 发送
    uart.write(b'\xAA')
    uart.write(ustruct.pack("I", length))
    uart.write(data)

    # 接收树莓派指令（非阻塞）
    if uart.any():
        cmd = uart.read()
        if b'FACE' in cmd:
            # 解析人脸坐标
            pass  # 控制逻辑由树莓派直接处理
        elif b'BLOCK' in cmd:
            pass

    time.sleep(10)  # 控制帧率
