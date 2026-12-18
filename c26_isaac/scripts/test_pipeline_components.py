#!/usr/bin/env python3
"""C26 Pipeline 组件测试 — 逐个验证硬件和模型

用法:
  python3 test_pipeline_components.py              # 测试所有
  python3 test_pipeline_components.py --fk         # 只测试 FK
  python3 test_pipeline_components.py --nav        # 只测试导航模型
  python3 test_pipeline_components.py --grasp      # 只测试抓取模型
  python3 test_pipeline_components.py --serial     # 只测试串口
  python3 test_pipeline_components.py --camera     # 只测试相机
  python3 test_pipeline_components.py --detect     # 只测试检测服务器
"""
import argparse
import os
import sys
import time

import numpy as np


def test_fk():
    """测试 FK 计算"""
    print("\n[TEST] FK 计算")
    print("-" * 40)

    from c26_full_pipeline import compute_fk

    # 零位: EE 应在 (0, 0, -0.46)
    joints_zero = np.zeros(6)
    ee = compute_fk(joints_zero)
    expected = np.array([0, 0, -0.46])
    err = np.linalg.norm(ee - expected)
    status = "PASS" if err < 0.01 else "FAIL"
    print(f"  零位: EE={ee.round(4)}, expected={expected}, err={err:.4f} [{status}]")

    # 随机关节
    joints_rand = np.array([0.1, -0.2, 0.3, -0.1, 0.05, -0.05])
    ee = compute_fk(joints_rand)
    print(f"  随机: joints={joints_rand.round(2)} → EE={ee.round(4)}")

    # 单关节旋转
    for i in range(6):
        j = np.zeros(6)
        j[i] = 0.5
        ee = compute_fk(j)
        print(f"  Joint {i+1} = 0.5: EE={ee.round(4)}")

    print("  FK 测试完成\n")


def test_nav_model(model_path):
    """测试导航 ONNX 模型"""
    print("\n[TEST] 导航模型")
    print("-" * 40)

    import onnxruntime as ort

    if not os.path.exists(model_path):
        print(f"  模型不存在: {model_path} [SKIP]")
        return

    session = ort.InferenceSession(model_path)
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    print(f"  模型: {model_path}")
    print(f"  输入: {input_meta.name}, shape={input_meta.shape}, dtype={input_meta.type}")
    print(f"  输出: {output_meta.name}, shape={output_meta.shape}")

    # 测试推理 (69D)
    obs = np.random.randn(1, 69).astype(np.float32)
    result = session.run(None, {input_meta.name: obs})
    action = result[0][0]
    print(f"  推理: obs(69,) → action(3,) = {action.round(4)}")
    print(f"  范围: [{action.min():.3f}, {action.max():.3f}]")

    print("  导航模型测试完成\n")


def test_grasp_model(model_path):
    """测试抓取 ONNX 模型"""
    print("\n[TEST] 抓取模型")
    print("-" * 40)

    import onnxruntime as ort

    if not os.path.exists(model_path):
        print(f"  模型不存在: {model_path} [SKIP]")
        return

    session = ort.InferenceSession(model_path)
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    print(f"  模型: {model_path}")
    print(f"  输入: {input_meta.name}, shape={input_meta.shape}")
    print(f"  输出: {output_meta.name}, shape={output_meta.shape}")

    # 测试推理
    obs = np.zeros(24, dtype=np.float32)
    obs[10:13] = [0.2, 0.1, 0.05]  # obj_pos
    obs[13:16] = [0.0, 0.25, 0.05]  # target_pos
    obs_batch = obs.reshape(1, -1)
    result = session.run(None, {input_meta.name: obs_batch})
    action = result[0][0]
    print(f"  推理: obs(24,) → action(7,) = {action.round(4)}")
    print(f"  范围: [{action.min():.3f}, {action.max():.3f}]")

    print("  抓取模型测试完成\n")


def test_serial(port, baudrate=115200):
    """测试串口通信"""
    print(f"\n[TEST] 串口: {port} @ {baudrate}")
    print("-" * 40)

    import serial

    try:
        ser = serial.Serial(port, baudrate, timeout=0.5)
        print(f"  连接成功")

        # 清空缓冲
        ser.reset_input_buffer()

        # 发送测试命令
        ser.write(b'$DJR!')
        time.sleep(0.3)
        resp = ser.read(ser.in_waiting)
        print(f"  发送 $DJR! → 响应 {len(resp)} 字节")

        # 发送舵机命令 (安全: 中位)
        cmd = b'{#000P1500T0500!#001P1500T0500!#002P1500T0500!}'
        ser.write(cmd)
        time.sleep(0.5)
        print(f"  发送舵机中位命令")

        # 发送停止
        ser.write(b'$TZ!')
        ser.close()
        print("  串口测试完成\n")

    except Exception as e:
        print(f"  串口错误: {e}\n")


def test_camera(port='/dev/ttyACM1'):
    """测试 OpenMV 相机"""
    print(f"\n[TEST] OpenMV 相机: {port}")
    print("-" * 40)

    import cv2
    import serial
    import struct

    try:
        ser = serial.Serial(port, 115200, timeout=2)
        time.sleep(0.5)
        ser.read(ser.in_waiting)
        time.sleep(0.2)
        buf = ser.read(ser.in_waiting)
        print(f"  连接成功, 缓冲区 {len(buf)} 字节")

        # 尝试读取一帧
        for attempt in range(5):
            if ser.in_waiting:
                buf += ser.read(ser.in_waiting)

            idx = buf.find(b'\xaa')
            if idx >= 0 and len(buf) >= idx + 5:
                length = struct.unpack('<I', buf[idx + 1:idx + 5])[0]
                if 500 < length < 50000:
                    frame_end = idx + 5 + length
                    while len(buf) < frame_end and ser.in_waiting:
                        buf += ser.read(ser.in_waiting)

                    if len(buf) >= frame_end:
                        jpeg_data = buf[idx + 5:frame_end]
                        np_arr = np.frombuffer(jpeg_data, np.uint8)
                        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            print(f"  帧 {frame.shape}, {len(jpeg_data)} bytes JPEG")
                            cv2.imwrite('/tmp/c26_cam_test.jpg', frame)
                            print(f"  保存: /tmp/c26_cam_test.jpg")
                            ser.close()
                            print("  相机测试完成\n")
                            return

            time.sleep(0.5)

        ser.close()
        print("  未读到有效帧\n")

    except Exception as e:
        print(f"  相机错误: {e}\n")


def test_detection(server_addr):
    """测试台式机检测服务器"""
    print(f"\n[TEST] 检测服务器: {server_addr}")
    print("-" * 40)

    import base64
    import json
    import socket
    import struct

    if ':' in server_addr:
        host, port = server_addr.rsplit(':', 1)
        port = int(port)
    else:
        host = server_addr
        port = 5555

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        sock.connect((host, port))
        print(f"  连接成功: {host}:{port}")

        # 发送测试图像 (100x100 黑色)
        import cv2
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        _, jpeg_buf = cv2.imencode('.jpg', img)
        img_b64 = base64.b64encode(jpeg_buf.tobytes()).decode('ascii')

        req = {"target": "test", "image_base64": img_b64}
        data = json.dumps(req).encode('utf-8')
        sock.sendall(struct.pack('>I', len(data)) + data)

        # 接收响应
        len_bytes = b""
        while len(len_bytes) < 4:
            chunk = sock.recv(4 - len(len_bytes))
            if not chunk:
                break
            len_bytes += chunk

        if len(len_bytes) == 4:
            length = struct.unpack('>I', len_bytes)[0]
            resp_bytes = b""
            while len(resp_bytes) < length:
                chunk = sock.recv(length - len(resp_bytes))
                if not chunk:
                    break
                resp_bytes += chunk
            resp = json.loads(resp_bytes.decode('utf-8'))
            print(f"  响应: {resp}")

        sock.close()
        print("  检测服务器测试完成\n")

    except Exception as e:
        print(f"  检测服务器错误: {e}\n")


def main():
    parser = argparse.ArgumentParser(description='C26 Pipeline 组件测试')
    parser.add_argument('--fk', action='store_true', help='测试 FK')
    parser.add_argument('--nav', action='store_true', help='测试导航模型')
    parser.add_argument('--grasp', action='store_true', help='测试抓取模型')
    parser.add_argument('--serial', action='store_true', help='测试串口')
    parser.add_argument('--camera', action='store_true', help='测试相机')
    parser.add_argument('--detect', action='store_true', help='测试检测服务器')

    parser.add_argument('--nav-model', default='c26_ppo_final.onnx')
    parser.add_argument('--grasp-model', default='grasp_actor.onnx')
    parser.add_argument('--arm-port', default='/dev/ttyACM0')
    parser.add_argument('--cam-port', default='/dev/ttyACM1')
    parser.add_argument('--server', default='localhost:5555')

    args = parser.parse_args()

    # 如果没有指定任何测试, 测试全部
    run_all = not any([args.fk, args.nav, args.grasp, args.serial, args.camera, args.detect])

    print("=" * 50)
    print("C26 Pipeline 组件测试")
    print("=" * 50)

    if run_all or args.fk:
        test_fk()
    if run_all or args.nav:
        test_nav_model(args.nav_model)
    if run_all or args.grasp:
        test_grasp_model(args.grasp_model)
    if run_all or args.serial:
        test_serial(args.arm_port)
    if run_all or args.camera:
        test_camera(args.cam_port)
    if run_all or args.detect:
        test_detection(args.server)

    print("=" * 50)
    print("测试完成")
    print("=" * 50)


if __name__ == '__main__':
    main()
