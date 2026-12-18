# OpenMV 180 度转正采集

用户确认相机倒装并要求软件旋转。原相机服务保留在 8091，转正显示和采集在 8092：`http://100.97.4.90:8092/`。

适配脚本 `visual_alignment/camera_rotation_capture.py` 读取本机 HTTP 源，不打开串口、不发送运动指令。检查源帧龄与错误后，将 JPEG 旋转 180 度，再交给已有采集服务用于预览和保存。原图不覆盖。模型今后使用该入口 /frame 或该批保存图像，不能再次旋转；尚未运行模型控制。

Pi 运行文件：`/home/zh3/c26_deploy/camera_rotation_capture_20261011.py`。
新图目录：`/home/zh3/c26_calibration/new_bracket_rotated180_20261011`，含 orientation.json。脚本和元数据使用新文件独占写入，重启需选择新的输出目录，避免混入不同方向会话。

```bash
/home/zh3/c26_deploy/.venv/bin/python -u /home/zh3/c26_deploy/camera_rotation_capture_20261011.py --base-server /home/zh3/c26_deploy/calibration_camera_capture_server.py --source http://127.0.0.1:8091 --output-dir /home/zh3/c26_calibration/new_bracket_rotated180_20261011 --port 8092
```

验证：5 个角点映射、保持尺寸和陈旧/断流拒绝测试通过；实际服务帧数连续增加，源与转正帧无错误，320x240 图像显示转正。网页采集一张成功，SFTP 回读保存图像验证 JPEG 并目视确认方向与预览一致。转正服务约 23 FPS，不是原始采集 48 FPS。新增一个 HTTP 适配进程，没有重启或杀旧进程、烧录或运动。无开机启动配置。

原图像素坐标 (u,v) 转正后为 (W-1-u,H-1-v)。旧方向标注、相机到夹爪外参不直接套用；新支架改变安装，需重新确认相对位置。镜头未改变时内参可按像素坐标变换处理，不能把旋转后的画面配原坐标参数。当前模型与标定未自动修改，不能据此启用实机。
