# 实时视觉观察页

入口：http://100.97.4.90:8094/ 。原 8093 采集页保留。只观察、保存；启动未传入运动启用或串口参数。源为 8092 的 180 度转正画面。

选择当前红/蓝木块后，页面显示同一 JPEG 的候选框与提示。`/vision?color=blue|red` 返回 JPEG、SHA256 与检测结果，避免框与图像来自不同请求。断线/超过 1 秒的源画面拒绝，页面清空画面。黄色框只覆盖颜色区域，不保证包含暗面或整个木块。

参考来自人工标签明确的两张照片：

- 蓝：20261011T070316_764697Z_b937eb.jpg，中心 (163.6773, 163.7266) px，SHA256 c73dbed8e94aad7d501fb45e67ec90f0a28615400cb0e5a6115a2a73b0a8c9fc。
- 红：20261011T070352_057893Z_7294cf.jpg，中心 (162.0490, 165.8287) px，SHA256 e21c9011c0249ba36e07b16e0272e48d60020e673181c6ccf832c506a290a734。

颜色中心相对参考的横向偏移超过 12 px 时提示图像左/右，否则只提示横向接近。12 px 是观察阈值，不是夹取容差；纵向偏移直接显示，不估算距离。多个同色前景候选、颜色区域触边或无对应目标时不输出可靠偏移。所有结果 `grasp_ready=null`、`pose_available=false`、`hardware_io=false`。远处木块也可能横向接近；完整木块可能在颜色区域未触边时已经裁切。

Pi 文件目录 `/home/zh3/c26_deploy/live_vision_20261011/`：namespace package 下的 manual_capture_server.py、color_baseline.py 及 index.html。依赖 venv 中 Pillow、OpenCV 4.11.0、NumPy 1.26.4。启动参数：

```sh
/home/zh3/c26_deploy/.venv/bin/python -B -m visual_alignment.manual_capture_server --camera-source http://127.0.0.1:8092 --output-dir /home/zh3/c26_calibration/live_vision_20261011 --html /home/zh3/c26_deploy/live_vision_20261011/index.html --port 8094
```

须从上述部署目录启动；已用 nohup 启动，日志 server.log。没有终止已有服务。

验证：新测试先 11 项失败（缺少 preview 功能），实现后通过；相关 28 项通过；完整选定回归 246 项通过，17.57 秒，exit 0。验收数组：`["python","-B","-m","pytest","-q","visual_alignment/tests","deployment/test_doctor.py","stm32_flash/test_firmware_safety.py","stm32_flash/test_motor_watchdog.py"]`。

12 张真实静态照片复算存于 `D:/c26_isaac/arm_runs/visual_alignment/20261011_manual_scene_review/preview-check.json`。空图返回 unknown_target，偏右触边图返回 unknown_clipped，误标红色对准图返回 image_left。连续 12 次 Pi HTTP 图像与哈希一致，最大请求耗时 0.188 秒，当前场景无对应近处颜色目标；运动 POST 实测 400。证据 live-http-check.json。页面脚本 `node --check` exit 0；未进行浏览器自动化视觉验收，也未验证有目标时持续运动跟踪或机械臂动作。

主会话在原先明确授权的隔离 worktree 实现。路由模型调用 Luna 0、Sol 0，路由 usage token unknown；未将运行时失败的路由任务重试或当成代码失败升级。
