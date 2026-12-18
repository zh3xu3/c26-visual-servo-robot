# C26 抓取实测指南

## 前置条件
- 树莓派已连接 (zh3xu3@100.74.244.29)
- 机械臂串口 /dev/ttyACM0
- OpenMV 相机 /dev/ttyACM1
- 台式机 LocateAnything 服务器

## Step 1: 测试臂硬件 (5 分钟)

```bash
ssh zh3xu3@100.74.244.29
cd ~/c26_deploy

# 自动测试 (不需要确认)
python3 test_arm_quick.py --auto

# 或只测试抓取序列
python3 test_arm_quick.py --grasp-only
```

**检查项:**
- [ ] 6 个关节都能正反运动
- [ ] 夹爪能开合
- [ ] FK 计算的 EE 位置合理 (零位约 -0.46m Z)
- [ ] 抓取序列动作流畅

**如果关节方向反了:** 需要调整 PWM 映射或检查舵机接线
**如果夹爪开合反了:** 调整 send_gripper 的 PWM 公式

## Step 2: 启动 LocateAnything 服务器 (台式机)

```powershell
cd D:\c26_isaac\c26_isaac\desktop
python vila_detector_server.py --model D:/c26_isaac/models/LocateAnything-3B --port 5555 --no-gui
```

**验证:** 服务器启动后会显示 "Listening on port 5555"

## Step 3: 标定 (10 分钟)

标定将相机像素坐标映射到机械臂坐标系。

**准备工作:**
1. 在工作台上放 4-6 个标记物 (硬币、瓶盖等)
2. 测量每个标记物相对于 arm_base 的 (x, y) 坐标
   - x: 臂前方为正 (约 0.1-0.3m)
   - y: 臂左侧为正 (约 -0.2 到 0.2m)
3. 标记物要分散覆盖臂的工作范围

**运行标定:**
```bash
cd ~/c26_deploy
python3 c26_full_pipeline.py --calibrate --cam-port /dev/ttyACM1
```

**操作流程:**
1. 窗口显示相机画面
2. 点击一个标记物的像素位置
3. 终端输入对应的 arm_base 坐标 (x y)，例如: `0.2 0.05`
4. 重复 4+ 次
5. 按 'q' 结束标定

**标定文件保存在:** `grasp_calibration.npz`

## Step 4: 测试抓取 (无视觉，固定位置)

先用固定位置测试臂的抓取能力，不需要视觉:

```bash
cd ~/c26_deploy

# 把一个物体放在臂前方约 20cm 处
# 然后运行:
python3 c26_full_pipeline.py --skip-nav --no-vision --obj-pos 0.2 0.0 0.05
```

**观察:**
- 臂是否移动到物体位置
- 夹爪是否闭合
- 是否能抓住物体

**调整 obj-pos:**
- x: 前后 (0.1-0.3m)
- y: 左右 (-0.2 到 0.2m)
- z: 高度 (0.05m = 桌面)

## Step 5: 完整管线测试 (有视觉)

```bash
cd ~/c26_deploy

# 确保 LocateAnything 服务器在台式机上运行
python3 c26_full_pipeline.py \
    --server 100.120.49.70:5555 \
    --target "red cup" \
    --calib grasp_calibration.npz
```

**完整流程:**
1. SEARCH: 原地旋转搜索目标
2. NAVIGATE: 导航到目标附近
3. APPROACH: 视觉接近
4. GRASP: 抓取模型控制臂
5. RETURN: 返回放置区
6. PLACE: 松开夹爪

## 常见问题

### Q: 标定时没有相机画面
检查 OpenMV 是否连接: `ls /dev/ttyACM1`
测试相机: `python3 test_pipeline_components.py --test camera`

### Q: 臂不动
检查串口: `ls /dev/ttyACM0`
测试串口: `python3 test_pipeline_components.py --test serial`

### Q: 检测不到目标
确认 LocateAnything 服务器在台式机上运行
测试连接: `python3 test_pipeline_components.py --test detection`

### Q: 抓不住物体
1. 检查 obj-pos 是否在臂工作范围内
2. 调整 GRIP_CLOSE_THRESH (默认 0.5)
3. 调整 GRIP_OBJ_DIST (默认 0.08m)
4. 检查夹爪 PWM 映射是否正确

## 文件位置

| 文件 | 位置 |
|------|------|
| 管线主程序 | ~/c26_deploy/c26_full_pipeline.py |
| 臂测试脚本 | ~/c26_deploy/test_arm_quick.py |
| 组件测试 | ~/c26_deploy/test_pipeline_components.py |
| 标定文件 | ~/c26_deploy/grasp_calibration.npz |
| 导航模型 | ~/c26_deploy/c26_ppo_final.onnx |
| 抓取模型 | ~/c26_deploy/grasp_actor.onnx |
