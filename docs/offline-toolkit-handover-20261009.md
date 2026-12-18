# 离线工具交付与后续顺序

当前范围：人工靠近目标，五关节视觉对准，人工操作夹爪。主会话已获准在隔离 worktree 实现和测试。当前工具均无硬件传输入口。

## 已实现

- 中文深色控制台：配置导入/下载、缺项检查、录制检查、逐帧回放、Torch/ONNX CPU 推理、结果下载、合成预览与停止。
- 严格配置模板：未测量数据保持 null；合成样本与真实硬件数据分开声明。通过配置检查不会启用实机。
- 离线推理：模型 SHA256 校验，ONNX 外部权重校验，固定图像/输出契约，未知目标拒绝，重复帧拒绝，PnP 与实际 CPU 时延统计。ONNX 路径不依赖 PyTorch。
- 可携带离线包：源文件与界面摘要、完整性验证、拒绝覆盖、独立运行。篡改验证失败退出码为 2。
- 固件 ZIP 只读盘点：真实工程目标 STM32F103RC，与旧说明中的芯片型号存在差异。当前无目标编译器，未宣称完成固件构建或烧录。

## 启动

工作目录：`D:/c26_isaac/.worktrees/codex/feat-visual-recovery-20261008`。

```powershell
python -B -m visual_alignment console --data-root . --port 0
python -B -m visual_alignment init-profile --output profile.local.json
python -B -m visual_alignment check-profile --profile profile.local.json
python -B -m visual_alignment infer-recording --manifest recording/manifest.jsonl --model models/keypoints.onnx --sha256 <实际模型摘要> --profile profile.local.json --backend onnx --output inference-new
```

端口 0 自动选择可用本地端口。控制台的文件路径均相对于 data-root；模板下载只下载到浏览器，不自动写入 data-root。配置文件需另行保存到该目录。ONNX 外部权重通过 `--external-data-manifest` 提供文件名到 SHA256 的 JSON 映射。

生成的最新便携包：`D:/c26_isaac/arm_runs/visual_alignment/20261009_offline_toolkit_v2`。在该目录执行 `python -B -m visual_alignment verify-package --root .`。安装 `requirements-offline.txt` 后可运行；Torch 模型另外需要 PyTorch。包不含真实模型与现场配置，空白配置故意保持 blocked。

## 验证

```powershell
python -B -m pytest -q visual_alignment/tests deployment/test_doctor.py stm32_flash/test_firmware_safety.py stm32_flash/test_motor_watchdog.py
python -B -m pytest -q calibration/tests
```

第一组 213 passed；第二组 16 passed。校准测试单独执行以避开现有同名测试模块冲突。浏览器实际检查配置缺项、预览、停止，显示 physical_sends=0。便携包在独立目录运行完整性检查通过。软件测试不代表真实相机或机械臂验收。

## 需要人做，按顺序

1. 填写 `docs/field-inputs-first-release-20261009.md`：核实芯片、接线、五关节通道/方向/安全限位、初始命令、夹爪开口和物体尺寸。target dimensions_mm 的第二项作为夹取宽度，工具要求开口余量大于 4 mm；现场确认夹取轴约定。
2. 固定相机并提供 320×240 相机内参、畸变、真实物体角点约定，以及至少五次独立参考姿态测量。
3. 提供真实录制和人工角点标注；提供小幅关节响应采样及其文件摘要。
4. 有硬件和编译环境后，验收固件停止/失联、树莓派回放时延、RGB 仿真与现场对准效果。

## AI 收到资料后继续

依次校验资料、拟合响应矩阵、训练/评估真实关键点模型、导出 ONNX、运行真实回放与 RGB 仿真、形成候选发布包。实机控制接入、导航闭环、自动抓取不能靠当前离线测试代替验收；旧自动抓取尚未达到稳定夹取/提升/放置要求。

路由运行时仍被 `default_permissions requires a [permissions] table` 阻断。本轮按用户许可由主会话实现；Luna 0 次、Sol 0 次，路由 usage 输入/输出 token unknown。未修改全局权限，未合并主目录、推送或烧录。
