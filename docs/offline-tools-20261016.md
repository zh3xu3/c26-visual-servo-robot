# C26 无设备工具：运行和验证范围

当前可运行的是输入契约、联合包预检和旧图开发评估。它们不连接树莓派、串口、ROS或摄像头，也不提供运动出口。完整跨模块回放和最终整机候选仍待N2/N7完成；本文件不宣称整套plan完成。

## 已验证的独立副本

目录：`D:/c26_isaac/arm_runs/visual_alignment/20261016_offline_next_stage/tools-validation-copy-v1/`。

本地归档：`D:/c26_isaac/arm_runs/visual_alignment/20261016_offline_next_stage/offline-tools-v1.zip`，SHA256 `5ee3e29c5eef2fd3988d5344335f1717615e775d2fd8f39c2749b80151450d0e`；ZIP内92声明文件已另行逐一哈希验证。

这是原v9加3份工具和版本说明的验证副本，共92声明文件。模型字节不变，历史仿真源及结果保留原归属。`tools-validation-version.json` 明确不包含N2driver，不是最终统一整车发布。

独立环境：同级 `clean-python311-v1/`，未继承全局site-packages。实际从该副本运行预检及旧演示exit0；默认草稿验证明确exit1。安装/运行步骤、实际argv、cwd、退出码见 `clean-environment-proof.json`；实际完整依赖见 `windows-python311-tested-requirements.txt`。只证明本次Windows/Python311运行，不证明Linux或ARM64。

## 当前工作树中的入口

在 `D:/c26_isaac/.worktrees/codex/feat-visual-recovery-20261008/` 内使用本机Python311：

```powershell
$c26Python = 'C:/Users/zzw/AppData/Local/Programs/Python/Python311/python.exe'
$c26Package = 'D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/combined-candidate-extracted-v9'
& $c26Python -B -m deployment.bundle_doctor --package $c26Package
```

结果区分包完整性、依赖、两个模型的接口及零输入CPU推理；始终保留hardware_enabled=false、motion_enabled=false和arm64_verified=false。支持Worker动态batch，并要求实际单样本输入/输出正确。完整性失败时不加载模型，不打开设备。

图像审计：

```powershell
& $c26Python -B -m deployment.visual_evaluation --dataset 'D:/c26_isaac/arm_runs/visual_alignment/20261011_dataset_v1' --mode audit --output 'D:/c26_isaac/arm_runs/visual_alignment/20261016_offline_next_stage/manual-audit.json'
```

所有输出文件独占创建，已存在时失败退出，不覆盖旧证据。审计检查图像SHA、尺寸/解码、旋转元数据、标注结构、分组和精确重复。元数据合格不等于实拍方向或标注内容已经被重新人工确认。

现有批准训练图的开发评估：

```powershell
& $c26Python -B -m deployment.visual_evaluation --dataset 'D:/c26_isaac/arm_runs/visual_alignment/20261011_dataset_v1' --mode evaluate --config "$c26Package/runtime.json" --split train --output 'D:/c26_isaac/arm_runs/visual_alignment/20261016_offline_next_stage/manual-train-evaluation.json'
```

默认split=validation会拒绝未批准草稿。仅诊断草稿时需显式 `--allow-draft`，输出继续标记draft和非独立测试；不能把旧图上的precision/recall当作实机泛化成绩，也不能以这些图调参后继续叫最终测试。

## 验证证据与限制

- 输入契约：`deployment/replay_contract.py`，严格回合/事件/颜色/来源/单位/单调时钟与有效期检查；不代替导航/图像/任务适配器。
- N1/N3/N4独立审查：xr-20261016-1a7a25，第3轮APPROVED、6fixed/open0。初次问题及RED记录全部保留。
- 最新完整回归652 passed/10subtests/exit0，见regression-final.log；包含新的CPU导航验证工具测试，但不是实车试验。
- N5 CPU验证工具见[独立结果](coherent-navigation-benchmark-20261016.md)：48例中24到达、12不确定停止、12规划拒绝。必须按冻结源码、场景和失败报告解释，不能当作原生轮电机动力学验收。
- 当前训练资料为31批准训练图、47草稿验证图、22模糊图；尚无新独立测试来源。不会因旧图表现而自动重训或量化。

完整状态以 [执行进度](offline-next-stage-progress-20261016.md) 为准。
