# C26 精确接近守卫与离线交付核查（2026-10-23）

本轮在既有隔离工作树内继续，无Pi、串口、服务重启或硬件运动。原模型、原USD、旧包及历史失败保留。默认关闭的路径余量仍是工程候选，不能视为实机标定。

## 修复及证据

原守卫用扩大方形栅格模板近似位置误差，误把完整不确定性包络之外的单元算作碰撞。两段真实失败轨迹分别触发(63,37)、(122,143)，精确几何审计确认这两个单元不与包络相交。

新增完整线段胶囊与占用单元矩形的精确距离检查，保留地图边界、圆形障碍、安全膨胀、位置误差界，以及候选动作和当前速度的两个一秒扫掠。接触边界拒绝，NaN占用单元不当作自由空间。没有缩小原安全半径或跳过扫掠。

先运行六项测试：3失败、3通过；修复后加入四个独立角点距离用例，10项通过。完整离线命令：

```powershell
python -B -m pytest -q deployment visual_alignment/tests c26_isaac/test_control_link.py stm32_flash navigation_optimization/tests c26_isaac/conversion/test_mecanum_candidate.py --tb=short
```

结果：969 passed、1 skipped、10 subtests passed，exit0，54.20秒。证据根目录：`.validation/unattended-20261023/`；日志`complete-offline-regression-guard-r1.log`、`guard-capsule-red.log`。

历史48场景CPU运动学对照：32到达、16规划拒绝；噪声哈希及场景ID一致，原24个报告到达场景和上一候选32个到达均保留，无到达误报。旧基线另有两个“uncertain_arrival但真值接近目标”的场景，本次仍拒绝，未把它们混入24个成功分母。见`guard-capsule-paired-comparison-r1.json`及完整原始报告。这不是原生物理或实机成绩。

## 停车诊断

冻结原B_base车轮指令开环重放，只改变一个因素，零目标后0.5—1秒按原门槛检查：车体三维速度≤0.01m/s、yaw角速度≤0.01rad/s、轮缘速度≤0.005m/s。

| 物理频率 | 车体速度峰值m/s | yaw峰值rad/s | 轮缘峰值m/s | 结果 |
|---|---:|---:|---:|---|
| 240Hz | 0.012133 | 0.008197 | 0.004110 | 车体速度失败 |
| 480Hz | 0.008435 | 0.014261 | 0.005349 | yaw及轮缘失败 |
| 960Hz | 0.011157 | 0.018864 | 0.024102 | 三项失败 |

更小时间步没有收敛改善。只写一次零目标与反复写入结果逐值一致，排除本例重复写入假设。力矩上限0.5→0.05Nm单因素对照虽降低yaw，轮缘仍达0.012792m/s，不采用。延长等待到1.5—2秒也不解决问题；姿态差分确认真实转动仍存在，不能换读数通过门槛。

URDF质量/惯量均正定并满足主惯量三角关系，仅排除静态非法惯量，不能证明导入USD或运行时接触约束正确。以上实验不增加扭矩、不强制sleep、不写车体根速度、不修改原USD。

证据：`parking-timestep-comparison-r1.json`、`parking-target-once-480-r1.json`、`parking-force-005-480-r1.json`、`parking-velocity-consistency-r1.json`、`parking-urdf-inertia-audit-r1.json`，逐步原始姿态/速度/轮速日志均保留。

## 原六场景复验及交付

采用同一seed、同一完整噪声数组、同一布局/误差/帧龄/停车门槛，启用7cm路径余量及精确守卫，原六例全部到达；无接触、无到达误报，噪声SHA与源码冻结核对一致。

| 场景 | 到达距离m | 停车 | 轮缘速度峰值m/s |
|---|---:|---|---:|
| A_base | 0.238843 | 通过 | 0.002806 |
| A_noise | 0.235190 | 通过 | 0.002558 |
| A_delay_noise | 0.224655 | 通过 | 0.002526 |
| B_base | 0.235956 | 失败 | 0.007118 |
| B_noise | 0.238602 | 失败 | 0.007723 |
| B_delay_noise | 0.222194 | 失败 | 0.005267 |

到达从原2/6改善为6/6，停车3/6，整体验收**失败、exit1**。B_noise及B_delay_noise的yaw也超过原0.01rad/s门槛。原6例为开发复验，不是独立布局测试，更不是实车验收。原始进程自然退出0只证明运行结束；验收器exit1才是资格结论。

命令：`python -B .validation/unattended-20261023/verify_native_capsule_six.py`。结果`native-capsule-six-acceptance-r1.json`，逐步记录`native-capsule-six-r1.json`，冻结`native-capsule-six-freeze-r1.json`。

独立新包：`.validation/unattended-20261023/c26-offline-v14-guard-development.zip`。运动禁用，包含qualification.json及失败摘要，保留旧v13。它提供通信内存替身、红蓝任务与故障回放、历史图像推理；不包含实机执行资格或通过的原生导航声明。

Windows/Python3.11.9与WSL Linux x86_64/Python3.12.3各独立解压后，完整性、双ONNX预检、内存通信、红蓝任务、七种故障及六张历史图像两种回放共14条实际命令均exit0。56个声明文件SHA一致。结果为`independent-windows-v14-r1/acceptance.json`、`independent-linux-v14-r1/acceptance.json`；本轮没有重跑Pi/ARM64。设备打开审计钩子用于拒绝串口访问，不声称OS级隔离。

包SHA256：`e3d57f0c6410095fdd55d99505927b59ce21fad12ca9c288c2edc29c26c08fb8`。构建候选保留源码摘要，完整回归源码与六例冻结SHA一致。包和原生日志为本地验证产物，没有上传。

## 仍需完成的真实验收

独立审查后端不可用，保留待审；router配置CLI缺失，本轮沿用已获主会话实现和测试授权，Luna/Sol调用0，输入/输出token计量unknown。

真实关节通道、方向与限位，当前安装毫米标定，动力下停止，实际夹住/抬升/保持/释放，区域复检，真实定位停车及携物导航，均等待现场。不能用任务替身、历史图像或上述物理工程参数替代。
