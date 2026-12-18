# 导航第一轮离线优化结果

日期：2026-10-13。计划先保存再执行，见navigation-optimization-plan-20261013.md。在隔离worktree `D:/c26_isaac/.worktrees/codex/feat-visual-recovery-20261008` 实现和测试；没有合并主目录、重训/覆盖权重、连接Pi或实机运动。

## 完成了什么

1. 参数试验保留0.5m最大局部子目标候选，未改变速度、噪声、到达/碰撞阈值、A*、方向混合或模型网络。
2. 修复仿真质量随机化漂移：每次自动/人工reset先恢复标称质量，再调用原reset保留±10%随机幅度及随机数消费。代码navigation_optimization/domain_randomization.py，已在新评估入口实际启用；旧主目录训练入口尚未集成。
3. 修复参考仿真的自身雷达命中：只排除当前射线所属机器人的完整路径，重新查询最近外部物体，保留墙、其他机器人和近障。代码navigation_optimization/lidar_self_filter.py，评估入口显式`--filter-self`启用；不改射线朝向或碰撞阈值。
4. 新增逐回合配对评估：单环境、各回合独立种子，记录目标/障碍/延迟/实际质量哈希、原始终止标记、动作/位姿/最短射线。到达与碰撞重叠时按碰撞计，未分类终止不计成功。
5. 保存运动禁用的仿真候选参数navigation_optimization/profiles/c26-v2-cap050-offline.json，以及可复现入口README。JSON仅是实验参数记录，既有ROS节点不能直接加载。

## 为什么先修环境再谈模型

当前Worker和Manager ONNX此前已与PT数值核对，本轮源文件/权重7项SHA再次全部一致。问题并非已证实的权重文件损坏。

原环境质量使用“当前质量×随机倍率”，而非“标称质量×随机倍率”。原生Isaac中同一5kg机器人连续30次reset后质量范围2.802–4.818kg；修复后同种子30次始终4.503–5.443kg，符合4.5–5.5kg约束。未修改USD文件。

对一个无外部障碍失败回合记录到30条短射线，全部命中`/World/env_0/C26/base_link/Visual`。因此原统计的“碰撞”含自身误报，不能直接解释为外部碰撞次数。过滤器原生PhysX人工fixture中，把0m自身命中排除后，仍返回35mm外部障碍（实测0.03499996m），没有通过忽略真实近障或降低阈值提高成绩。该fixture是人工仿真验证，不是真车实验。

## 分开报告参数与软件修复

两个新种子20261014/20261015，每种子四难度各16回合；每配置128回合，128个唯一场景。场景哈希和模型哈希逐项相同，单GPU串行运行。

| 配置 | 到达 | 雷达阈值碰撞终止 | 超时 | 卡住 |
|---|---:|---:|---:|---:|
| 恢复质量基准，原子目标上限/原雷达 | 124/128（96.88%） | 3/128（2.34%） | 1 | 0 |
| 同基准，仅子目标限0.5m | 126/128（98.44%） | 1/128（0.78%） | 1 | 0 |
| 0.5m，加自身雷达过滤 | 127/128（99.22%） | 0/128 | 1 | 0 |

参数单变量比较只改善2个回合、没有退化回合；碰撞终止相对减少66.7%，通过计划中探索性候选门槛。不是充分统计证据：仅2个差异回合，配对精确检验双侧p=0.5。不能宣称已获得可靠的避障泛化提升。

最终组合改善3个回合、没有退化回合，读取中共过滤36条自身命中。四难度最终到达32/32、32/32、32/32、31/32；最难组仍有1次超时，case_id=`20261014:3:10`。加过滤后的复跑使用相同开发场景，不能称独立最终测试。更不能把自身误报修正后的0次雷达阈值终止称为真实零碰撞安全证明。

本轮开始的8环境筛选：原98回合到达78/碰撞20；0.35m的99回合到达81/碰撞18，简单组和最难组退化，拒绝；0.5m的98回合到达89/碰撞9，作为候选。共享随机数和累积质量使这些筛选不构成严格场景配对，不能用79.6%→99.2%直接报告提升。首轮单环境未恢复质量的结果同样保留但排除最终比较。

## 新鲜验证与证据

新增20项测试按失败测试→最小实现→通过执行，覆盖配对场景拒绝、重叠标记、超时不能冒充改善、NumPy动作记录、质量不累积且随机数消费不变、自身/近障/其他机器人/路径边界及异常恢复PhysX getter。

完整验收命令（exit0，310 passed，21.62秒）：

```powershell
python -B -m pytest -q navigation_optimization/tests visual_alignment/tests deployment/test_doctor.py stm32_flash/test_firmware_safety.py stm32_flash/test_motor_watchdog.py
```

真实Isaac Sim5.1.0闭环报告和轨迹均生成、回合完整、哈希配对通过；不能仅凭exit0验收，因为Isaac异常清理也可能exit0。原生质量与近障fixture的断言和JSON均通过。

证据目录：`D:/c26_isaac/arm_runs/visual_alignment/20261013_navigation_optimization/`。

- final-paired-comparison.json：质量基准一致、仅0.5m参数对照。
- final-filtered-comparison.json：组合配置闭环、每种子/每难度、变化回合、36条自身过滤。
- massfixed-{baseline,cap050}-seed20261014/20261015.json及trace.jsonl/console.log：严格参数配对原始记录。
- filtered-cap050-seed20261014/20261015.json及trace.jsonl/console.log：组合配置原始记录。
- stable-mass-verification.json/console.log：原生30+30次reset，before/after质量完整列表。
- native-lidar-filter-verification.json/console.log：原生自身+35mm外部物体fixture。
- ray-hit-audit.json/ray-hit-audit-v2.console.log：真实失败中自身命中路径/姿态。
- experiment-provenance.json、completion.json、final-regression.log：源文件/权重哈希、最终验收和测试。

复现命令从worktree运行（使用尚不存在的输出路径，串行）：

```powershell
python -B -u -m navigation_optimization.paired_evaluation --project-root D:/c26_isaac/c26_isaac --output D:/c26_isaac/arm_runs/visual_alignment/navigation-recheck/baseline.json --seed 20261014 --episodes 16
python -B -u -m navigation_optimization.paired_evaluation --project-root D:/c26_isaac/c26_isaac --output D:/c26_isaac/arm_runs/visual_alignment/navigation-recheck/optimized.json --seed 20261014 --episodes 16 --subgoal-cap 0.5 --filter-self
```

## 还没有完成，按后续顺序

1. 姿态/翻滚、轮/底盘物理和射线朝向契约专项检查。审计出现较大roll/pitch，参考代码射线和观测的四元数注释/用法也不同；本轮未锁姿态、未悄悄改变朝向或把翻滚计成安全运动。需要先确认和修复，再以姿态有效性审查到达条件。
2. 更多独立随机场景、近障、窄通道/障碍靠近路径及失败轨迹。现有随机场景失败少，128回合不能充分估计低失败率。
3. 观测/物理契约稳定后，再决定失败场景挖掘和Worker/Manager微调；本轮没有重训，因此没有“新训练的导航权重”。
4. 把通过验收的适配器正式整合到对应训练/评估入口；当前可运行的是隔离入口，未合并主目录。
5. Pi可用后做真实雷达/里程计、地图定位、cmd_vel契约、停止链及低速监督导航验收，再考虑整机抓取联动。

现在用户无需补拍、接板或到实验室操作。本轮主会话沿既有隔离实现/测试授权执行；路由Luna0/Sol0，持久化模型调用usage输入/输出unknown，不估计节省或把主会话调用冒充路由调用。
