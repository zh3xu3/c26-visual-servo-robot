# 导航离线优化工具

仅用于显式传入的Isaac仿真环境，不连接Pi、ROS控制话题或STM32。当前主目录导航代码与隔离worktree旧版本不同，评估必须显式指定主目录当前内层项目，不能误跑旧环境。

## 可复现对照

在本worktree运行，每次改为尚不存在的输出路径：

```powershell
python -B -u -m navigation_optimization.paired_evaluation --project-root D:/c26_isaac/c26_isaac --output D:/c26_isaac/arm_runs/visual_alignment/navigation-recheck/baseline.json --seed 20261014 --episodes 16
python -B -u -m navigation_optimization.paired_evaluation --project-root D:/c26_isaac/c26_isaac --output D:/c26_isaac/arm_runs/visual_alignment/navigation-recheck/cap050.json --seed 20261014 --episodes 16 --subgoal-cap 0.5 --filter-self
```

按顺序运行，不能同时启动两份Isaac。工具为每个难度/回合分配独立种子，恢复标称质量再随机化，记录实际质量、目标、障碍和指令延迟哈希。模型使用当前Worker/Manager ONNX，速度、噪声、碰撞/到达阈值与基线相同。保存报告JSON及每5物理步的动作/位姿/最短射线轨迹。`--filter-self`明确启用新增自身射线过滤，否则保留原始雷达行为；质量修复始终启用。参数单变量对照先不加过滤，两项合并后的闭环另报，不混淆因果。

仅进程exit0不代表评估通过：Isaac异常清理可能仍返回0，必须检查报告JSON存在、回合数完整、两个配置的case_id及scenario_sha256一致，再用`paired_evaluation.compare`比较。`candidate_accepted`只表示通过本轮仿真候选筛选门槛；罕见失败、小样本不支持实机可靠性结论。

## 训练/长时间仿真的质量漂移修复

在任何质量随机化之前构造基础环境（difficulty=0），安装修复，再设置所需难度、创建层级包装和reset：

```python
from navigation_optimization.domain_randomization import install_stable_mass

raw = ParallelNavEnv(..., difficulty=0.)
install_stable_mass(raw)
raw.difficulty = 0.3
env = HierarchicalNavEnv(base_env=raw, ...)
```

修复只包装传入对象的`_reset_env`，每次恢复构造时的标称质量后调用原reset，保留原0.9–1.1随机幅度和随机数消费、目标/障碍/指令延迟等逻辑。自动终止reset同样有效；不能在已经累积质量扰动的对象上把“当前质量”当作标称质量安装。没有质量属性的环境仍调用原reset，重复安装拒绝。

此处不覆盖主目录源码，尚未集成进既有训练入口/ROS节点。候选JSON是实验参数记录，不是既有ROS节点可直接加载的部署配置。模型权重未重训或替换。

## 自身雷达命中过滤

`lidar_self_filter.install_self_filtered_lidar(raw)`只适配当前参考环境的`_get_lidar_batch_cpu`，需在reset前安装。它不改变射线朝向、模型输入维度或碰撞阈值；查到本机器人路径时调用原生raycast_all找最近外部物体。墙、其他机器人、同前缀不同对象及35mm近障都保留。

适配器在单次同步雷达读取期间临时包装PhysX getter，并用finally恢复；只允许参考仿真器单线程读取，不能当作并发通用传感器插件。原生批量查询走参考环境的逐射线回退，确保不会绕过过滤。新增报告记录self_hits次数。仍使用旧环境射线朝向契约；机器人翻滚/姿态及朝向一致性需要后续专项处理，不能把本轮到达率当作真实运动安全验收。

## 验证

```powershell
python -B -m pytest -q navigation_optimization/tests visual_alignment/tests deployment/test_doctor.py stm32_flash/test_firmware_safety.py stm32_flash/test_motor_watchdog.py
```

实验计划见`docs/navigation-optimization-plan-20261013.md`，新鲜统计与原始证据见`D:/c26_isaac/arm_runs/visual_alignment/20261013_navigation_optimization/`。

## 后续完整离线收尾

新增`runtime.py`把质量、关节初始化、朝向、自身射线和姿态失败处理接到同一个显式训练/评估入口。`training.py`实际使用当前skrl2公开API；最多4096步完整rollout，输出目录不能存在，保存独立PT/ONNX，不替换原权重。最终候选的1024步试训为4096条真实仿真转移、8次更新，导出与64个真实观测数值核对。这个规模是试训，不是充分收敛证明。

```powershell
python -B -m navigation_optimization.training --project-root D:/c26_isaac/c26_isaac --output D:/c26_isaac/arm_runs/visual_alignment/navigation-recheck/new-ppo-trial --steps 1024 --rollout 128
python -B -m navigation_optimization.paired_evaluation --project-root D:/c26_isaac/c26_isaac --output D:/c26_isaac/arm_runs/visual_alignment/navigation-recheck/hybrid-near.json --seed 20261022 --episodes 16 --suite near-path --subgoal-cap 0.5 --filter-self --correct-pose --strict-attitude --planner-guidance --angular-scale 0.5 --clearance-guard --worker-onnx D:/c26_isaac/arm_runs/visual_alignment/20261013_navigation_completion/ppo-jointfixed-trial/worker-trial.onnx
```

组合模式是A*路径＋神经网络局部Worker＋近距位置反馈＋已知地图速度约束。不要把其到达率当作单独神经网络精度。规划使用仿真已知地图，实际需要有效地图和定位；底盘尺寸和低速补偿是仿真模型数值，不能直接冒充实机参数。路径缺失明确记录planner_blocked，禁止直行假装规划成功。全局到达0.25m、碰撞终止0.08m保持不变；局部路点容差收紧到0.05m。

姿态监督只停止速度，8°触发、恢复到3°后继续，绝不写入姿态/方向；20°仍作资格失败判定。若停止导致卡住/超时，照常计失败。零停止命令不被近障投影变成逃逸运动。并发通用控制、真实急停和传感器断线尚需实机验证。

`control_contract.py`是只计算数组的实机接口适配库：按LaserScan角度及明确安装角度取60射线，部分视场/未知采样拒绝；World动作旋转成base_link Twist；70D观测要求校准和真实世界速度。它不发布cmd_vel，也不把命令积分冒充里程计。现有主目录ROS节点尚未部署替换，接入与原生ROS/Pi验收需恢复设备后完成。

候选参数见profiles/c26-v3-hybrid-offline.json，最终放行/拒绝以新目录`D:/c26_isaac/arm_runs/visual_alignment/20261013_navigation_completion/qualification.json`为准。即使仿真通过，hardware_motion_allowed仍为false。
