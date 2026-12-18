# C26 同源位姿导航验证：实际结果与边界

日期：2026-10-16。状态：CPU工具已实现并验证，未升级整车或实机资格。

## 实现与独立检查

新增 `navigation_optimization/coherent_benchmark.py`，复用真实AStar、planned_delta、PreviewController和原Worker ONNX。只构造一份估计位姿：规划使用它，规划相对增量也锚定到它，Worker输入不再次施加位置偏差。

模拟响应在body坐标处理，再用真实运动学yaw转换为world速度和积分；提供给控制器的是同一时刻的估计pose及明确声明的精确模拟world速度。真值只用于传感器生成、运动学、独立评分和参考圆碰撞评分，不用真值到达直接代替控制器到达。

保留原0.25m到达阈值、位置误差界守卫和0.08m原扫描停止条件；CPU预览8°与历史native20°用途不变。此工具只有XY/yaw运动学，不产生真实roll/pitch/竖直动力学证据。

Luna初稿helper测试通过后，真实CLI暴露失败；独立审查xr-20261016-fe7034确认8问题，5项high。主会话先保存9项执行失败测试，再修复速度维度、失败JSON、无限响应参数、body/world转换、到达计数、布局、扫描截断和终止trace；17项针对性测试通过，第2轮APPROVED/open0。原始失败日志/冻结/不完整输出保留，不计为完成场景。

## 冻结与实际入口

证据目录：`D:/c26_isaac/arm_runs/visual_alignment/20261016_offline_next_stage/`。

实际使用本机Python311执行：

```text
python -B -m navigation_optimization.coherent_benchmark --package D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/combined-candidate-extracted-v9 --output D:/c26_isaac/arm_runs/visual_alignment/20261016_offline_next_stage/n5-independent-20261043.json --seed 20261043 --layouts 8 --steps 500
```

实际exit0。正式记录前冻结源码/模型SHA、场景、噪声数组SHA和参数；8布局×6profile=48，不以开发连通性测试增加样本数。dt=.05s，最大建议线/角速度均.1；位置偏差固定(+.03,-.03)m，yaw偏差.03rad，扫描标准差.03m，响应延迟4步、tau=.2s、加速度限值.5，均为受控假设，不是实测设备参数。

场景包含有障碍和空场景；传感器/参考评分采用圆，复用规划器按既有逻辑施加额外膨胀。goal_region_radius在本工具源中固定0，不能把它当作历史原生可选区域目标的同条件复验。

## 全部48个结果

| profile | 控制器报告到达 | 不确定边界停止 | 规划拒绝 |
| --- | --- | --- | --- |
| base | 6 | 0 | 2 |
| xy_bias | 0 | 6 | 2 |
| yaw_bias | 6 | 0 | 2 |
| scan_noise | 6 | 0 | 2 |
| delayed_response | 6 | 0 | 2 |
| combined | 0 | 6 | 2 |
| 总计 | 24 | 12 | 12 |

没有timeout、pipeline_error、input_rejected或参考圆碰撞终止。没有把安全停止或规划拒绝改记成成功。

`n5-independent-audit.json`独立核对8432条trace：48唯一case、每case一个终止、输入truth与measured相位匹配、偏差只施加一次、相对路点锚定一致、body/world转换一致、噪声数组重新计算SHA一致、执行输出全部零。24个报告到达的真实运动学距离均严格<.25m，最大.24998464623627492m。

## 未到达原因及下一步

1. 12次不确定停止来自现有保守守卫。例如20261043:0:xy_bias：测得距离.24897149m，绝对XY界.04242641m，二者和.29139789m；实际运动学距离.28794606m，不能报告已在.25m内。守卫阻止错误到达，但当前停止策略不能自行进入更小的可靠区域。后续应研究显式、受限的误差感知接近策略并独立验收，保持现有默认守卫；不能将这些停止改成arrived或放宽门槛。
2. 12次规划拒绝来自2个布局在6个profile中的同类结果，错误为no nearby free grid cell；点目标规划与现有膨胀/吸附约束组合导致拒绝。原生可选区域目标及其历史资格另有记录。本工具不自动开启选项、移除障碍或改变条件来刷通过率。
3. 因此不能宣称导航已经完善。目前没有依据用更多策略训练修复规划拒绝或保守到达判断；训练/量化暂不启动。

## 与其他证据的区别

- CPU同源位姿验证不等于native物理仿真；直接位姿积分和一阶速度响应不是四轮电机、滚轮接触、摩擦或真实刹停动力学。
- 历史native基础192/192、压力191/192和1次timeout保持原样，不与本48例合并成功率，也不声称通过新的native资格。
- URDF静态轮关节/参数清单见asset-inventory.json；静态参数存在不等于安装、执行或标定通过。
- 无Pi、设备接口或真实运动；原模型权重、v9包和历史失败未覆盖。跨模块联调、ARM64与现场验收仍未完成。
