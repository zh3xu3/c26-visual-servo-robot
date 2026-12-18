# 模拟整机流程停稳采样连续性

2026-10-15 06:54，六项基础离线交付之后的新覆盖缺口。只修改CPU模拟状态机和包内合成事件，不连接Pi或硬件，不修改导航模型、原生仿真条件或验收门槛。

## 根因与修复

先按真实API启动10.0、导航到达10.1、低速采样10.2，再输入20.2低速采样。原实现返回aligning，把10秒未知采样空档当作停稳证据。settled_since只记第一帧，后续仅检查末帧与首帧相隔≥0.5秒；watchdog仅验证阶段超时，不验证停稳采样的连续性。此前完整回归未覆盖采样中断。

新增last_rest_stamp：采样/看门狗发现距离上次停稳测量超过0.5秒，就清空旧窗口，下一次新鲜低速测量重新开始累计。无关事件不刷新停稳证据；移动测量仍重置窗口。恰好0.5秒的间隔有效，不加epsilon或放宽原规则。原最少0.5秒、速度0.02m/s、角速度0.03rad/s、阶段超时、人工确认与motion_enabled=false均保持。

包内demo和原完整流程测试在10.2/10.8之间增加10.5测量，总停稳时长仍0.6秒，历史转换次数仍8；新增测量用于满足采样契约，不缩短时长或弱化断言。新版demo仍明确是合成传感器/人工事件。

这只约束有限采样的间隔，不证明真实设备在两次采样之间始终静止，更不能成为物理夹取安全许可。仍需真实里程计/测量频率、噪声、停止响应及低速整机验收。

## 新鲜验证

- deployment/test_settling_continuity.py：先7失败/2原行为通过、exit1，再实现。覆盖过长间隔、tick过期、无关事件、部分旧窗口不累加、新窗口、恰好上限和包内demo真实状态机。
- 路由实际验证数组：Python311/python.exe -B -m pytest -q deployment/test_settling_continuity.py deployment/test_mission_simulator.py deployment/test_offline_bundle.py deployment/test_kinematic_demo.py；47 passed、exit0。
- 完整新回归：navigation_optimization/tests、visual_alignment/tests、deployment五个对应测试文件及STM32两个安全测试；534 passed/21.22s/exit0，regression-rest-continuity.log。未用单测代替物理验收。
- settling-continuity-cli-proof.json：9个真实任务CLI进程均exit0，检查完整正常流程、中断、精确/超出间隔、移动、无关事件、传感器丢失与阶段超时。输入全部合成，无硬件动作。
- 独立xreview xr-20261015-9794e5 round1 APPROVED，总0/open0，实际exit0；审查usage unknown，保留会话和xreview-rest-continuity.txt。

## v6 联合包

产物根目录D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/。

combined-candidate-v6.zip，SHA256 b22fb2e69d3c24fe1257ecd258256d45020807322cdadca8e4f7acf7b7a9f4d1。独立解压combined-candidate-extracted-v6/：74声明文件哈希、两个CLI/真实ONNX虚拟导航、9任务故障CLI场景、12位置误差界CLI输入通过，bundle-demo-v6.json/log。视觉HTTP6旧JPEG同帧图像/框、过期与坏帧清空、测试线程正常关闭通过，package-http-v6.json/log；不是新图准确率或Pi实时采集。

包根是最新CPU入口；simulation/source仍为v5四组原生运行的22份精确冻结源码，profile仍是显式v5区域候选。两份ONNX、原7源码/权重、v4与v5旧ZIP均哈希未变。原生基础192/192、压力191/192与1次超时保持原记录，没有给新CPU停稳守卫补造原生或硬件资格。source-versions.json区分CPU任务/打包器新哈希和既有原生版本。

本轮路由Luna1/Sol0，input205556/output1716/cached168448。累计Luna9/Sol0，input2098496/output21627/cached1764864，router-usage-rest-continuity.json；实际doctor/任务/validation均exit0，无节省估算。

目前仍缺真实ROS通信、定位误差与地图/雷达标定、Pi/ARM64运行与实时视觉、STM32身份/映射/限位、实际夹取/保持/放置及整机闭环。授权截至10:21，09:51后不新增GPU；后续只处理新失败或实际覆盖缺口。
