# 原始扫描不能因模型降采样丢掉停止信息

2026-10-15 07:33，只修复已复现CPU导航入口覆盖缺口，不连接Pi、不修改模型或原生验收门槛。

## 根因与最小修复

修复前实际API：360束原始scan的索引1设为0.04m或NaN，控制器仍返回preview及约[0,-0.1,0]候选速度。该角度未被最近角度映射选入模型60束，原合法性及最小距离检查仅在选中束上执行，近障和未知信息被丢掉。原位于选中束的近障测试无法覆盖这个缺口。

scan_rays现在先检查全部原始量程有限且非负，再按原算法形成60束模型输入。它仍是纯转换，不在该helper中引入0.08m停止规则。控制器在策略调用和名义到达之前，按原量程float64最小值严格<0.08m停止；恰好0.08m仍按原规则允许，不加epsilon或增大门槛。

60束目标角、最近束选择、0—10m裁剪、float32/raw70D Worker输入、安装角与正反扫描支持、位置误差界、各标定/地图/路线/时间/姿态检查、候选上限和actuator全零保持。模型文件未修改。NaN/Inf/负量程不自动解释为空闲空间；实际雷达no-return/自反射/时钟/安装角处理仍需实测标定。

这只证明软件停止预览的输入契约，不能代替实际全角雷达覆盖、SDK检测、真实停车距离或硬件急停资格。

## 新鲜验证

- test_raw_scan_stop.py先13 RED/2原行为通过；补“近障优先于名义到达”后最终14 RED/2通过、exit1，再实现。测试索引1/2/3/359未选中的近障、NaN/Inf/负值、旧预览清空、反向扫描/安装角、原量程精度、恰好阈值及原映射/dtype。
- 实际validation数组：Python311/python.exe -B -m pytest -q navigation_optimization/tests/test_raw_scan_stop.py navigation_optimization/tests/test_control_contract.py navigation_optimization/tests/test_controller.py navigation_optimization/tests/test_arrival_error_bound.py；75 passed/exit0。
- 完整新回归575 passed/24.08s/exit0，regression-raw-scan-stop.log。
- raw-scan-stop-cli-proof.json/input/output：12个实际CPU ONNX CLI合成包覆盖正常、未选近障、绕回角度、未知/负距离、反向/安装角、阈值、到达优先级及新帧恢复，状态与候选停止/执行零均核对。NaN/Infinity是Python JSON入口故障注入，不是通用RFC JSON或真实雷达记录。
- 独立xreview xr-20261015-ce945a round1 APPROVED，总0/open0，exec3535实际exit0，未再修改源码，reviewusage unknown。

## v9包与来源边界

根目录D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/。

combined-candidate-v9.zip，SHA256 eae3472570ea2a478b8e44c25f408baa1a4676a9ba34f575088e23b20d801f3a。独立解压combined-candidate-extracted-v9/：88声明文件哈希、两个真实CLI/真实ONNX虚拟导航、12原扫描故障输入及12既有位置误差界输入的新源兼容性回放全部通过，bundle-demo-v9.json/log。

包根controller/control_contract是本次CPU源，source-versions记录两者新哈希；旧position-bound日志保留作为历史，新包实际重新验证对应12输入兼容性，没有用旧哈希冒充新版本。任务/视觉/事后审计/模型/配置/demo与已验v8逐字节一致，继承其未变验证，不重复旧图HTTP或审计用作新样本。

simulation/source仍为22份精确原生源码，新的两个CPU修改没有在此前原生运行中执行。audit/source仍是独立事后计数检查。原7源码/权重、v4-v8 ZIP及原生源/报告均未变；原生基础192/192、压力191/192及1超时保持，没有给新CPU守卫补造原生/实机资格。

本轮Luna1/Sol0，input182651/output1325/cached145152；累计Luna12/Sol0，input2719907/output26195/cached2291712，router-usage-raw-scan-stop.json。doctor/真实路由任务/validation exit0，审查usage unknown，不估算节省。

未完成仍是ROS/实际雷达与里程计/地图/可信误差界标定、Pi/ARM64与实时视觉、独立新图准确率、STM32身份/映射/安全限位、实际停车/低速/夹取保持放置整机闭环。截止10:21、09:51停新增GPU；后续仅实际新失败/覆盖缺口。
