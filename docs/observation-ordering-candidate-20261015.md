# 只观察图像服务时序修复

2026-10-15 07:06，处理六项基础交付之后的已复现覆盖缺口。只修改CPU只观察服务，不连接Pi、不改变OS时钟或模型/阈值，不启用硬件运动。

## 根因与最小改动

修复前实际API复现：时钟100下先处理捕获99.9的新帧，再处理99.8旧帧，latest返回旧帧且fresh。另一个复现：捕获100的检测在读取时钟102时stale，时钟回到100.5后重新fresh并返回原检测框。原实现只检查每次相对年龄，没有成功处理的捕获时间水位，也没有读取时钟的水位；过期读取仍保留原record。

同一store会话新增捕获/时钟水位。较旧捕获在推理前拒绝并清空可用结果；相同捕获时间重试仍兼容，后续正常新帧可恢复。decode/inference失败不更新捕获水位，成功处理但推理完成时已过期的帧仍计入成功处理时间水位。invalidate/坏帧不能清空水位，显式新建store/重启服务才重置会话。

用于新鲜度判断的本地读取时钟必须有限且不倒退；异常/回拨清空记录，latest返回unavailable/accepted[]，不抛异常或降低原水位。恢复后旧结果仍不可用，需新帧才能fresh。正常超过原max_age仍stale。1秒默认新鲜度、串行127.0.0.1 HTTPServer、JPEG大小/旋转/来源要求、同帧图像/框、模型与motion_enabled=false保持。

这只验证服务时序与失效契约，不证明视觉模型新数据精度、Pi实时采集性能或实机安全。

## 新鲜证据

- 新测试test_observation_ordering.py先9失败/2原行为通过、exit1。覆盖旧帧推理前拒绝、坏帧/invalidate保持水位、相同时间戳兼容、过期后时钟回拨、无效时钟及恢复、新store明确重置。
- 实际路由验证数组：Python311/python.exe -B -m pytest -q visual_alignment/tests/test_observation_ordering.py visual_alignment/tests/test_observation_service.py；19 passed/exit0。
- 对应最新完整回归545 passed/21.29s/exit0，regression-observation-ordering.log；没有重跑GPU或改变原生门槛。
- observation-ordering-http-proof.json：真实本机HTTP/CPU ONNX与旧JPEG40，旧帧400且模型调用数不增加；过期stale→注入store时钟回拨unavailable→新帧恢复fresh，同帧JPEG核对，测试服务正常关闭。只在store注入时钟，没有改OS时钟。不是新图泛化证据。
- 独立xreview xr-20261015-c7754a round1 APPROVED，总0/open0，exec8742实际exit0，源码未再修改；审查usage unknown，记录保留。

首次HTTP驱动误选ID3作为“有检测框”前置条件，实际旧记录是0框，服务返回200但断言失败；finally已关闭服务。保留first-driver.py/原log与observation-ordering-http-first-driver-error.json；改用此前已记录1框的ID40，原SHA、模型、阈值及所有故障断言保持，再运行通过，不当模型退化或降低验收门槛。

首次独立解包HTTP启动驱动把Windows Path的反斜杠插入Python字面量，被解释成控制字符，runpy在HTTP服务启动前失败。保留package-http-ordering-v7.log与first-driver-error.json；修正为as_posix，仅重跑失败的HTTP阶段，未重复已通过解包/CLI或修改生产代码。

## v7包与继承证据

产物根目录D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/。

combined-candidate-v7.zip，SHA256 fe097df5d83cb5047b15f39f9b53329ae6f2d77ba8a8b9387df781d119b26fe9。独立解压combined-candidate-extracted-v7/核对77声明文件、两真实CLI/真实ONNX虚拟导航通过，bundle-demo-v7.json/log。导航/任务入口、模型、配置、demo与已验v6逐字节一致；9任务故障/12位置误差界CLI证据继承v6，不伪装成本轮新增执行或新增样本。

新包实际HTTP故障验证package-http-ordering-v7.json及-fixed.log，检查实际模块导入路径在独立解压目录内；另package-http-v7.json/log完成6旧JPEG正常/过期/坏帧清空与服务关闭。二者均使用真实CPU ONNX，非Pi采集验收。

原7源码/权重、两模型、v4/v5/v6 ZIP及22份原生精确源码均未变。原生基础192/192、压力191/192及1超时保持原记录；新的CPU视觉服务没有原生或硬件资格。source-versions.json记录独立CPU服务哈希并区分冻结原生源。

本轮Luna1/Sol0，input179565/output1619/cached143104；累计Luna10/Sol0，input2278061/output23246/cached1907968，router-usage-observation-ordering.json。doctor/实际任务/validation均exit0，审查usage unknown，不估算节省。

仍需ROS/雷达/定位及可信误差界、Pi/ARM64部署与实时采集、独立新图准确率、STM32映射/限位、低速停止/测量与真实夹取保持放置闭环。当前无GPU作业，截止10:21；只继续实际新失败/覆盖缺口，09:51后不新增GPU。
