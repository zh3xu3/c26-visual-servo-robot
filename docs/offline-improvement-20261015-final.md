# C26 离线完善最终交接

授权截止：北京时间2026-10-15 10:21。截止后首次处理心跳时工具时间10:23:35，停止新增实现/测试/模型/GPU任务；自动化c26已通过应用工具暂停，10:24再次读取持久化状态为PAUSED。此后仅核对已有字节/证据、保存总结及整理已验证变更。

没有把排队心跳视为执行记录。最后一项实现和v9包验证在07:33前后已有证据；07:33之后至本轮没有新的已记录模型调用或试验，不宣称持续满十小时计算。未连接Pi、启用硬件运动、上传、合并、推送、删除或kill；PID39860保留，不重复询问既有结束许可。

## 已完成的六项离线工作

| 项目 | 已交付及证据 | 未完成边界 |
| --- | --- | --- |
| T1 导航与异常停止 | 真实ONNX JSON预览；过期/异常/逆时钟/无效标定停止；显式绝对XY位置误差界到达确认；原扫描全部量程有效性/近障停止，60束模型映射不变。执行输出始终零 | 无实际ROS通信、真实定位/扫描/地图标定或停车资格 |
| T2 姿态根因 | 自然竖直/俯仰/横滚响应、100Hz物理/20Hz控制、会话层隔离重复空PhysicsScene，全部子步峰值；原生时钟10控制周期约0.5s/50物理回调 | 直接基础速度不是轮电机动力学，原资产未保存；无实车姿态验收 |
| T3 鲁棒性与资格 | 可选区域目标基础192/192到达，压力191/192，0姿态/近障终止，1timeout保留；默认区域选项0。新事后检查拒绝缺/重复/跨suite重叠case_id，8旧报告原结果/分母未变 | 压力两处位置输入偏差叠加，非统一3cm定位模型；真实位置终止/地图守卫不等于完整定位不确定性；ID唯一不是RNG/来源证明 |
| T4 视觉只观察 | loopback同帧JPEG/框、过期/坏帧清空；捕获/读取时钟水位，旧帧推理前拒绝、回拨不复活过期框；实际CPU ONNX HTTP旧图回放通过 | 旧开发图不证明新图准确率，未验Pi实时采集/性能 |
| T5 模拟整机流程 | 导航/停稳/对准/人工确认/保持/返回/放置状态机；采样间隔>.5s重置停稳窗口，原时长/速度不变；真实CLI合成事件与ONNX虚拟运动学通过 | 不是物理停稳、接触或真实夹取/保持/放置验收 |
| T6 联合包 | v9独立88声明文件、两CLI/真实ONNX虚拟导航、12原扫描故障+12位置误差界兼容输入通过；任务/视觉/审计等未变模块按相同字节继承证据 | 无Isaac SDK/资产，不自动安装依赖、连接设备或启用运动；ARM64部署未验 |

## 最终产物

目录：D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/。

- combined-candidate-v9.zip，SHA256 eae3472570ea2a478b8e44c25f408baa1a4676a9ba34f575088e23b20d801f3a。
- combined-candidate-extracted-v9/：独立解压，bundle-demo-v9.json/log记录88文件及实际CLI/虚拟导航/24导航输入。
- regression-raw-scan-stop.log：最新代码完整575 passed/24.08s/exit0。该测试发生在截止前；截止后未重复测试，源码SHA与对应已验证proof一致。
- raw-scan-stop-cli-proof.json及input/output：12个真实CPU ONNX CLI合成传感器故障/正常输入，执行输出零；75项针对性测试通过。xreview-raw-scan-stop.txt：xr-20261015-ce945a round1 APPROVED/open0/实际exit0。
- goal-region-candidate-qualification.json、goal-region-stress-qualification.json及四组原报告/trace：独立原生192基础+192压力样本；物理终点核对复用同case，不另加样本。
- goal-region-stress-timeout-root-cause.json、goal-region-position-error-budget.json：保留超时20261035:2:2；预测偏置反馈中心距目标约0.318m，原0.25m规则下无法到达。原v4另有planner_blocked记录，未覆盖或改记。
- package-http-ordering-v7.json、package-http-v7.json：未变视觉模块真实HTTP/CPU ONNX旧图证据；模型/阈值未变。故障驱动误选0框图片及Windows路径转义失败均保留并修正，不当模型失败或虚构新图准确率。
- qualification-case-identity-proof.json、bundle-audit-v8.json：新事后ID检查、两独立CPU审计导入与8旧报告核对，无额外原生样本。
- deadline-finalization-audit.json：截止后仅暂停状态/源字节/包哈希/已有证据核对。

simulation/source是22份原生运行时的精确冻结源；audit/source是其后新的CPU事后资格检查；包根是最新CPU运行入口。source-versions.json明确版本/哈希与验证范围，不能把后两者冒称已经在原生或实机执行。原7源码/模型、两ONNX与v4-v8旧包保留，原始失败与驱动日志/缓存/路由状态不删除。

## 用户接下来需要做的事（按顺序）

1. Pi恢复后确认系统架构/Python及依赖，传回ARM64环境信息，在只观察模式校验包和真实相机流；确认旋转、时钟、帧率/延迟及独立新图结果。
2. 核对真实雷达角度/安装、no-return和自反射处理、地图/里程计/定位与可信XY误差界；ROS帧与规划小路点先只观察，不根据合成数据确认标定。
3. 核对STM32身份、USB/串口、固件/关节映射、零位/限位和急停；此任务没有代替这些确认或启用运动。
4. 人在车旁完成安全停止/低速/姿态/导航实测，再验证视觉对准、实际夹取/保持/放置及整机闭环，保留全部失败。

## 调用记录与收尾

原始扫描修复路由Luna1/Sol0，input182651/output1325/cached145152；总计Luna12/Sol0，input2719907/output26195/cached2291712，router-usage-raw-scan-stop.json。真实doctor、任务及对应validation退出0。独立审查usage unknown，不估算节省。

v9原始扫描修复在截止前已实现/验证/打包，本地Git整理在本次截止收尾执行；仅保存既有验证结果和已验证变更，不新增实现。此前完成提交截至8df9b5b，最终整理提交以git log为准，未跟踪缓存/路由目录不纳入。自动化已PAUSED，后续新任务需用户恢复授权。
