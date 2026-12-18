# 可选区域目标与到达误差确认

2026-10-15：v5是离线候选，原v4包及原模型保留。区域规划代码默认半径0，显式候选使用0.25m；没有自动启用硬件或加载ROS配置。

## 原生仿真结果

| 独立种子与范围 | 到达 | 保留失败 | 全部物理子步最大倾角 |
| --- | --- | --- | --- |
| 20261033，基础full | 128/128 | 0 | 0.00910416° |
| 20261034，基础near | 64/64 | 0 | 0.01125156° |
| 20261035，压力full | 127/128 | 1 timeout | 0.07989260° |
| 20261036，压力near | 64/64 | 0 | 0.01342500° |

每组源码冻结、case唯一计数和模型SHA均已核对，所有到达case的done实际物理世界坐标严格在原0.25m范围内；物理终点核对不增加样本数。没有姿态失败、近障终止或无效物理姿态。仍按原95%到达/1%姿态失败/2%近障终止门槛计算，基础和压力资格均通过，hardware_motion_allowed=false。原0.08m射线终止、20°姿态门槛及安全膨胀未改变。

这是已知地图A*、Worker、精细反馈与真实位置地图守卫的混合导航结果，使用原生Isaac物理、自然竖直/俯仰/横滚响应、100Hz物理及20Hz控制；不等同纯模型精度、真实轮电机动力学、朝向到达或抓取验收。

## 保留超时与误差预算

压力参数保持雷达标准差0.03m、每个输入环节位置偏差[0.03,-0.03]m、yaw偏差0.03rad、2—4步命令延迟。规划器偏差进入相对delta后由框架锚到真实位置，Worker再减一次偏差，反馈中心叠加成[-0.06,+0.06]m；不能称为统一3cm定位模型。终止与地图守卫仍使用真实位置，共享随机流也不是配对噪声轨迹。

失败20261035:2:2的区域端点距目标0.233434m，仅剩0.016566m最坏情况到达余量。预测反馈中心距原目标0.317962m，最后50物理采样均值与预测仅差0.000459m，原0.25m规则下超时。保留原750步、失败分母、输入条件及原始报告，没有把超时改成成功。连续膨胀几何必要误差预算约0.032773m只是不充分的几何界，不是实机定位证书。

## CPU只观察入口的独立改动

sample可显式提供position_error_bound_m：可信定位给出的非负、有限、绝对XY误差上界，单位米；不是标准差、协方差或从这组仿真拟合出的值。布尔、字符串、容器、NaN/Inf、负数及转换溢出均停机。大但有限的保守上界不会被缩小或伪造。

声明后使用float64全局测量距离，仅当距离+界严格<0.25m时确认arrived。名义距离<0.25m而误差圆触碰/跨越边界时返回stopped，原因含uncertain，候选与执行输出均为零，不调用策略。名义距离≥0.25m继续既有局部路点预览。缺失字段保留原名义判断，不提供物理到达精度保证。所有执行输出始终为零，motion_enabled=false。

守卫16 RED/4原行为通过，路由最小实现后54针对性测试通过；真实CPU ONNX CLI12个合成包全部状态与零执行输出核对。导航/视觉/doctor/STM32回归487项，另外整机/虚拟导航/包38项，互不重叠，共525项通过。两份回归日志记录实际范围，没有将较窄487项称为原505项相同套件。

新CPU守卫独立审查xr-20261015-7bca5c round1 APPROVED，总0/open0，实际exit0，未新增修改；xreview-arrival-error-bound.txt保留，审查usage unknown。

这项CPU修改发生在四组原生运行结束之后。simulation/source内22份冻结源码与包根新版CPU源码分别保存，source-versions.json记录两版本controller哈希；CPU守卫没有被上述384原生样本验证。该守卫解决到达确认的输入契约，不改变已记录超时的控制过程。

## 产物与边界

根目录D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/：

- goal-region-candidate-qualification.json、goal-region-stress-qualification.json：最终资格与范围；goal-region-qualification.json保留较早基础资格，pending文字是该时点的历史状态，最终状态以combined资格为准。
- goal-region-qualified-full/near.json、goal-region-stress-full/near.json及各freeze/trace：四组原生结果；逐帧trace保留本机，不重复塞进ZIP。
- goal-region-stress-timeout-root-cause.json、goal-region-position-error-budget.json：失败与预算证据。
- goal-region-frozen-source/：精确原生源码。
- arrival-error-bound-cli-proof.json及输入/输出JSONL、两份regression-arrival-bound日志：独立CPU验证。
- combined-candidate-v5.zip，SHA256 4d02f5c3b0bf034210502ef9c10c9620e70ab4e18981fca6cb7367179533c98e；独立解压combined-candidate-extracted-v5/，71声明文件完整性、两个CLI/真实ONNX虚拟导航、12误差界CLI输入通过，bundle-demo-v5.json。
- package-http-v5.json/log：独立解压中的真实ONNX HTTP6旧JPEG，同帧图像/框、过期与坏帧清空、测试线程正常关闭；不是新图精度或Pi采集验收。

一次profile元数据驱动误用sensor_stress字段报KeyError，保存goal-region-profile-driver-first-error.json，改为报告实际stress字段后生成profile；没有改原生报告或将此驱动错误当算法失败。

包不含Isaac资产/SDK依赖，不会自动安装ARM64依赖、连接Pi/ROS/串口或启用运动。还需真实雷达/地图/定位及误差上界、坐标标定、急停/低速试车、STM32映射与限位、Pi实时视觉、独立新图准确率、真实夹取/保持/放置与整机闭环。
