# 无人在场推进交付（2026-10-23）

本轮仅软件实现、历史数据和工程仿真；不打开STM32串口，不启动/重启Pi服务，不恢复画面消失排查，不烧录或运动。沿用用户批准的隔离工作树，原模型、原图和既有修改保留。

## 已实现的工作流

现有`deployment.offline_cli`新增`mission`入口。新任务核心通过适配器请求阶段动作；随包仅提供内存记录适配器，没有真实执行器。完整阶段为：预检→锁定颜色/目标→取物导航→停稳→对准→接近→人工闭爪确认→试抬→持续保持→区域导航→区域定位→再次停稳→下降→释放→撤爪→放后复检→返回待命。旧`mission_simulator`保留为历史兼容演示，不作为新任务验收依据。

每条证据要求任务、阶段、递增序号、时间、来源和安装/标定版本匹配。视觉阶段拒绝重复帧；命令确认不能推进结果阶段，人工确认单独记录。阶段超时或传感流超过0.5秒无更新停止；适配器失败、错区和掉落停止。停止后不续跑，重建实例也必须显式开始新任务。对准与抓放请求不含未经标定的舵机PWM或世界坐标。

抓稳规则要求可见、试抬至少20mm和保持2秒，核心另核对实际证据时间跨度；释放规则要求可见、正确颜色区域、夹爪空、已撤爪和稳定观察。所有未知保持unknown。这些是对输入事实的解释规则，**尚未实现从当前腕部相机可靠测得高度、抓稳或释放的真实感知器**，不能伪装实际抓放通过。

区域模块复用`DICT_4X4_50`，红ID1、蓝ID2。配置必须给安装版本、标记边长、标记平面上的边界与图像尺寸；单应变换只生成像素区域，不生成可用于机器人动作的米制位姿。错ID、重复、裁切、缺尺寸/边界或未知占用均不允许放置。检测框与区域相交可报告占用；只有另行验证过完整覆盖的检测器才允许以“无框”证明空区域，默认unknown。

## 核查与失败结果

Pi只读核对：aarch64；原检测模型SHA为`aa5793d39be2c5b68eaeee71ca02ea8c35627593f462491299ab18c7d252c36d`，导航模型SHA为`0d2b54d15c0dc105240df9c79f73665158f6eea58fe7c6cd3f3c43264f097fb3`。三个观察服务均inactive、PID0；仅CH340主控串口存在。版本清单记录历史板上协议验证，不把它当成本轮重新核验整片固件SHA。新软件仅放入独立离线测试目录，原release和服务不切换。

208张开发照片和16张无尺照片重新核对SHA/解码。仍属开发数据，200张目标框/负例、顶面角点与独立新会话待审核；不自动升级标签、不再要求补之前取消的9张照片。原五点最大拟合残差13.89mm。径向修正假设能在同五点开发拟合上降至2.32mm，但参数用到了全部五点，缺少相机内参和独立验证，禁止发布为毫米标定。除B之外的四点留一组合含三点共线，不能唯一约束单应矩阵；首轮诊断中这些留一数值已标为无效，保留失败报告，最终以`data-calibration-audit-r2.json`为准。

轮动力学完成新鲜单因素诊断：基线复现；直接RemovePrim未能抑制被引用的PhysicsScene，属于失败实验；改为SetActive(False)后确实只剩一个场景、步进错误消失，但车体仍不动。再只关闭滚子接触，四轮能跟踪±1.25rad/s，零目标后残余约7e-6rad/s；有接触时不能跟踪且车体位移仅约微米量级。由此将故障集中到接触/几何/约束条件，不能把“无接触轮子转动”写成底盘导航通过。未增加扭矩、未写运动中的根速度、未保存原USD、未重训模型。**T06有接触底盘动态仍失败。**

## 包及使用

交付为`c26-offline-v13-unattended-20261023.zip`，最终路径与SHA见本轮`.validation/unattended-20261023/`收口记录。包含原检测/导航模型、现有观察/回放入口、新任务核心、通信内存验证、少量已有图像回放样本、版本说明和现场检查表。模型未更换。

在解压后的目录运行：

```text
python -B -m deployment.offline_cli preflight --package .
python -B -m deployment.link_replay
python -B -m deployment.offline_cli mission --package . --color red
python -B -m deployment.offline_cli mission --package . --color blue
python -B -m deployment.offline_cli mission --package . --color red --fault sensor_lost
python -B -m visual_alignment.onnx_detection replay --config runtime.json --dataset fixtures/history/records.json --output replay-output-new
```

可用故障：sensor_lost、wrong_region、unknown_grasp、command_only、stale_frame、adapter_failure、late_event。回放输出一律标记`motion_enabled=false`、`hardware_qualified=false`、`automatic_success=false`。生成的就绪和抓放事实是合成确认，不是来自实机图像。历史图像ONNX回放单独记录，不与合成任务成功混算。

## 回现场后的顺序

1. 确认动力关闭、相机恢复连接、安装版本与图像方向；先只观察。
2. 核对0—5号通道、夹爪、关节方向、限位、当前姿态和停止保持策略；未核对不启用动作。
3. 另行明确受监督单步范围，验证实际停止/断联/重连和局部响应。
4. 用已确认响应完成当前安装标定；无尺像素参考不替代毫米换算。
5. 固定底盘，先人工闭爪参考，再分阶段抓放；真实抓稳/释放不可见时保持unknown。
6. 最后接入实际定位、轮向、停车与携物导航；当前离线包不得直接启动自动抓取或整车搬运。

独立代码审查仍待补：项目router doctor配置的CLI路径失效；沿用用户授权主会话执行。新Luna/Sol调用0，token计量unknown。Windows/Linux/Pi实际验证记录与失败产物分别保存，不以其中一个平台代替另一个。
