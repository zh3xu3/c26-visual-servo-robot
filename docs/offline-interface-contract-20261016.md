# C26 离线联调接口契约与待验证矩阵

日期：2026-10-16。状态：从当前源码提取的契约与适配设计；尚未实现统一适配器，以下测试矩阵不是已通过测试。

## 已确认的接口差异

| 来源 | 当前实际接口 | 联调时必须补齐 |
| --- | --- | --- |
| PreviewController | sample 与 now；map 坐标、米/弧度；有效性布尔值；三类时间戳；preview/arrived/stopped；建议速度与始终零的执行速度 | 回合归属、来源、单位、时钟映射和样本身份；不能仅凭字符串 arrived 填充虚构距离 |
| ObservationStore | 已旋转 180° 的 320×240 JPEG；字符串 frame_id；captured_at；recorded/camera 来源；fresh/stale/unavailable | 离线入口仅允许 recorded；显式 episode 和颜色选择；保持帧/时间/模型绑定，不重复旋转 |
| FrameObservation / TargetEstimate | 字符串 session_id，非负整数 frame_id，240×320 RGB；估计与同一会话/帧匹配 | 与 HTTP 字符串 ID 的无碰撞映射；两类接口不能直接互换或截断 ID |
| MissionSimulator | kind/stamp 事件与 now；导航到达要求 distance；对准要求 error_pixels/reference_valid/target_valid；人工确认字段 | 自动事件须来自具体模块结果；运动/确认来源标记；不允许输入伪造 navigation_arrived 或 aligned 冒充模块输出 |
| CPU 检测器 | red/blue 框、color support、pose_available=false、grasp_ready=null | 框中心不等于夹取位置；没有有效参考时不能产生对准事件或推断 3D 可抓取 |
| 包检查器与旧 doctor | 联合包 manifest 是 schema/motion_enabled/files；旧 doctor 要求 path→hash 映射及另外四模型 | 独立适配联合包预检；旧 doctor 对 v9 的失败不是 v9 文件损坏 |

## 回合外层契约（拟实现）

由唯一回放驱动持有 episode_id、目标颜色、时钟与模块实例；外部记录只提供观测和显式模拟设备/人工报告。

- episode_id：本回合非空唯一字符串。切换回合须显式开始并重新创建或重置各组件；旧确认、旧参考、旧图像不得继承。
- event_id：本回合内唯一；来源记录 SHA 与原始记录 ID 保留。重复事件不得延长停稳或重复确认任务。
- source：recorded_image、synthetic_sensor、synthetic_rest、simulated_human_confirmation；start/tick/stop 使用 replay_control。不得以 camera/real_hardware 标记本阶段输入。
- clock：一个回放单调时钟，单位秒；捕获/测量时间通过明确的原始时钟域与转换关系映射。未知转换直接拒绝，不把 UTC、单调秒和相对帧序号直接比较。
- units：map_xy=m、yaw=rad、world_velocity=m/s 与 rad/s、image_xy=px；frame=map；禁止从数值大小自动猜单位。
- target_color：red 或 blue，属于回合配置。颜色切换使旧选择与参考失效，不允许继续使用另一颜色的框。
- provenance：由回放驱动另行记录源码/模型/配置 SHA、数据路径及记录 SHA；发生转换时保留原值和转换参数。当前严格包头不新增任意顶层字段，来源细节保留在 payload 和输出报告。
- motion_enabled=false，actuator_twist=[0,0,0]：联调输出的固定不变量。建议速度另列，不能接实际通信出口。

保留现有兼容 API，在新适配层强制外层契约；不为兼容旧 JSON 省略来源/单位而静默推断。新测试与旧组件兼容测试分别运行。

## 事件生成规则

1. 导航：调用真实 PreviewController 和真实 ONNX。只有本回合有效导航样本得到 arrived 后，适配层才可基于同一 pose/goal 计算 distance 并发出 navigation_arrived/return_arrived。沿用绝对 XY 误差界规则；误差界来源未知不可虚构。局部路点到达、策略失败与全局到达分别保留原因，stopped 不能变成 arrived。
2. 停稳：来自 synthetic_rest 测量，保留 measured stamp、线/角速度；原 .5s 持续时间、.5s 最大测量间隔、.02m/s 与 .03rad/s 阈值不变。tick 和图像更新不能代替速度测量。
3. 视觉：先验证输入身份、方向、时钟与颜色，再调用真实 OnnxCubeDetector/ObservationStore。检测过期、空框、多个候选无法消歧或来源不匹配，均不能发出 aligned。
4. 对准：必须有同一已声明坐标空间的有效参考与目标。拟支持固定平面、固定参考的 2D 像素误差，原阈值 3px；参考若是开发图片或模拟值，标明其来源和适用范围。不能由框大小推断真实距离，不能由检测结果生成物理抓取资格。
5. 确认：human_grasp_confirmed、hold_confirmed、human_place_confirmed 只能显式来自 simulated_human_confirmation。自动补成 true、用检测到物块代替 held、缺省 released=true 均拒绝。
6. 故障：导航/视觉模块无效或停止、传感器/通信丢失、阶段超时、非法输入进入对应停止/未知状态；不消费后续旧成功事件。重启需新回合及明确 start，不能自动续跑。

## 当前不变的时间门槛

导航 max_age 默认 .5s；任务输入最大帧龄 .5s；观察服务 max_age 默认 1s。联调使用各自检查与跨模块约束的交集，不把较宽的视觉期限用于延长任务事件有效性。任务默认阶段超时 30s，可显式配置，不能事后改长让失败通过。

原生仿真 20° 姿态失败门槛与 CPU 预览 8° 停止门槛用途不同，保留各自条件，不能统一改成较宽阈值。

## 先写的失败测试与真实入口验收

以下为待实现矩阵，不是当前测试结果：

| 组 | 失败输入或场景 | 期望行为 |
| --- | --- | --- |
| 身份 | 旧 episode、重复 event、碰撞的字符串/整数帧映射、帧与估计错配 | 拒绝且不推进，不刷新任何有效期 |
| 单位/坐标 | cm 冒充 m、degree 冒充 rad、base_link 冒充 map、缺少时钟转换 | 明确拒绝，不能靠猜测接受 |
| 时间 | NaN/Inf、未来/过期、乱序、回拨、混合 UTC 与相对秒 | 清空或停止；旧结果不能复活 |
| 导航 | 原始雷达异常、定位失效、路点刷新、到达边界重叠、策略异常 | 保留原因，禁止伪造全局到达，执行输出零 |
| 视觉 | 移走/遮挡/换色、多目标无法消歧、重复旋转、无参考、过期图 | 无对准/无夹取确认，不消费旧框 |
| 停稳 | 速度超限、采样空档、无关事件插入、重复测量 | 停稳窗口按原门槛重置，不能跳转 aligning |
| 确认 | 缺 held/released、来源伪造、旧回合人工确认、越阶段确认 | 拒绝或停机，不自动补成功 |
| 生命周期 | 停止后继续送成功事件、重启恢复旧任务、超时后晚到事件 | 保持停止；新回合需明确开始 |

验收须包括实际 CLI、真实 CPU ONNX、实际 HTTP 同帧回放与逐回合 JSONL；单测通过不等于真实服务或整机已联调。首次运行时失败已恢复；现已新增 ReplayContract 包头校验及38项针对性测试并通过独立审查，包括非负且不超过1e12秒的时间戳。上述矩阵中的跨模块适配、确认与图像关联仍属N2待办，不能将包头通过当作整机联调完成。
