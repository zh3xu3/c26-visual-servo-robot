# 视觉对准 12 小时推进记录

窗口：2026-10-08T16:23:41Z 至 2026-10-09T04:23:41Z（北京时间 2026-10-09 00:23:41 至 12:23:41）。

范围：只推进已知纹理长方体的离线视觉对准软件；五个开环运动通道、夹爪手动。没有实机动作、串口发送、烧录、服务启动、旧抓放训练或 GPU 作业。

## 本轮检查与证据

- 复用隔离分支 `codex/feat-visual-recovery-20261008`，本轮开始时 HEAD 为 `a19c54c`。最新角点标注与图像回放评估仍未使用真实目标数据。
- 新鲜验收：`C:/Users/zzw/AppData/Local/Programs/Python/Python311/python.exe -B -m pytest -q visual_alignment/tests --tb=short`，`108 passed in 0.51s`，exit 0。
- 纯模拟闭环：显式合成对角响应矩阵、误差单位为归一化任务误差，10 个观测帧内完成 4 个五路 PWM 预览；最终误差为 0，夹爪通道写入为 0。此理想模型只核对控制器数学和命令白名单，不是仿真器、实机响应或精度证据。
- 模型失配反例：真实合成响应矩阵与控制器矩阵方向相反，控制器在 3 次连续误差增长后停为 `error_increasing`；同样不代表真实舵机或视觉行为。

## 路由与代码状态

- 默认安装路径中的 CLI 不存在。项目隔离配置指向 `codex.exe` 版本 `0.162.0-alpha.2`；router `doctor` exit 0。
- Windows `codex sandbox --permission-profile read-only` 探测失败，提示 `default_permissions requires a [permissions] table`。随后唯一新 router 任务 `visual-alignment-response-fit-20261009-a01` 实际结束为 `stopped_worker_failures`：4 次 Luna、2 次 Sol 均遇到执行器 `helper_unknown_error: setup refresh had errors`；无文件变更、无 RED 测试、validation 未运行。持久化 usage：输入 452,547、输出 3,612、cached input 286,976 tokens。任务状态保留在 `.multi-model-router/`；不可复用该 task-id 或继续重试。
- 因项目路由子沙箱未通过，不做代码修改；不改全局 Codex 配置、PATH、ACL、权限或锁。现阶段后续仅继续只读审查、已有测试和不写硬件的可复现分析，直到隔离执行器问题解决或获得明确的本任务代码通道授权。

## 现场门槛仍未通过

阶段 A 仍缺实际五路通道/方向/安全 PWM、目标长宽高与纹理、打开夹爪间距和指长、相机与内参安装一致性、五次独立人工示教及终点可观测性。阶段 B 没有目标专用三会话标注数据；关键点模型、实拍精度、100 回合仿真、ONNX、树莓派回放及现场调试均未验收。不得用本轮合成输入填补任何现场门槛。

## 下一步

### 16:23Z 后续离线推进

- 新增并提交 `docs/visual-alignment-response-fit-protocol-20261009.md`，规定同会话帧/PWM配对数据契约、五维归一化误差、漂移/死区/回差拒收、整会话留出和报告要求。协议明确真实PWM采集需独立动作授权；当前无匹配数据，尚无拟合工具或实物矩阵。
- 现有对准套件重新运行：`C:/Users/zzw/AppData/Local/Programs/Python/Python311/python.exe -B -m pytest -q visual_alignment/tests --tb=short`，108 passed in 0.42s，exit 0。D盘实查约51.94 GiB可用；CIM未发现命令行指向本项目的 Python/Isaac 进程。未启动GPU、串口或实机动作。
- 只读合成数值审计使用固定奇异值 `[1, 0.8, 0.5, 0.3, 1e-9]`、随机种子 `20261009` 和 200 组正交基：条件数约 `1e9` 的矩阵中，现有 `safety._is_full_rank` 接受76组，直接对角矩阵拒绝。该结果仅显示当前主元比值启发式不是不变量条件数门槛；它是数学合成诊断，不是物理测量，也未改源码。后续实现前要先写不同基变换下的失败测试，并预先冻结归一化条件阈值。
- 控制器级合成回放沿首个已接受矩阵的弱奇异向量施加25倍误差：最大PWM提议约`9.06e-6 µs`，整数取整后为零，100个新帧均`settling`、预览0，下一帧`budget`。没有设备输出；这说明病态矩阵应在构造/拟合门拒绝，现有控制器虽不误动作但会空等至预算退出。
- 只读追踪`safety.py`：未缩放消元主元比不是换基不变的条件性判断；阻尼解经±5µs裁剪后仍极小，取整成零后分支更新帧/时间并返回`settling`，没有超容差零可执行量的及时停止态。现有套件未找到这两个边界的回归断言。修复前需冻结归一化误差/指令尺度与条件门槛，并分别加换基一致性、零量化fail-closed的RED测试；真实舵机死区未知，不据此定实机阈值。
- 文档/进度提交：`0e3ad29`（拟合协议）、`67299b6`（条件性审计）和`465786a`（进度）。既有路由失败未重试；实际模型调用仍为前述4 Luna/2 Sol，token计量以持久化 usage 为准。

先由受控环境维护流程解决 CLI 子沙箱初始化；未解决前不再消耗 router 调用、不改项目代码。收到现场档案后核实阶段 A；在此之前保持离线且无硬件输出。
