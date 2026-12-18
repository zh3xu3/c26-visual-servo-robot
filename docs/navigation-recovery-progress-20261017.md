# 导航修复执行记录

2026-10-17。最新状态：本轮导航修复已实现并完成所声明范围的离线验收，详见文末最终交付及navigation-recovery-final-20261017.md；下文阻塞/在途状态是保留的历史。

## 本轮实际完成

- 复核隔离工作树HEAD 3113f299889c123103b9f4b8cfc299bf4a17051f，既有源码无未提交修改；保留缓存、旧路由记录与日志。
- 重新读取debug/TDD/verify/clawback及项目router技能，保存已批准方案 navigation-recovery-plan-20261017.md。
- 已核对原冻结布局：1:0及3:0的起点在现有膨胀边界内约0.09224m、0.09957m；0.10m内没有空闲格，因此按用户选择继续安全拒绝。不能仅增大吸附范围或启用区域目标就宣称这些起点可行。
- 新鲜复现原控制器：距离0.2489714866m+误差界0.0424264069m触发position goal uncertain within error bound。只是合成数据包根因复现，不是真实定位样本。
- 原有针对性测试58 passed/exit0：test_arrival_error_bound、test_coherent_benchmark、test_coherent_execution、test_goal_region。没有新增修复用例或生产实现；58通过不等于拟议修复完成。退出时pyreadline3析构输出WinError，未改变pytest exit0，原日志保留。

## 阻塞证据

证据目录：D:/c26_isaac/arm_runs/visual_alignment/20261017_navigation_recovery/。

1. runtime-doctor-command.json：指定9614f1d9b40d9c4f/codex.exe的doctor实际exit0，版本0.162.0-alpha.17.2；模型目录日志保留。首次展示日志时UTF-8解码失败是展示代码问题，已按原始字节检查；不是doctor失败。
2. runtime-smoke-command.json：实际gpt-6-luna、read-only、ephemeral子CLI exit1。runtime-smoke.stderr.log显示无法打开C:/Users/zzw/.codex/state_5.sqlite（SQLite code14）及初始化in-process app-server client拒绝访问(os error5)。stdout为空，没有实际工具读取成功。
3. 项目规则要求此类后端/沙箱初始化失败停止，不当成代码失败升级模型或绕过权限。未运行编码router任务、未更换CODEX_HOME/沙箱模式/旧PATH CLI、未重复调用制造预算消耗。
4. 本轮实际模型完成调用0；没有turn.completed usage，token计量unknown，不估算“节省”。doctor与CLI进程尝试不算模型成功调用。

baseline-proof.json保存实际pytest argv、退出码、HEAD和三份目标源码SHA；baseline-targeted-tests.log、arrival-root-reproduction.json保留原始证据。

## 继续条件

需要在允许Codex子CLI访问其正常用户状态目录及启动本地应用客户端的会话权限下继续，随后先重新做实际工具smoke。当前approval_policy=never，不能在本会话申请权限提升；不绕过限制。恢复后执行已批准方案，从RED测试开始。本轮仅更新方案/阻塞记录和session-continuity，未训练、连接Pi或启用运动，原自动化不恢复。

## 用户恢复权限后的实现接续（本节覆盖前述阻塞状态）

- runtime-restored-smoke-command.json实际exit0，Luna成功工具读取controller.py；turn.completed input46799/output133/cached35840。原exit1保留，没有切换CLI/用户状态目录或绕过沙箱。
- 路由任务approach/region/benchmark已完成；控制器新增默认stop的显式bounded_approach，地图/误差界/5s/2s进展/严格到达/故障锁存；规划器显式原点及合法起点、区域目标/返回线段检查；基准保持同源位姿并冻结参数/新源码SHA。主会话先6个基准RED，再6个执行边界RED、8个审查/包兼容RED后修复。新工作流manifest版本2，旧v1仍可验。
- 独立审查xr-20261017-374f35：首轮7问题已复现修正；round2 APPROVED。首次真实CLI因新依赖误要求旧v10缺件而exit1，已以版本化依赖修复并保留错误日志。
- 原冻结源码独立目录重跑baseline-20261043.json：48场景24到达/12不确定停止/12规划拒绝，原模型/扰动不变。第一候选candidate-paired-development：24到达/24拒绝，严格检查暴露AStar平滑路径切入膨胀边界，不能作为合格提升。
- 新checked-astar路由任务在7个真实AStar RED后执行，2Luna失败→Sol规划→Luna修正，63测试exit0；不缩膨胀、不清障碍、不移动禁入起点。round3/4又发现地图验证异常被吞后重试，2RED和候选查询RED后补不可清除故障传播；F001—F008均已fixed，F009修正待round5结果。
- 第二候选candidate-paired-checked保留：合法布局仍有短路点停止、NN偏离路线/延迟与栅格占用导致退化，未满足旧24不退化。为解决执行适配，显式候选benchmark开启project_route：仍实际调用NN，但仅将其速度投影到已校验路点方向、yaw0、单步不越过路点；默认API/默认stop未变。checked搜索增加软净空代价（1/2/3格邻域权重4/2/1），不改变占用或边的通过条件。新4RED后75针对性通过。明确是混合规划/执行适配，不称为纯NN提升。
- 当前运行：candidate-paired-projected-20261043（工具会话92136）；最终回归88931；独立复审round5会话6463。源码此时冻结，先查结果/进程，不重复启动。独立种子20261045尚未运行；需复审通过及配对旧24不退化后执行。不得把前两轮退化或旧源码的通过数称为最终候选成绩。

所有原包/模型/失败记录保留；无Pi/设备运动/GPU训练/上传/推送/合并/kill/自动化恢复。最终交付仍待上述收口，不得按前阶段v10完成状态宣称本次修复已完成。

## 最终r2冻结与在途验收（本节最新）

- 第5轮审查为REVISE：F001—F009 fixed，F010指出50ms路线投影却有.5s命令有效期。主会话2RED后分开sensor_valid_until与最多50ms的路线命令valid_until，38项目标测试通过；遵守最多5轮，不再声称APPROVED，最后修复未再次独立复审。
- 随后真实配对进一步复现毫米级栅格角穿越：resolution/2抽样漏掉占用格，下一帧才拒绝起点。1RED后用线段/全部触及格矩形的精确相交替代严格模式抽样，64项相关测试通过；默认模式未改。此修复也未新增独立审查轮次。
- 最终代码已冻结，独立新包unified-navigation-v11-r2.zip SHA c2b3f541fa6ccd381698b79c7dd0782d64380d06bb762a5328811164bbee09e6，56声明文件。独立解包independent-unified-final-v11-r2，沿用不继承全局site-packages的Windows/Python311干净venv，20项真实CLI/HTTP验收已符合预期。
- regression-release-r2.log：775 passed、10subtests、exit0；proof记录运行前后全部包内生产源SHA，source_stable=true。r1/更早回归和候选均保留，不能替代此版本证据。
- 当前仅两组CPU模型作业在途：paired-release-20261043（会话2553，原8布局×6profile×500步）和independent-release-20261045（会话44981，新8布局×6profile×750步）。从独立r2包/干净venv运行，源码/模型/噪声冻结；新种子结果不参与调参，先通过旧24不退化门再读取其结果。不要重复启动、kill或改包内源。源只要再变更必须重新核对资格。
- 截至本节记录，原对照32/48完成，布局5 base已报告到达；布局5 xy_bias仍因估计起点在禁入区被拒绝。新种子43/48完成，未据其结果调参。最终统计尚待，不能提前认定通过。
- 结果齐全后运行证据脚本audit_navigation_release.py：核对旧24到达、旧12拒绝、所有48+48分母、逐帧严格到达/零执行出口/无碰撞、噪声重算及所有source与ZIP SHA。再写最终报告、更新本记录与continuity、验证后本地提交，不推送。
- 路由实际Luna7/Sol1，input3193984/output37848/cached2867712；另Luna实际smoke46799/133/cached35840。原阻塞smoke无usage，审查usage unknown，不估算节省。router-usage.json逐任务保留。

## 最终交付（本节覆盖在途状态）

- 两组独立包模型作业均已exit0并结束。paired-release-20261043：32到达/16规划拒绝，原24到达无退化，原12拒绝保留；原12不确定停止中8到达、4因偏差后的估计起点非法而明确拒绝。independent-release-20261045：28到达/18起点规划拒绝/2guard安全停止，全部48分母保留，未据新种子调参。
- release-audit.json核对6180+5803条trace、唯一终止、严格到达、零实际执行输出、无参考圆碰撞/内部流水线错误/误报到达、相同配对噪声重算、新种子源冻结以及56个声明文件的ZIP/解包/工作树源SHA。原Worker/Detector字节不变。
- 新种子两次停止的误差界扫掠均不清空，当前速度扫掠也不清空；距离+界约.29141/.28957m，未满足.25m。independent-remaining-stops.json为冻结后诊断，不是继续调参。该保守局限保留，不称为导航零失败。
- 主审查旧5轮记录仍为REVISE、9fixed；新增命令期限与精确格校验修正另作一次限定范围的独立定点审查xr-20261017-e12371 round1，实际exit0/APPROVED/0findings。未改写旧报告或把定点审查冒充重审全部历史代码。
- 最终775 passed/10subtests/exit0及20步真实独立包CLI/HTTP验收保持有效；生产源冻结未再修改。最终包unified-navigation-v11-r2.zip SHA c2b3f541fa6ccd381698b79c7dd0782d64380d06bb762a5328811164bbee09e6，说明在包内REPRODUCE.md，交付报告navigation-recovery-final-20261017.md。
- 本轮离线实施和验收收口；Linux/ARM64/Pi实时性、真实定位界、轮动力学/停车/急停未验收，不启动训练或硬件动作。原模型、v10、所有失败、初始权限阻塞保留。最后执行本地提交，不合并/推送/上传/kill或恢复自动化。
