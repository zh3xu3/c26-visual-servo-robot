# C26 无树莓派下一阶段执行进度

2026-10-16：用户已授权开始执行 [计划](offline-next-stage-plan-20261016.md)，要求适合的工作使用 Luna 并减少 token 消耗。不设原十小时截止；未恢复旧自动化，也未创建新后台定时任务。

## 当前结果

下表为首次启动快照；后续恢复和最新执行结果见文末“运行时恢复后接续”。

| 阶段 | 状态 | 本轮实际结果 | 尚缺 |
| --- | --- | --- | --- |
| N0 | 基线审计完成 | v9 ZIP 哈希一致；88 声明文件逐一 SHA 核对；7 份当前关键源码与包内相同；独立包 verify/demo exit0 | 后续变更须重新冻结版本 |
| N1 | 契约梳理完成，适配待实现 | 已对照真实源码形成接口、来源、时钟、单位和事件生成规则与失败矩阵 | 失败测试、生产适配器及新鲜验收 |
| N2 | 未开始实现 | 确认独立演示能运行，但不将其写成跨模块联调完成 | 统一驱动、真实模块事件与故障序列 |
| N3 | 兼容性问题已复现 | 旧 doctor 对 v9 exit1，错误包含 Missing file: schema/motion_enabled/files 和四个旧模型；联合包 verify 正常 | 联合包专用预检与复现入口 |
| N4 | 现有数据审计完成，评估工具待完善 | 100 图文件 SHA、尺寸/解码与旋转元数据核对；候选训练40/验证60，去掉22模糊图后有效训练31、草稿验证47；训练31已批准，验证47未逐帧批准 | 独立测试集及可靠精度结论、评估工具 |
| N5 | 历史根因核对完成，新增验证待做 | 超时20261035:2:2及双阶段误差叠加记录保留，未新增原生样本 | 同源定位误差、执行响应模型与独立场景 |
| N6 | 未启动 | 未发现需要立刻训练或量化的新证据 | N2—N5结果决定 |
| N7 | 未开始 | 保留原 v9，不生成只有文档变化的伪升级包 | 实现与验收后独立打包 |

## 运行时阻塞与额度策略

项目指定 router Skill：`E:/ai_code/.agents/skills/multi-model-router/SKILL.md`。其规则为“Backend or schema failures stop the task without being treated as evidence that the code task itself failed”。项目 AGENTS 另要求子沙箱已验证可执行后才调度实际开发。

1. 默认 doctor 失败：配置指向已不存在的 c6fe824d725f02d7/codex.exe。
2. 发现实际安装 `C:/Users/zzw/AppData/Local/OpenAI/Codex/bin/9614f1d9b40d9c4f/codex.exe`；实际 version 输出 `0.162.0-alpha.17.2`。
3. 创建项目内 `.multi-model-router/router-20261016.json`，仅改指向上述实际 CLI，关闭路由并发、收紧专家摘要上限；默认调用预算和模型保持。未改全局配置或任何审批/沙箱开关。
4. 该配置 doctor exit0，目录模型列表可读；随后一次实际 `exec -m gpt-6-luna -s read-only` 工具读取 smoke 在模型开始前 exit1：用户目录 state_5.sqlite 无法打开，in-process app-server 初始化拒绝访问。doctor 成功不等于实际模型/子沙箱可用。
5. 不重复运行失败 smoke，不切 PATH CLI、不复制认证、不改 CODEX_HOME、不绕过审批，也不把它当代码失败升级 Sol。编码阶段因此暂缓，继续只读调查与文档/审计产物。

本轮路由编码调用0，Luna完成调用0，Sol完成调用0；CLI smoke尝试1次、失败于初始化、完成模型回合0，无 turn.completed 用量事件，input/output token 记 unknown。没有可计量的 token 节省率。

账号用量工具本轮快照：五小时使用25%（剩余75%），周使用5%；这是随时间变化的账户读数。当前阻塞并非配额耗尽。控制消耗采用：小任务、自包含短提示、限定文件与对应验收、路由串行、摘要复用、不重复无信息增量的试验。Luna也可能占用账户共享限额，不承诺能绕开额度。

恢复依赖：当前用户 Codex 运行目录的正常访问/CLI启动需要在本机环境恢复后重新验证。当前会话无提权权限，不尝试在受限环境外修改权限或状态数据库。恢复后从独立新 task-id 继续 N1，不重放失败或历史已耗尽任务。

## 数据审计结论

来源：`D:/c26_isaac/arm_runs/visual_alignment/20261011_dataset_v1/`。只读审计，没有改标签、重分组或复制训练集。

- 100 张图完整性/解码/尺寸通过，旋转仅核对元数据，不据此宣称独立确认物理安装方向。
- 训练/验证没有 session、clip、条件组或精确 SHA 重叠；这不证明验证图未参与以往开发。
- 训练候选40含9张 ambiguous；验证候选60含13张 ambiguous。排除后31/47，全部22张模糊图保留。
- 元数据 dHash 的跨组距离≤4有4对，作为待目视核查的相似候选；不能直接判定泄漏或删除。
- 未确立独立新测试集；草稿标签指标不能称为最终准确率。无此条件，不盲目重训。

## 实际产物与验证

证据目录：`D:/c26_isaac/arm_runs/visual_alignment/20261016_offline_next_stage/`。

- baseline-audit.json：v9 ZIP/88声明文件 SHA、当前7源码、HEAD和原生/CPU/事后审计版本边界。
- baseline-entrypoints.json 及各 stdout/stderr.log：实际 argv、cwd、退出码与结果。两次入口均从 v9 独立解包目录执行，未使用源码工作树替代包内入口。
- runtime-gate.json：已观察到的实际CLI路径/版本、doctor与smoke结果、项目覆盖配置SHA；错误依据为本轮工具输出，不是声称另存了完整原始CLI会话。
- dataset-audit.json：100图逐项核对、分组、批准状态与相似对审计；不是新模型评估。
- 本工作树 `docs/offline-interface-contract-20261016.md`：实际接口差异、适配设计和待执行失败测试矩阵。

实际既有命令（Python为本机Python311）：

```text
python -B -m deployment.offline_bundle verify --package D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/combined-candidate-extracted-v9
python -B -m deployment.offline_bundle demo --package D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/combined-candidate-extracted-v9
python -B deployment/doctor.py --root D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/combined-candidate-extracted-v9
```

前两项exit0；第三项为不兼容复现，预期exit1。没有把它记为预检通过；代码未修复。没有重跑575回归，没有新GPU训练/仿真、Pi连接、运动、合并/推送/上传、删除或kill。既有工作树用户文档与缓存保留。

下一项：实际子运行时恢复并验证后，按契约矩阵先失败测试，再给 Luna 一个仅限 N1 适配器的任务；主会话完成独立集成验证，之后推进 N2。

## 运行时恢复后接续（2026-10-16）

用户更新当前会话权限后，实际同一路径CLI Luna只读工具读取已exit0，thread `01a1431f-df9c-73e2-ae44-b18ce6045bda`；input46719、cached34304、output100。新doctor实际exit0，完整目录输出仅存证据日志，未重复输出到会话。runtime-restored.json记录本次结果，先前拒绝访问保留为历史失败。

- N1：`deployment/replay_contract.py` 与对应测试已由路由Luna实现，原始缺模块RED后GREEN；主会话另复现巨大整数时间戳溢出，2 RED后由Luna最小修复。本轮主会话新鲜验证38 passed/exit0，n1-green.log；尚待独立审查。合约约束回合/事件身份、颜色、来源、时钟域、单位、有效期、顺序、JSON兼容与输入副本，不接设备。
- N1路由任务 `c26-n1-envelope-20261016-1320` completed，Luna1/Sol0，input404907/output6451/cached368512。
- N2任务 `c26-n2-replay-20261016-1326`：两次Luna将提示中的文件简称错误归为deployment目录，误报controller/detector缺失；主会话已检查真实文件均存在。未产生driver，只有上述时间戳修复；不能宣称联调完成。
- N2随后升级摘要构建失败：先前将expert_max_tokens收紧到2400，不足保存完整任务。已按实际异常恢复默认12000，不改变调用预算。工具未正常收尾留下lock，PID43828已核对不存在；删除该确切锁的许可已向用户提出，未获许可不删除，也不换task-id重置本任务失败次数/预算。后续恢复同一任务时补全所有真实路径。
- N3独立任务 `c26-n3-doctor-20261016-1338` 已按真实完整模块路径提交给Luna，验收数组保存n3-task-request.json；运行结果待核对。与N2锁无关，不用它绕过N2预算。
- N5静态资产清单已保存asset-inventory.json：4轮continuous关节、各effort10/velocity15、半径.04m，传动声明0；这只是URDF内容，未验证轮接触/电机动态或启动原生仿真。

实际新增模型调用与失败均纳入计量，不将失败当作节省。现有锁、任务状态、历史报告和原模型保留；未连接Pi或启用运动。

## 第一批工具交付与导航验证接续（本节覆盖前述状态）

- N1 输入契约：实现已通过38项针对性测试；极大整数时间戳2RED→GREEN。N1/N3/N4独立审查 `xr-20261016-1a7a25` 第3轮 APPROVED，6项发现全部fixed、open0，实际exit0；审查记录保留，不执行清理删除。
- N3 联合包预检：新 `deployment/bundle_doctor.py` 已实现，正确支持实际 Worker 的符号batch元数据及单样本CPU推理。真实v9首次失败保留为n3-real-doctor日志，动态batch与检测输出类型2RED后主会话最小修正；n3-real-doctor-fixed-proof.json为实际exit0。原 doctor 未修改。
- N4 评估工具：新 `deployment/visual_evaluation.py` 已实现。审查发现按颜色FP归属、present/absent计数、JSON结构、巨大box整数、CLI错误报告、排除数据重复误判等6项，全部经失败测试复现、修正、复审。再补颜色类型4个子案例及预热时序测试；最新N1/N3/N4针对性60 passed/10subtests。
- N4真实CLI：100图审计54present/24absent/22ambiguous；31批准训练图与显式选择的47草稿验证图均跑实际CPU ONNX。默认验证拒绝草稿(exit1)；实际评估仍仅开发诊断，绝不把旧图或草稿结果写成独立泛化精度。命令和源码指纹为n4-cli-proof-fixed.json；原始错误统计输出保留。
- 前一轮完整回归 `regression-current.log` 为634 passed/6subtests/exit0，发生在最后颜色字段守卫和N5新增之前，不能冒称覆盖当前全部新源；新完整回归在N5最终源码冻结后再执行。
- N3独立环境：`tools-validation-copy-v1/`复制原v9并增加3份工具及版本说明，新manifest92声明文件；不是N7完整整机发布，不含N2driver。全新Python311 venv不继承全局site-packages，实际安装固定4项主依赖并记录完整transitive freeze；从副本目录执行预检、原演示exit0及默认草稿拒绝exit1。clean-environment-proof.json记录5个实际步骤，windows-python311-tested-requirements.txt仅适用于本次Windows环境，ARM64未验。
- N5：Luna新增CPU coherent_benchmark初稿，原helper测试通过不等于CLI通过。首次真实CLI因四维velocity及inf报告失败，n5-first-cli文件保留。独立审查 `xr-20261016-fe7034` 确认8问题（5high）：速度维度、非有限失败记录、无限加速度默认值、body/world转换、真实位置到达冒充控制器到达、障碍布局缺失、近障扫描被裁掉、终止trace与时间相位不一致。
- N5修复：主会话先9个执行失败测试，再修正为同一估计位姿、同一控制器实例、body响应→真实yaw运动学转换；控制器到达与真值评分分开，保留原.25m/8°CPU和20°native用途差异；扫描0到10、旧.08guardian不变；所有终止/异常有trace、失败保持JSON有限，原模型不变。17项目标测试及实际devCLI6profile/50步exit0（全部超时，作为短时工具连通性验证，不冒充成功）。N5独立复审及冻结后新种子验证仍待完成。
- N2仍等待先前残留锁删除确认；不重复询问，不以新task-id或主会话偷偷重置/绕过这项任务的路由预算。
- N6暂不训练/量化：现有图不是独立测试，已测Windows开发回放p95约12ms不是Pi实时性能；暂无据此改权重的充分理由。
- N7完整整机候选尚未产生；独立工具副本不能称为最终统一整车发布。

当前路由编码累计Luna6/Sol0（包含N2两次失败），input2990013/output39123/cached2732032；另有运行时smoke Luna1 input46719/output100/cached34304。router-usage-current.json保存逐任务；独立审查计量unknown，不估算节省。

## 本轮验证收口（最新）

- 最新完整回归regression-final.log为652 passed、10subtests、exit0，对应4份新生产源SHA见regression-final-proof.json。N1/N3/N4审查round3和N5审查round2均APPROVED，实际exit0/open0；记录全保留。
- 新CPU种子20261043已结束，exec3909完成。48场景全部保留：24控制器到达、12不确定边界停止、12规划拒绝，无timeout/参考圆碰撞/内部流水线错误。独立核对8432条trace及噪声数组；报告到达的实际运动学距离均<.25m，max .24998464623627492。详见coherent-navigation-benchmark-20261016.md和n5-independent-audit.json。
- 12个误差界停止与12个点目标规划拒绝仍需后续处理，不能叫导航完善；没有重训或放宽阈值。native轮动力学与实机资格未新增，原native结果不变。
- 本地offline-tools-v1.zip为92声明文件逐项复核的工具副本，SHA256 5ee3e29c5eef2fd3988d5344335f1717615e775d2fd8f39c2749b80151450d0e。副本3源与当前工作树逐字节一致；只包含N1/N3/N4工具，不含N2driver或N5新基准，不冒称N7统一整车候选。clean-environment-proof.json为全新Windows/Python311环境5项实际步骤。
- N1/N3/N4及文档已本地提交06c9bf1；N5已验证源码及本节记录另行本地提交后以git log为准。不合并/推送/上传。
- N2仍待用户对同一个残留锁的删除确认；持久化status=running是异常退出遗留，PID43828不存在，不代表后台仍执行。尚未创建driver、统一任务入口或完整整机新包，不能重开同任务来重置预算。
- 现在无Pi/硬件动作、GPU作业或新的后台自动化；原c26自动化保持暂停。后续先处理已有确认，再恢复同一N2任务，补全准确模块路径并保留调用次数；之后推进统一入口与整机候选。暂不启动缺乏新证据的训练/量化。

## 2026-10-16 最终交付（本节覆盖前述待办）

用户再次要求“把计划完成”，本轮沿用隔离工作树继续。新鲜确认PID43828不存在后，仅恢复此前明确说明的N2残留锁，保存恢复前状态及锁内容；不重置task-id/调用预算、不kill。N2路由累计6次后stopped_worker_failures：路径简称误读已纠正，但后续子任务误称未收到验收命令；主会话按其manual continuation状态完成代码，保留失败计量，不伪造router成功。

- N2：新增deployment/replay_driver.py，先缺模块RED，补真实组件完整流程与输入/雷达/推理/图像/确认/超时/重启/停止锁存测试后GREEN。以实际控制器到达、真实框与开发参考误差推进，确认必须显式模拟bool；共用回放时钟，出口恒零。红蓝真实ONNX各11事件流程在独立包/干净venv复现。
- N3：Luna新增offline_cli.py与测试；主会话复现漏传--package的1RED并修复。统一preflight/replay/observe/evaluation支持结构化失败、端口占用拒绝及自有服务关闭；offline_bundle增加版本化工作流文件集，原v9继续兼容，新包缺工作流条目拒绝。
- 独立审查xr-20261016-d9afcc：初轮4项，6RED后修复；复审新增到达状态被tick覆盖，1RED后修复。第3轮APPROVED、5fixed/open0。两次旧审查N1/N3/N4与N5结果不变。未删除审查记录。
- N4/N5补充：120帧实际HTTP同帧/过期/错误旋转验证；60个静态真值下位姿漂移/跳变数据包与5个时间/丢帧边界诊断。它们不算独立图精度、完整闭环成功率或实机性能。旧48场景24到达/12误差界停止/12规划拒绝不变。
- N6：按计划条件判定不启动训练/量化；未建立策略训练失败、独立新图或Pi性能瓶颈。
- N7：unified-candidate-v10-r2.zip，SHA256 2d111d52fcc69f1346b2f0e3f4250a793ac6a6074d140e31ebabd18bfda25e52，108声明文件。实际新打包器生成基础包后附加开发输入和分层证据；原v9/预览/r1均保留。独立解包重新核对所有ZIP条目、新源码与工作树、原模型和未改组件字节一致。
- 最终新鲜回归regression-unified-release.log：699 passed、10subtests、exit0。final-v10-r2-acceptance.json：20项实际步骤退出码均符合预期；包含14故障。v10-r2-independent-extra-proof.json另4项：原演示、统一审计、草稿拒绝、包内实际ONNX/AStar短基准；短基准6个50步超时仅证明工具可运行，不是新增导航通过数。
- final-v10-r2-http-proof.json：120/120同帧配对，本机p95=23.73ms；过期清空、错误旋转清空、占用端口拒绝、正常关闭自有服务。Windows干净Python311实际运行；Linux/ARM64/Pi未验。

本阶段N0—N5、N7适用无硬件交付完成，N6条件判定完成；独立新图与实机资格仍待外部条件。最终报告docs/offline-next-stage-final-20261016.md，包内REPRODUCE.md给出命令和现场顺序。路由累计Luna9/Sol2，input3865865/output50910/cached3436288；运行时smoke另Luna1，46719/100/cached34304；审查usage unknown，未估算节省。逐任务router-usage-release.json。无Pi/硬件运动/GPU训练/合并/推送/上传/kill；旧c26自动化仍暂停。
