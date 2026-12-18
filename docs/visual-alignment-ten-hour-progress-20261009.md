# 视觉对准十小时执行进度

窗口：2026-10-09T00:44:14Z 至 2026-10-09T10:44:14Z（北京时间 08:44:14 至 18:44:14）。

主计划：`D:/c26_isaac/docs/visual-alignment-ten-hour-plan-20261009.md`。本记录仅记录本轮已实际执行的工作。

## T1：执行前核对

- 用户明确要求开始执行计划，按计划启用本轮限域的软件实现授权；实机动作、串口写入、自动夹爪、烧录、控制服务仍未授权。
- 工作树为 `D:/c26_isaac/.worktrees/codex/feat-visual-recovery-20261008`，分支 `codex/feat-visual-recovery-20261008`，起始 HEAD `ecbfea870bc549f69244888490dbe8efce9ccd56`。起始唯一未跟踪项 `.multi-model-router/` 是旧失败任务证据，保留未动。
- D 盘起始空闲约 55.8 GiB。CIM 未发现命令行属于 `D:/c26_isaac` 的 Python/Isaac 作业；其它项目的服务进程未结束或更改。本项只用 CPU 测试，不占 GPU。
- router `doctor` 现报 `codex CLI: not found`，并报告配置的 `c6fe824d725f02d7/codex.exe` 不存在。旧 `visual-alignment-response-fit-20261009-a01` 状态仍为 `stopped_worker_failures`，没有重试；本轮 router 模型调用 0。

## T2：控制器数值门控与零指令停滞

### 根因及 RED

已有诊断定位到两个连续原因：`_is_full_rank` 使用未缩放消元主元比，矩阵条件性判断随正交基变化；控制输出经阻尼、限幅和整数微秒取整后可能为零，但旧分支仍返回 `settling` 并消耗预算。

先新增 `visual_alignment/tests/test_controller_numerics.py`，使用固定奇异值、正交旋转及超容差的零整数指令夹具运行：

```text
Python311 -B -m pytest -q visual_alignment/tests/test_controller_numerics.py --tb=short
```

修复前 exit 1，3 项按预期失败：同谱旋转分类不一致；旋转病态矩阵绕过矩阵拒绝、只在后续 gateway 检查失败；零整数 PWM 返回 `settling` 而非 fail-closed。

### 最小修复及新鲜验证

- `safety.py` 使用 NumPy SVD 计算固定表示下的 2 范数条件比；预先选定 `σmin/σmax >= 1e-6`（条件数不高于 `1e6`）。误差行采用归一化任务误差，指令列为 PWM 微秒。这个阈值只保护数值求解，不证明任何物理方向可控。
- 当误差超容差而裁剪、取整后没有非零合法整数步时，立即返回 `no_resolvable_motion`、清空预览并停用 gateway，不再推进为 `settling`。
- 修复后 focused suite：6 passed，0.16s，exit 0；全套新鲜验收：

```json
["C:/Users/zzw/AppData/Local/Programs/Python/Python311/python.exe", "-B", "-m", "pytest", "-q", "visual_alignment/tests", "--tb=short"]
```

结果 `114 passed in 0.40s`，exit 0。`git diff --check` exit 0。
- 固定 seed `20261009` 的只读数值复核：原同谱 200 个旋转基加对角基共 201 个条件数约 `1e9` 的矩阵，修复后接受数 `0/201`；条件良好的单位矩阵在整体缩放 `1e-15`、`1`、`1e15` 下均接受。该结果为软件数学夹具，不是实机测量。

## 后续

### T3：离线响应矩阵拟合

- 新增 `visual_alignment/response_fit.py` 与 17 个 `test_response_fit.py` 用例。输入严格绑定相同 session/frame 的有效观测、明确五个运动通道/独立夹爪编号、已知指令历史、稳定标志、固定目标、相机配置、参考、来源 SHA、≤5 µs 的单轴脉冲和调用方冻结的限值/阈值；拟合只接收数据，不包含传输或命令接口。
- 对训练/验证使用完整 session 留出，报告 5×5 矩阵、五维漂移、误差尺度、设计矩阵和响应条件数、训练/留出 RMSE、每轴正反向支持及差异、会话分组、数据分母、provenance 和 canonical input SHA。样本输入 SHA 现在包含动作时长、时间/门控标志及帧绑定的视觉估计；修复前两个回归实际 RED。另发现负采集时间戳曾可通过记录构造，专门 RED 后拒绝。
- 拒收测试覆盖夹爪混入、未知初始指令、估计 session/frame 错配、负时间、超新鲜窗口、超限命令、多关节同时变化、混用相机配置、NaN、缺失方向激励、训练/留出会话泄漏与受污染的整会话留出。
- 固定合成夹具（两训练会话、1个完整留出会话；五轴各正反方向6个训练样本）恢复矩阵：响应条件数 `2.01907`、设计条件数 `2.80495`、拟合 RMSE `3.35e-17`、整会话留出 RMSE `3.23e-17`；SHA `3c5d8d88f0879c4d9a8627a17353c6e02da7527fd59ab859cfed69454b096287`。确定性小噪声版本能输出有限 JSON 并通过冻结容差。以上全是明确标记的合成工程检查，不是实物局部响应矩阵。
- 修复后 focused：17 passed；完整 `visual_alignment/tests` 新鲜验证：131 passed in 0.68s，exit 0。T3 已提交 `d860d88`；此前 T2 已提交 `fbc74bc`。拟合协议已更新为当前实现状态。Stage A/B现场资料与实拍验收仍未通过，未进行任何硬件动作。

下一步按计划执行 T4：构建默认无动作的 `python -B -m visual_alignment` CLI，先为录制清单检查、已记录预测的离线评分、固定模拟控制预览和异常输入写测试。T4 不得接串口或运行真值控制。Stage A 的真实通道、PWM范围、几何间隙、相机安装一致性与五次参考仍缺；Stage B 的真实目标标注集仍缺，正式门槛保持未通过。

### T4：无动作 CLI

- 新增 `visual_alignment/__main__.py` 与 `tests/test_cli.py`，并补交接说明 `docs/visual-alignment-offline-usage-20261008.md`。入口仅含 `audit-recording`、`score-replay`、`preview`；没有串口/运输接口。审计 hash 绑定清单与解码 RGB；评分加载严格 JSONL 预测，绑定帧/会话，计算原有 ReplayEvaluation，并报告注释/预测/合并输入 SHA。
- 先跑 CLI 黑盒测试，10 项因 `visual_alignment.__main__` 缺失而按预期失败。最初接线错误从真实模块定位并修正（`evaluate_replay` 属于 `annotations`）；另发现空录制清单会被上游 loader 当作零帧成功审计，增加 RED 后令 CLI 明确拒绝空集。
- 模拟预览固定使用合成五通道 identity 响应、显式夹爪索引5和显式1500µs测试初值；输出仅 preview payload，不调用设备。unknown、NaN、stale、duplicate、manual-stop fixture 都停止；夹爪写入统计固定0。这些是软件输入/输出测试，不是硬件行为。
- focused `test_cli.py`：11 passed；新鲜整套命令 `Python311 -B -m pytest -q visual_alignment/tests --tb=short`：142 passed in 3.96s，exit0。实际 `Python311 -B -m visual_alignment --help` exit0，列出三个命令。`git diff --check` exit0。T4 已提交 `175b1fc`；本轮模型/路由调用0，无实拍推理或硬件连接。

### T5：RGB 角点网络与有审计的训练入口

- 先新增 `tests/test_keypoints.py`，初次执行 13 项均按预期因 `keypoints`/trainer API 缺失而 RED；补充几何接口后，针对“隐藏角点不得进入 PnP、多解拒收需保留”的用例再次 RED，再实现最小桥接。
- 新增 `CuboidKeypointNet`：仅接受 `float32 B×3×240×320`、有限 `[0,1]` RGB；输出 8 个归一化角点、8 个 visibility logit、1 个存在 logit。解码在置信度低或有效可见点不足 6 个时给 `unknown` 且不暴露任何角坐标；有效结果的隐藏角点为 `None`。`solve_pose` 只向已标定几何求解器传可信可见点，传播其 PnP/歧义拒绝；未增加串口或动作接口。
- 监督由严格 annotation/status 构建：仅“present 且 visible”的角点计算坐标损失；absent/ambiguous 不计算可见性负标签；目标存在分类仍学习拒绝标签。训练入口强制独立 JSON `session_splits`，整会话分别划 train/validation/test，并哈希标注、split 文件和图像源；测试会话不参加优化。保存使用唯一输出目录、safe weights-only 回读和 SHA 校验。
- 合成 CPU 夹具 80 步，10 个 RGB 样本（8 present、1 absent、1 ambiguous）；train loss `1.39648604 → 0.01461433`，梯度有限且非零、权重有限、恢复后输出逐张量完全一致。源 SHA `84d1ea870a37d6f03ed728d72108ec931da2c9632f0e28816232f5381683dc95`，配置 SHA `82b5085c937d068697889c4a4d149381b6478a5b406ccc066127289075e11f77`，初始化 SHA `2ffb540270ad91631105c4013e2b1a163c21adb7c679d28fc30e4159d09aa78d`，checkpoint SHA `cfe4e463d322bfc941ec2019514037aa2a0a1d3eda3b036cbdab0992362f9f55`；文件位于 `D:/c26_isaac/arm_runs/visual_alignment/20261009_t5_synthetic_engineering_0110z/`。报告 JSON 非空且 checkpoint 文件哈希复核匹配，合成真实采集计数为 0。
- focused `test_keypoints.py`：18 passed；整套新鲜验证 argv `C:/Users/zzw/AppData/Local/Programs/Python/Python311/python.exe -B -m pytest -q visual_alignment/tests --tb=short`：160 passed in 9.65s，exit 0；`python -B -m visual_alignment.train_keypoints --help` exit 0；`git diff --check` exit 0。T5 只通过工程路径检查，不是实拍学习、目标尺寸/角点约定、PnP 实物精度或 Stage A/B。

下一步执行 T6：盘点真实硬件档案/实拍标注。如缺失，则只做明确标记的合成清单/模型—几何—回放连通与采集说明；不得伪造目标训练集或将合成性能报告为实拍精度。真实阶段 A/B 验收保持未通过。

### T6：真实资料条件检查与离线数据链路

- Stage A 审计未找到现场确认的五路通道/方向/PWM 安全限值、目标长宽高/纹理档案/夹爪间隙、相机安装一致性或五次独立示教；Stage B 无目标专属实拍标注。正式真实采集数仍为 0，不因既有标定板数据、旧抓取数据或合成图像而填补。
- 根因修正：旧训练入口会把所有经标注/划分的数据统一写成 `audited_real_recording`，可能令合成或来源不明图像被误报为真实。训练现在要求独立 provenance JSON，校验其会话/记录数，并把来源 SHA 纳入 source SHA；合成来源必须报告 `real_capture_count=0`。真实来源报告明确为操作者声明、未独立核实，不能单靠该 sidecar 取得真实数据验收。
- 新增只供管线测试的二维彩色角点 marker 夹具：三个 disjoint sessions，12 帧（train/validation/test=5/3/4；present/absent/ambiguous=10/1/1），显式 `hardware_io=false`、`real_capture_count=0`。产物 `D:/c26_isaac/arm_runs/visual_alignment/20261009_t6_synthetic_pipeline_0118z/`；annotation SHA `ea3b6c5283dfdcc7cdb3e4f8c34f7519ae5754945b335fa0836974273a10157d`，recording SHA `2f3b5586d5cd95f7d9d4a4aef00663e92966039411bca5e31c7754ab67187e6486`，provenance SHA `02264809e5e12a76630b66ab0aef6fad426799b651fc155ba2c32f22eefcff43`，source SHA `c49411706f999ebc1edc9af435ec80d05868e7346af67755bb6ab10338205446`。
- 新增 RGB→关键点预测桥接→只用可见角点的几何求解→replay scorer 接口测试；预测器是显式 oracle stub，仅检查身份、单位、未知拒识与接口连接，不代表训练模型精度。实际 `audit-recording` 报告为 12 帧、3 sessions、`hardware_io=false`。
- 新增 `docs/visual-alignment-data-collection.md`：硬件档案表、独立会话划分、角点及遮挡标注、provenance、冻结评估和停止条件；明确手动夹爪/无动作，不以合成代替实拍。
- 新鲜完整验收命令 `C:/Users/zzw/AppData/Local/Programs/Python/Python311/python.exe -B -m pytest -q visual_alignment/tests --tb=short`：`163 passed in 9.73s`，exit 0。`python -B -m visual_alignment.train_keypoints --help` exit 0，显示 provenance 为必填；`git diff --check` exit 0。
- 结论：T6 的“缺少真实资料时”软件交付完成；真实 Stage A/B、实拍精度、毫米级误差、实物相机/物品可观测性仍 blocked，不训练真实模型、不接运动控制。

### T7：100 例纯软件故障注入

- 先新增验收测试，因 `visual_alignment.fault_injection` 不存在而 RED；实现模拟器后，首次 GREEN 前发现预算用例在连续 `0.2 s` 浮点边界偶发 `action_in_flight`，不是预算门控缺陷。将固定模拟帧间隔设为 `0.201 s`（仍低于 5 Hz 上限）后按预期触发 `budget`，focused 测试通过。CLI报告输出/禁止覆盖另经 RED（未识别命令/选项）→GREEN。
- 新增默认无设备依赖的 `fault-injection` 命令及独占新文件 `--output`。用例冻结 SHA，绑定 harness/controller 源码 SHA。15 个正常数学用例（10 nominal+5 两批次死区代理）15/15 到达模拟终态；85 个异常/故障用例 85/85 得到预期 fail-closed 状态，false aligned `0`，gripper writes `0`，physical sends `0`，超 PWM 限值预览 `0`。
- 100 例场景分布：nominal 10，backlash/deadband 代理 5，wrong response direction 10，low confidence 10，target lost 10，stale frame 10，duplicate frame 5，action in flight 5，update rate 5，rank deficient 5，zero quantized step 5，PWM limit 5，manual takeover 5，step budget 5，capture latency 5。故障终态计数：`PWM_limit=5`、`action_in_flight=5`、`budget=5`、`error_increasing=10`、`frame_not_settled=5`、`invalid_observation_time=15`、`manual_takeover=5`、`no_resolvable_motion=5`、`response_rejected=5`、`unknown_observation=20`、`update_rate=5`。
- 实际运行命令 `python -B -m visual_alignment fault-injection --output D:/c26_isaac/arm_runs/visual_alignment/20261009_t7_fault_injection_0126z/report.json` exit 0，stdout 与持久报告解析一致；report SHA `06939322FF304A06327960BCDB503ECEA0BA9D0A9343054A91BA43805FA8BFA1`；case-plan SHA `88d3d9bd53c638612db1787d31a3c8b6d4587f517e958f8dd89a0fc8643cb901`；harness SHA `37ac3ab2ce0cf08540d6773d86eba0e778afab357a093500da4b39d125933f3e`；controller SHA `837a3fd8573218c48ea83c709968cc3e1f2cd9cf3053631a422f1b53c11937d8`；input SHA `6fe0daee9b58d0792d175c53d3b821423d0d7ba236e2562701cfc81ee12cb325`。
- 新鲜整套验证 `C:/Users/zzw/AppData/Local/Programs/Python/Python311/python.exe -B -m pytest -q visual_alignment/tests --tb=short`：`166 passed in 10.85s`，exit 0；`python -B -m visual_alignment --help` exit 0；`git diff --check` exit 0。CLI新文件输出独占测试确认已存在报告不被覆盖。
- 该套件只模拟误差/命令预览，不渲染 RGB、不运行机械臂动力学、没有碰撞模型；死区场景是数学代理。零碰撞数不适用，不能据此宣称视觉仿真 90/100、实机安全、回差已辨识或对准有效。

### T8：合成检查点 ONNX 导出与一致性审计（2026-10-09T01:35Z）

- 使用 T5 的冻结合成工程检查点，SHA `cfe4e463d322bfc941ec2019514037aa2a0a1d3eda3b036cbdab0992362f9f55`；来源训练报告 `real_capture_count=0`，T6 输入来自 12 张二维 marker 合成图，不含实物/相机数据。
- 首次旧 TorchScript ONNX 导出明确失败：`AdaptiveAvgPool2d(6,8)` 对 15×20 特征图不是整除池化，旧导出器不支持。新版 dynamo 导出直接调用 `model.forward` 又遇到 Python 输入校验将张量归约转为布尔条件，无法导出。没有改生产模型；最终仅用 export-only wrapper 将同一特征/头计算展开到 ONNX，模型外输入校验仍须由调用方执行。
- 最终 ONNX opset 18，文件 `D:/c26_isaac/arm_runs/visual_alignment/20261009_t8_onnx_synthetic_0140z_dynamo/keypoints.onnx`，SHA `89c54da4009998e65ece4fa714bd7b0e887d95507048c68e3b34c164e753c728`；ONNX checker 通过，CPUExecutionProvider 加载成功。100 个从 12 张合成 marker fixture 得到的确定性亮度变换样本上，直接比较 `model.forward` 三个原始输出头，最大绝对误差 `6.103515625e-05 <= 1e-4`，角点坐标头 `3.665685654e-06`；输入流 SHA `b4429d52b278e6ac157acd465a694f8901634b505a6ce05c9dc2328ddae4ff93`。审计 JSON SHA `f6e88aa82c64085dc5d6f0cf3149c305da62f52c62848251db352247bd547231`。独立复核了 checkpoint、ONNX、T6 recording manifest 三个 SHA 与报告/state 一致。
- 同一复核发现 state.json 里历史 T6 recording-manifest SHA 字段多出两个十六进制字符（66 位），但 T6 产物 `report.json` 的记录清单哈希与按完整 trainer source digest 复算均一致；仅纠正了 state 中的转录错误和本次 T8 报告字段，没有改动清单、图像或 T6 源数据。
- 额外的 100 个数值合法但无结构 random-noise 张量探针未达相同绝对容差：raw max error `7.32421875e-04`，最大 logit 绝对值约 `4006.51`。不放宽门槛；这提示该小样本合成过拟合检查点在强 OOD 输入上 logits 饱和，且绝对误差测试不稳。只算 exploratory failure，不算有效图像域验收通过。
- 本项是有限范围 ONNX 图和 ORT CPU 数值检查；100 项不是独立场景、真实 RGB 或目标专属数据，也未包含输入校验、置信解码、PnP、控制器、安全网关。树莓派未连接/未测，ONNX 不是部署候选，Stage A/B 与实机调试资格仍未通过。本窗口路由调用仍为 0。

### T9：统一可导出张量图入口并复核数值差异（2026-10-09T02:27Z）

- 根因：T8 导出器需要绕过 `forward` 内的 Python 张量归约输入校验；临时导出包装器复制了特征/输出头计算，虽数值一致但有长期漂移风险。新增 `CuboidKeypointNet.forward_graph(rgb)` 作为唯一张量计算路径，由已校验的 `forward(rgb)` 调用；导出方仍必须自行执行形状、dtype、有限值与 `[0,1]` 输入检查。
- TDD：新增精确比较测试后先运行，看到预期 `AttributeError: forward_graph`（1 failed）；实现后 focused 测试 `1 passed`，随后全套 `visual_alignment/tests` 为 `167 passed in 10.95s`，exit 0。三个原输入拒绝用例仍在完整回归中。
- 从 `forward_graph` 直接导出 opset18 ONNX（薄包装只整理输出顺序，不复制网络计算），ONNX checker 与 ONNX Runtime CPU 加载成功。12 张二维 marker 合成帧的100个固定光度变体上最大绝对误差 `4.5776367e-5 <= 1e-4`；无真实采集，ONNX SHA `4511f7b4f1f97066603a2129d6747ff647164c8e2b2d3e3e77458d59ef2fec18`，外置权重数据 SHA `96657ecf368ac79479b38234b8ea6160f21d556a890b8099cf152fcbf96f1d72`，审计 JSON SHA `b5ce452cbdb36cd9c11256ba37fef3c3137404f8c2fbbeef115497fd8015a37af`。
- 对 T8 随机噪声现象做独立可重复探针：100 个 `[0,1]` 均匀噪声输入 raw logits 绝对误差仍 `7.3242e-4`，所以预先固定的 `1e-4` 原始值门槛仍判失败，未改阈值；最大 logits 相对误差约 `3.18e-7`（visibility）/`2.31e-7`（presence），经过 sigmoid 的概率差为0，100/100 解码状态/原因相同。另一份仅噪声解码探针 100/100 返回 `low_presence_confidence`，错误接受0；这是随机噪声软件探针，不是冻结实拍无效集或相机域证明。
- 结论仅是把 ONNX 路径绑定到真实模型张量图，并将 raw-logit 绝对误差超差缩小为数值尺度差异的证据；不能撤销原始门槛失败、宣称模型泛化或真实鲁棒性。T5 权重仍只由10个合成样本训练，`real_capture_count=0`；Stage A/B、真实相机准确度、RGB仿真、Pi、实机均未验收。没有启动新训练或硬件作业；本窗口实际router调用0。
