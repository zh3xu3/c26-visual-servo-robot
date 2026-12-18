# C26 十小时离线优化：阶段进度

授权窗口：2026-10-15北京时间00:21—10:21。工作在隔离worktree；自动化c26每10分钟接续，截止暂停。当前是持续任务的阶段交付，不是全部优化或实机验收完成。

## 可用交付

- 导航JSON入口：`navigation_optimization/controller.py`。真实Worker ONNX运行；要求map坐标、有效定位/规划/校准、完整雷达及当前有界子目标。全局到达与局部目标分开；过期、逆时钟、近障、倾角、缺输入或策略失败停止。`candidate_twist`仅预览，`actuator_twist`永远为零。
- 视觉HTTP：`visual_alignment/observation_service.py`，仅127.0.0.1；一份/latest返回同帧JPEG及框，过期或失败清空可用结果。6旧记录图真实ONNX POST/GET和坏帧400通过；这不是新独立准确率或Pi采集证据。
- 模拟任务流程：`deployment/mission_simulator.py`，启动、导航到达、连续停稳、参考有效的对准、人工抓取确认、保持确认、返回和放置。丢失/断联/停机/超时/倒退时间退出，不自动闭爪。
- CPU虚拟闭环：`deployment/kinematic_demo.py`。真实ONNX在合成无障碍运动学中197步到达1m目标的0.25m范围；反馈实际虚拟速度。没有接触物理或硬件动作，不能据此宣称真实闭环通过。
- 联合CPU候选包：`D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/combined-candidate-v3.zip`。独立解压21文件验哈希、两个CLI和真实ONNX虚拟导航通过。包不会联网安装、连接ROS/串口或启动Isaac。其用途是可携带的只观察/回放/流程验证，不是能够直接上车的整车发布。

最新回归：480 passed，24.26s，exit0。命令：

```powershell
python -B -m pytest -q navigation_optimization/tests visual_alignment/tests deployment/test_doctor.py deployment/test_mission_simulator.py deployment/test_offline_bundle.py deployment/test_kinematic_demo.py stm32_flash/test_firmware_safety.py stm32_flash/test_motor_watchdog.py
```

原主项目四源码、两ONNX和PT七项SHA已重新验证未变；无Pi部署、硬件运动、合并或推送。单测不替代以下原生仿真验收。

## 未结束的优化

T2：49°失败已独立复现。只保留自然竖直速度，在原场景降到8.6°并到达，但新seed20261024测试124/128到达、3姿态失败、1无路，不满足既定姿态门槛，拒绝作为默认升级。进一步单独恢复自然俯仰/横滚角速度（不写姿态）在四个复现场景均到达，最大倾角不到0.05°；新seed20261026的128回合完成125到达、2姿态失败、1无路，仍未达到姿态门槛，拒绝作为默认。第三项假设检验100Hz物理/20Hz控制分步，四个开发场景均到达、最终子步倾角不足0.006°；当前新seed20261027的32回合开发测试运行中。当前记录不包含全部中间倾角峰值，不能作为验收；后续生产适配必须先写失败测试并记录所有子步最大倾角，再做独立验收。两项物理选项仍默认关闭，禁止用四个开发场景宣布稳定。

T3：工具sensor_stress.py已实现，并完成32近障开发回合。条件：雷达标准差0.03m、位置偏差[0.03,-0.03]m、yaw偏差0.03rad、指令最大延迟4步。结果28到达、1姿态失败、3超时（87.5%），未通过可靠性目标。扰动仅作用于规划起点和Worker输入，终止判定及已知地图守卫仍用真实位置；不能称完整定位不确定性、多地图或实机验证。下一步单因素分离、超时轨迹分析、不同布局及新种子检验，不重复调参集当测试。

完整原始产物目录：`D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/`。含失败复现逐物理帧、两种动力学消融、拒绝的128回合结果、32噪声压力结果、HTTP/CLI证据、ZIP与独立解包结果。失败均保留。

## 接续时必须检查

- 当前GPU作业：development-substeps.py，输出substeps-development-full.json/log（检查进程，不能重启重复作业），检查文件及对应Python进程后再启动任何GPU；不能凭Isaac进程exit0认定成功。
- 独立xreview审查已找出3个中等问题（非对象输入、过期tick时钟水位、超大整数溢出），10失败用例复现并修复，另补4个非法时钟测试。round2返回APPROVED但明细仍open，已请求澄清；round3返回一致的APPROVED、fixed3/open0，三问题已闭合。证据xreview-status-clarification.txt；旧npm CLI因不支持gpt-6.1-sol失败。新CLI通过preflight，显式进程环境绑定重试，不改全局配置。
- PID39860是本任务编码错误遗留的HTTP测试进程；按AGENTS已向用户请求结束许可，未获允许不得kill。不是用户其他进程。
- 路由已用artifact/router-runtime.json显式指向当前桌面CLI 0.162.0-alpha.17.2；doctor、实际Luna子任务及验证exit0。独立task c26-kinematic-demo-20261015-0046：Luna1/Sol0，持久化input357064/output3802/cached-input310016。主会话另补速度反馈失败测试并修正；不得只采信子任务声称完成，不估算节省。独立xreview用量尚未知，不能混入路由计量。
- 保留原候选、禁用运动；实际ROS/雷达驱动/里程计、底盘尺寸与低速急停、独立视觉数据及实车抓取仍待硬件。

09:51后不新增GPU试验，10:21截止整理最终完成/未完成清单并暂停自动化。


## 2026-10-15 02:10 接续更新（本节优先）

T2已完成关键根因验证，但新版本仍需近障验收：默认20Hz物理改为100Hz物理/20Hz控制的显式候选，所有子步倾角均采样并参与失败门槛。多余空PhysicsScene会重复发送回调，使SDK累计时钟翻倍；确认无引用/无子对象后，仅在USD会话层停用，完整子对象与关系检查包含停用prim。原生10控制周期=0.49999999s、50次0.01s回调，根层隔离前后未变，编辑目标恢复；证据substep-timing-session.json。此前未初始化审计读到暂停时钟0，是审计脚本错误，不能作为配置失效证据；完整初始化后确认重复回调，并保留全部失败审计日志。

计时未规范的substeps-qualified-full.json（127/128）保留为诊断。规范后独立single-scene-qualified-full.json seed20261029：128/128到达、0姿态失败/近障终止/超时，无效姿态0；所有子步最大倾角0.0202663°，物理/控制周期和原阈值未放宽，冻结源码哈希在运行结束时一致。随后只修正会话层和完整性检查（实际场景处理对象不变），原生会话/计时另验通过。新代码近障64回合seed20261030正在串行运行，输出single-scene-qualified-near.json，exec47716；未结束前不能宣称整体门槛通过。

T3已定位短路点和偏差的相对比例问题，增加可选“最长可见安全路径前缀”，连续圆形障碍膨胀检查+栅格采样，最长0.5m；默认仍关闭，不能切穿障碍。CPU7项helper和2项集成RED/GREEN通过。待近障基础候选完成后，先做同一开发布局的噪声测试，基准关闭前视，再开前视；单独报告每个分子/分母，噪声RNG共享流不构成配对噪声轨迹，不能声称因果改善或独立实机成绩。

独立审查新增3项均已复现/修复并闭合：无效末子步姿态的日志异常（fixed1/open0）、会话层写入和隐藏子对象遍历（fixed2/open0）；此前3输入边界问题亦闭合。全部最新回归480 passed/24.26s/exit0，无新增硬件动作。原源码/模型7SHA再次未变，USD修改仅匿名/会话内，未保存资产文件。

路由累计Luna4/Sol0：input981714/output9728/cached-input820736；明细router-usage-heartbeat1.json。独立审查usage未知。当前审查已无待解决项，近障GPU运行中，勿重复启动或与其它GPU作业并行。PID39860仍等待用户结束许可，不重复询问或kill。

后续：读近障JSON并验结束/门槛；接噪声基准和前视开发测试；若候选通过才另写新的显式仿真profile，保留原默认与原权重，不擅自开启硬件或改ROS。09:51之后停止新增GPU，10:21总结并暂停自动化。

## 2026-10-15 02:18 接续更新（本节优先）

近障GPU exec47716已正常结束，seed20261030的64/64到达，0姿态失败/近障终止/超时/无路，最大全部子步倾角0.0057136°、无效姿态0。与full128/128按既定资格函数计算qualification-v4.json：simulation_candidate_accepted=true、hardware_motion_allowed=false。新显式profile为navigation_optimization/profiles/c26-v4-substeps-offline.json；它仅记录已验证CLI参数，不是自动加载器或ROS部署配置。报告docs/navigation-substeps-candidate-20261015.md明确full/near源码版本差异、原生时钟证据与未完成压力验证。

检查旧GPU进程已退出后，新物理/正常动力学/单场景且可见前视关闭的32回合开发噪声基准已启动：exec50596、Python PID17500、seed20261025、suite near-path、episodes8，输出stress-single-scene-baseline.json/log/trace.jsonl。源码冻结stress-single-scene-baseline-freeze.json。仅用于开发，不将共享噪声流称配对轨迹；后续若此基准已无失败，不为了启用新选项而追加前视调参，直接做独立种子的full与near压力验证。

原主项目源码和模型7项SHA再次逐项通过，profile模型SHA、周期和既有三个门槛核对通过，CLI --help确认参数真实存在；本轮无生产代码变更，480测试为上一轮对应代码回归，未重复测试充当新增证据。计划状态已同步，旧日志/包/模型保留，当前CPU包仍v3。路由无新增调用，累计Luna4/Sol0/input981714/output9728/cached820736，独立审查usage unknown。

### 02:20 当前GPU与后续顺序

exec50596已exit0，32/32开发回合到达、0姿态失败/超时，所有子步最大倾角0.0386692°。冻结源码逐项SHA仍相同。没有启用可见前视；新的独立seed20261031、full128回合压力验证已串行启动，exec24899、Python PID21376，输出stress-qualified-full.json/log/trace.jsonl，冻结stress-qualified-full-freeze.json。启动前确认旧Python GPU进程已结束，不重复启动。

下轮先检查此作业结束及JSON，不凭exit0认定通过。完成后验证源码冻结、完整128计数、无效姿态、全部峰值和stress元数据，再启动seed20261032、near-path64回合（episodes16）的同参数独立压力验证。两套结果都完成后才计算压力门槛并更新统一包；若失败先挖掘轨迹，不改变门槛或换掉原模型。根因优化与32开发集成功不替代这192独立压力回合。

## 2026-10-15 02:28 接续更新（本节优先）

T6的交接缺口是CPU包不包含仿真候选源码、配置和证据。先写4项失败用例（RED：4failed/4passed），路由Luna完成最小扩展deployment/offline_bundle.py，新增可选--simulation-evidence：在创建输出前验证7份JSON、两份资格必须accepted=true且hardware=false；将导航源码/profile隔离放在simulation/source，历史证据放在simulation/evidence，全部纳入原manifest。默认CPU入口不变，不自动加载仿真附件，不包含Isaac原生依赖/资产。

对应8测试新鲜exit0，独立xreview xr-20261015-5d6977 round1 APPROVED/open0，未发现问题；最新完整代码回归484 passed/22.97s/exit0，regression-heartbeat2.log。修改后的默认包真实构建combined-cpu-compatibility-v4.zip并独立解压，21文件校验、导航/任务CLI、真实ONNX虚拟导航均通过，bundle-cpu-compatibility-v4.json；它只是默认兼容性验证，尚不是带压力资格的最终统一包。

压力GPU仍为exec24899/PID21376，未结束；不启动第二GPU。待full128完成，按上一节核对后接seed20261032/near64。最终带仿真附件的包需两套独立压力结果和stress-qualification-v4.json齐全之后再构建/独立解包，不能拿打包fixture或CPU虚拟动作冒充原生仿真。

新增task c26-bundle-sim-evidence-20261015-0224：Luna1/Sol0，input191298/output2651/cached175616；累计Luna5/Sol0，input1173012/output12379/cached996352，持久化router-usage-heartbeat2.json。独立审查usage unknown。无Pi/硬件运动/合并/推送/删除/kill，PID39860仍待原用户许可。

## 2026-10-15 05:27 接续更新（本节优先）

原生full压力作业02:30、near作业02:38已结束，exec24899/27048均exit0，当前无本任务GPU进程。本轮从已结束产物继续核对：full127/128到达、1planner_blocked，near64/64到达；0姿态失败/近障终止/超时/无效姿态，子步峰值分别0.0742904°/0.0536851°。实际2/3/4步延迟分布full42/48/38、near20/18/26，两个布局族、完整case唯一计数、源码冻结及元数据全部核对。按原门槛计算stress-qualification-v4.json acceptedtrue/hardwarefalse；不伪造02:38—本轮之间的新工作或新增模型调用。

新失败20261031:2:11已CPU用原实际AStarPlanner复现，有/无位置偏差均“no nearby free grid cell”，0动作步退出。目标中心距障碍0.45063m小于既有膨胀半径0.64314m，最近自由格距目标0.20615m大于现行0.1m吸附；目标采样仅避开障碍中心0.4m。记录stress-full-blocked-root-cause.json并保留失败分母；没有减少膨胀、替换模型或把它改记成功。未证明整个0.25m到达区域不可达，下一实验只针对区域目标与点目标规划一致性。

六项基础离线交付已具备对应证据。最终统一combined-candidate-v4.zip、独立combined-candidate-extracted-v4，53文件完整性、两个真实CLI/真实ONNX虚拟导航通过，bundle-demo-v4.json。附带simulation/历史证据与源码/profile，不自动加载，不包含Isaac原资产/原生依赖；真实ROS/Pi/运动/轮电机与抓取验收仍未完成。SHA87c77f3a13cfc5802c418a995cea6c5966d95c3502394d9b969bcf1f405bc1ce。

独立解包中的视觉HTTP真实ONNX6旧JPEG（原数据集ID3/14/40/79/86/91，原SHA核对）同帧图像/框、过期stale清空、坏帧400清空均通过并正常finally关闭线程/服务器；package-http-v4-fixed.json/log。首次驱动误读旧摘要缺省image_base64字段而KeyError，finally已关闭服务，失败脚本/log保留；修正输入映射后新鲜通过，不当模型问题或新数据准确率。原7SHA再次逐项未变。

交接docs/offline-candidate-handover-20261015.md，profile增加有界压力证据；生产代码无新增修改，484回归仍是对应最新代码的上一轮验证，本轮不重复无意义测试。路由新增0，累计Luna5/Sol0/input1173012/output12379/cached996352，reviewusage unknown。后续只有新拒绝案例/覆盖缺口，原v4交付保留不覆盖；09:51不新增GPU，10:21汇总并暂停自动化，PID39860不kill/不重复询问。

## 2026-10-15 05:47 接续更新（本节优先）

仅针对新拒绝案例的目标区域实验：原实际AStarPlanner已证明既有0.25m到达区域内有5个自由格，存在保持0.45105m车体膨胀及sqrt2物块半径的连续安全路径，最近目标端点距原目标0.20615m（goal-region-existence-proof.json）。先16RED用例，Luna实现显式可选--goal-region-radius，默认0；初次32目标测试通过但真实规划器集成暴露坐标契约错误，不能据此宣布功能完成。

随后4项RED复现：索引被当世界坐标/返回路径再转换、末点未保证位于目标区域、裁剪地图坐标接受界外目标、默认最后delta改为离散路径末点。第二Luna作最小修正，36目标测试通过，真实世界坐标规划器CPU复现通过。独立xreview xr-20261015-6475ba另确认F-003：点目标plan返回None时未进入区域回退；主会话1项新增RED并最小一行修正（参数为0仍拒绝），37目标测试通过。复审round2 APPROVED/fixed3/open0。原生4个开发场景全到达、最大子步倾角0.0007333°、原失败几何SHA完全匹配；该运行在追加None-path守卫之前，守卫未改变其occupied-goal路径，不能当新独立验收。原生开发报告goal-region-development.json；首次脚本路径启动缺worktree导入而失败，失败日志保留，改用已验证cwd中的runpy实际启动，未伪装成原生算法失败。

当前新代码完整回归505 passed/20.87s/exit0，regression-goal-region-fixed.log；各RED/实际CPU失败与修正证据完整保留。四源码接口仅新增默认off选项，原0.25m到达/0.08m射线终止/20°倾角及车体膨胀不变，原7SHA与已交付v4 ZIP SHA仍一致，没有重训或覆盖原模型/原包。

独立新seed20261033 full128原生仿真已串行启动exec82559、Python PID31796，输出goal-region-qualified-full.json/log/trace，冻结goal-region-qualified-full-freeze.json（全部修正之后源码）；需要按冻结和完整JSON验收。后续完成此作业后，先seed20261034 near64同参数基础验证，再seed20261035 full128与20261036 near64有界噪声压力；仅完整独立门槛通过才写新显式profile/候选材料。不要把4开发场景或37CPU测试升级成独立可靠性证据；当前区域选项仍默认off，可见前视仍off，已交付v4保持保留。

新增两个路由任务c26-goal-region-20261015-0535、c26-goal-region-contract-20261015-0540，均Luna1/Sol0：分别input288967/output4197/cached238848、input327129/output2194/cached286208。本轮新增Luna2，累计Luna7/Sol0/input1789108/output18770/cached1521408，router-usage-goal-region.json，独立审查usage unknown。不连接Pi/运动/合并/推送/上传/删除/kill；PID39860仍不重复询问。09:51停新增GPU，10:21汇总并暂停自动化。

### 2026-10-15 05:52 物理终点契约核对

从4开发案例的done trace读取实际机器人世界坐标（不是扰动后的Worker输入），与该case原目标计算距离：0.244351、0.241065、0.248404、0.239444m，均严格小于原0.25m到达阈值。goal-region-development-terminal-audit.json保留坐标与来源；这只是同4开发案例的契约核查，不新增独立样本，不作实机证据。确认区域目标成功并非靠扩大到达范围。

独立full128 exec82559/PID31796仍运行，JSON未结束，不重启或并行。当前源码/选项不改，后续顺序仍为seed34 near64、seed35/36压力full128/near64；本轮无新代码/模型调用、不重复505回归。只有完整独立报告及冻结核对后才能新增profile资格，v4已交付包保持不变。截止/硬件/kill限制及计量沿用上节。

## 2026-10-15 06:00 接续更新（本节优先）

exec82559已exit0且旧GPU进程结束，独立seed20261033/full128全部到达，0姿态失败/近障终止/超时/拒绝，所有子步最大倾角0.00910416°、无效姿态0，128唯一case与最新源码冻结完全匹配。逐case读取done trace的实际物理世界坐标并核对原目标，128距离均严格小于原0.25m，最大0.249991817m；goal-region-full-terminal-audit.json。此核查与原128样本相同，不追加样本数、不使用噪声输入替代物理坐标。

确认进程和GPU无旧Python/Kit作业后，独立seed20261034/near64已串行启动exec54232、Python PID46600，输出goal-region-qualified-near.json/log/trace，同名-freeze.json参数及最新源码哈希已记录。该报告结束前不计算整体区域候选门槛；完成后核对再接seed35 stressfull128、seed36 stressnear64（同样显式--goal-region-radius .25、100Hz物理/20Hz控制、自然动力学与单场景、前视off）。本轮无生产改动/模型调用，区域选项仍默认0，原v4 ZIP保留；截止、硬件限制与Luna7累计计量沿用前节。

## 2026-10-15 06:13 接续更新（本节优先）

近障exec54232已exit0且旧GPU进程结束，独立seed20261034的64/64到达，0姿态失败/近障终止/超时/拒绝、无效姿态0，最大子步倾角0.01125156°，源码冻结一致。64实际物理done终点均严格<原0.25m，最大0.249909633m，goal-region-near-terminal-audit.json；同64样本，不追加计数。与seed33 full128一起按原资格函数计算goal-region-qualification.json：基础仿真acceptedtrue/hardwarefalse，范围明确独立噪声压力尚待完成。没有修改成功阈值或把规划点当实际终点。

核对进程和GPU后，新seed20261035有界压力full128已串行启动exec26573、Python PID6608，输出goal-region-stress-full.json/log/trace、冻结goal-region-stress-full-freeze.json。参数与之前有界压力一致：雷达0.03m标准差、位置[0.03,-0.03]m、yaw0.03rad、最大4步延迟；唯一新增显式区域半径0.25m。不要将共享噪声流称配对轨迹，终止和地图守卫仍用真实位置。该报告完成后核对全部case/峰值/源码冻结/物理终点，再接seed20261036 near64有界压力。两套压力门槛未完成前，不新增采纳profile或覆盖v4包；区域选项仍默认0、前视off。

本轮无新生产代码/模型调用、不重复505回归，原模型/v4交付保持；累计Luna7/Sol0/input1789108/output18770/cached1521408，审查usage unknown。09:51停止新增GPU、10:21汇总暂停自动化，硬件/Pi/上传/合并/删除/kill限制及PID39860许可状态不变。

## 2026-10-15 06:30 接续更新（本节优先）

seed20261035压力full128已exit0，源码冻结一致，127到达/1超时，0姿态失败/近障终止/无效姿态，最大全部子步0.07989260°。1失败20261035:2:2始终保留；127到达case的实际done物理坐标均严格<原0.25m（goal-region-stress-full-terminal-audit.json），不把超时改记到达或缩小失败分母。

超时根因已用实际原规划器和真实物理轨迹核对：区域端点距目标0.233434m，planner-start偏差进入相对delta后由层级框架锚到无偏差位置，再减一次Worker目标偏差；每环节XY[0.03,-0.03]m在反馈终点叠加为[-0.06,+0.06]m。预测平衡点距目标0.317962m，最后50物理采样均值与预测差0.000459m，实际最低目标距离0.302554m、末段最短ray约0.55m，不是姿态/近障失败。goal-region-stress-timeout-root-cause.json。原压力条件不改；该工具是两个输入环节的扰动，不能解读为统一3cm定位模型或实机定位精度。

额外同case几何误差预算分析：现有格点端点仅剩0.016566m的最坏情况到达余量，连续安全膨胀几何的必要位置误差上限0.032773m，小于单环节偏差向量范数0.042426m，更小于叠加范数0.084853m。goal-region-position-error-budget.json仅是既有地图/原0.25m规则的必要界，不是可达性/实机证书，不放宽目标或膨胀。新增覆盖缺口是到达确认应考虑显式声明的位置误差界，未知界不能伪造；待当前原生压力结束并冻结后，若实现只观察入口可选确认守卫，需先RED、保持默认兼容与actuator零、单独CPU/真实CLI验证，不替代这组原生资格或改写失败。

核对旧GPU退出后，seed20261036 near64原压力条件已串行运行exec98032/PID24244，goal-region-stress-near.json/log/trace及同名-freeze.json；结束前不改导航源码、不启动第二GPU，不创建最终压力资格/profile。已保存goal-region-frozen-source/中22份Python精确字节及source-manifest.json，全部与现有原生freeze一致，用于后续独立CPU入口变化时保留原生可复现源码，不混用不同版本。

本轮无新代码/模型调用，计量仍Luna7/Sol0/input1789108/output18770/cached1521408，reviewusage unknown。v4原包/模型保留，区域及前视仍默认off，截止/硬件/kill边界不变。

## 2026-10-15 06:43 接续更新（本节优先）

seed20261036 near压力64已exit0，64/64到达，0姿态/近障/超时/无效pose，全部子步最大0.01342500°；延迟2/3/4分布21/21/22。唯一case、报告参数、全部22源freeze及精确快照核对，通过64实际物理终点严格<原.25m（goal-region-stress-near-terminal-audit.json）。四组新种子基础192/192、压力191/192按原门槛通过goal-region-candidate-qualification.json，hardwarefalse。超时20261035:2:2、原条件/分母保留。明确两处输入偏差叠加、真实位置终止/地图守卫，非统一3cm定位模型；无新GPU，目前原生作业已全部结束。

新增覆盖缺口T1只观察到达确认：根因是float32名义距离直接作为到达证据，忽略已声明绝对XY误差界。.24m+.04m旧入口仍arrived。先16RED/4原行为通过（arrival-error-bound-red.log），Luna单次最小controller修改，54针对性GREEN。sample.position_error_bound_m必须有限非负实数，排除bool/字符串/容器及溢出；声明后float64全局距离+界严格<.25才arrived，名义已入范围而误差跨界则stopped/uncertain、策略不调用，candidate/actuator均零。缺失字段保持原名义判定，不伪造定位精度。真实ONNX CLI12合成包状态及actuatorzero均通过，arrival-error-bound-cli-proof.json。两组不重叠回归487与38全部exit0，共525项（regression-arrival-bound.log、regression-arrival-bound-deployment.log），不将较窄487项冒称505套件相同。新守卫独立xreview运行exec48028，结束后按实际结果继续；未声称审查通过。

22份精确原生source已保留，唯一后续差异是包根CPU controller；source-versions明确新守卫未被384原生回合验证，不能混版本资格。显式v5profile仅记录已验证CLI，半径.25、代码默认0、前视off。一次profile驱动误读sensor_stress而KeyError，记录goal-region-profile-driver-first-error.json，按实际stress字段修正，原生报告未改。

新增combined-candidate-v5.zip、独立combined-candidate-extracted-v5/，71完整声明文件、两个CLI/真实ONNX虚拟导航、12误差界输入及6旧JPEG HTTP同帧/过期/坏帧清空与线程正常关闭均通过（bundle-demo-v5.json、package-http-v5.json/log）。ZIP SHA4d02f5c3b0bf034210502ef9c10c9620e70ab4e18981fca6cb7367179533c98e。包根是新CPU guard，simulation/source是原生精确冻结源码；不含Isaac原资产/SDK依赖、逐帧trace及实机资格。原7SHA、旧v4ZIP SHA均再次一致，不覆盖原模型/交付。交接docs/navigation-goalregion-candidate-20261015.md。

新路由task c26-arrival-bound-20261015-0637 Luna1/Sol0，doctor真实CLI0.162.0-alpha.17.2 exit0，真实任务/validation exit0。此次input103832/output1141/cached75008；累计Luna8/Sol0 input1892940/output19911/cached1596416，持久化router-usage-arrival-bound.json，审查usage unknown。无Pi/运动/上传/合并/推送/删除/kill，PID39860仍不重复问。09:51停新增GPU、10:21汇总暂停c26；只继续独立审查新发现或实际覆盖缺口，不重复成功试验。

### 2026-10-15 06:46 独立审查收口
新CPU到达误差界守卫xreview xr-20261015-7bca5c round1 APPROVED，总0/open0，exec48028实际exit0，未产生新代码修改。此前525项两组回归、12真实CPU ONNX CLI、v5独立71文件包CLI/HTTP证据对应同一controller字节，审查usage unknown；不删除审查会话。默认名义判断与原生冻结源码的边界保持，1超时未改。无GPU新增，后续只新失败/实际覆盖缺口；截至10:21，09:51停新增GPU。

## 2026-10-15 06:55 接续更新（本节优先）

T5新增已验证覆盖缺口：真实API start10/arrival10.1/rest10.2/rest20.2旧实现返回aligning，10秒采样未知空档被误作连续停稳。根因仅记首帧settled_since，按首末经过≥.5s推进，tick没有上次停稳帧新鲜度。先新增7RED/2原行为通过，Luna最小修改mission_simulator.py显式last_rest_stamp：tick或采样间隔>.5清空窗口，新鲜低速帧重启，无关事件不刷新；恰好.5有效。原最少停稳.5、速度.02、角速度.03、阶段超时、人工确认/motionfalse不变。原demo/完整流程测试增加10.5中间帧，仍10.2—10.8总.6s，不弱化历史len8断言。这是采样连续性守卫，不能证明物理连续静止。

实际validation数组为Python311 -B -m pytest -q deployment/test_settling_continuity.py deployment/test_mission_simulator.py deployment/test_offline_bundle.py deployment/test_kinematic_demo.py，47pass/exit0；新完整回归534pass/21.22s/exit0，regression-rest-continuity.log。settling-continuity-cli-proof.json记录9真实CLI进程的合成正常/故障时间线，期望状态和motionfalse均通过。独立xreview xr-20261015-9794e5 round1 APPROVED，总0/open0，exec20166实际exit0，未新增修改，审查会话保留/usage unknown。根因/首次RED见settling-continuity-root-cause.json/red.log。

新combined-candidate-v6.zip/独立combined-candidate-extracted-v6：74声明文件哈希、两个CLI/真实ONNX虚拟导航、9任务故障CLI场景、12导航误差界输入全部通过（bundle-demo-v6.json/log）。真实HTTP6旧JPEG同帧/过期/坏帧清空及线程finally正常关闭通过（package-http-v6.json/log），不是新图准确率或Pi采集。ZIP SHA b22fb2e69d3c24fe1257ecd258256d45020807322cdadca8e4f7acf7b7a9f4d1。包根新增CPU任务/打包器哈希和合成demo；simulation/source22原生字节、两ONNX、原7SHA、v4/v5 ZIP均核对未变；原生192基础/191压力到达及1timeout保持，不补造新CPU守卫的原生或硬件验收。交接docs/mission-rest-continuity-candidate-20261015.md。

新task c26-rest-continuity-20261015-0651，doctor真实CLI0.162.0-alpha.17.2/实际任务/validation均exit0，Luna1/Sol0 input205556/output1716/cached168448；累计Luna9/Sol0 input2098496/output21627/cached1764864（router-usage-rest-continuity.json），reviewusage unknown。无新GPU/Pi/运动/上传/合并/推送/删除/kill，PID39860不重复问。六项基础已交付，后续只新失败/实际覆盖缺口，09:51停新增GPU、10:21汇总暂停c26。

## 2026-10-15 07:07 接续更新（本节优先）

T4新复现覆盖缺口：clock100先成功捕获99.9再捕获99.8，旧帧覆盖最新且fresh；捕获100在clock102 stale后，回拨100.5又fresh并复活框。根因无成功捕获水位/读取时钟水位，年龄按原record与瞬时时钟重算。先9RED/2原行为通过，再Luna最小修改observation_service.py：会话捕获水位保留through invalidate/errors，较旧捕获推理前拒绝，相同时间戳重试兼容；成功推理更新捕获水位，即使完成时已stale。有限单调读取时钟守卫，异常/回拨清空record且latest unavailable/accepted[]，水位不降低；恢复后需新帧。新store才重置。串行loopback HTTPServer、1s新鲜度、格式/旋转/来源、模型/阈值/motionfalse不变。

实际validation数组Python311 -B -m pytest -q visual_alignment/tests/test_observation_ordering.py visual_alignment/tests/test_observation_service.py，19pass/exit0。完整545pass/21.29s/exit0，regression-observation-ordering.log。真实HTTP/CPU ONNX旧JPEG40（原SHA）证明旧帧400/模型调用不增加、stale→注入storeclock回拨unavailable→新帧恢复，同帧JPEG及finally服务关闭；observation-ordering-http-proof.json/fixed.log。不改OS时钟，非新图准确率/Pi验收。独立xreview xr-20261015-c7754a round1 APPROVED，总0/open0，exec8742实际exit0，无再改源码。

两个一次性验证驱动失败如实保留：首个误选旧ID3作为有框前置条件（实际已有记录0框），服务200后断言失败，finally已关闭，保存first-driver.py/log/error.json；改此前1框ID40，模型/阈值与故障断言不变后通过。独立包HTTP启动初次用Windows str(Path)插入Python字面量，被反斜杠转义而runpy失败，服务尚未启动；保存package-http-ordering-v7.log/first-driver-error.json，as_posix修正后仅重跑HTTP，不重复已通过解包/CLI，不当生产/模型算法失败。

新combined-candidate-v7.zip/独立combined-candidate-extracted-v7/77声明文件哈希、两真实CLI/真实ONNX虚拟导航通过（bundle-demo-v7.json/log）；新实际HTTP排序/clock故障和6旧JPEG正常/过期/坏帧清空/服务正常关闭通过，package-http-ordering-v7.json/-fixed.log、package-http-v7.json/log。实际服务导入路径确认在独立解包目录。导航/任务source/models/config/demo与已验v6逐字节相同，9任务故障/12误差界CLI等源继承证据，不伪造本轮新增运行或计数。原7SHA、v4/v5/v6 ZIP、22冻结原生字节均未变，原生基础192/192、压力191/192/1timeout保留，新CPU视觉无原生/硬件资格。ZIP SHA fe097df5d83cb5047b15f39f9b53329ae6f2d77ba8a8b9387df781d119b26fe9；交接docs/observation-ordering-candidate-20261015.md。

新task c26-observation-ordering-20261015-0700，doctor真实CLI/实际任务/validation exit0，Luna1/Sol0 input179565/output1619/cached143104；累计Luna10/Sol0 input2278061/output23246/cached1907968，router-usage-observation-ordering.json，reviewusage unknown。无GPU/Pi/运动/上传/合并/推送/删除/kill，PID39860不重复问。09:51不新增GPU、10:21汇总暂停c26；后续只新失败/实际覆盖缺口。

## 2026-10-15 07:19 接续更新（本节优先）

T3验收计数新缺口已实际复现：同一个full case_id复制128次、另一个near case_id复制64次，旧qualify(...,True)仍acceptedtrue。根因仅len(rows)判断“独立案例”，没有ID条件。先12RED/2原行为通过，Luna最小qualification.py guard：非空字符串case_id、报告内无重复、full/near不重叠；重复即拒绝，不通过去重删行修饰结果。全部rawrows保留统计，原128/64/95%/1%/2%/native标记/hardwarefalse与失败分母不变。原4测试匿名重复引用fixture仅改成不同ID/独立字典，原结果序列/数字门槛/断言不变。唯一ID只是必要计数条件，不证明独立RNG/原生来源/实机资格。

实际validation数组Python311 -B -m pytest -q navigation_optimization/tests/test_qualification_case_identity.py navigation_optimization/tests/test_qualification.py，18pass/exit0；完整559pass/21.12s/exit0，regression-case-identity-gate.log。新检查器对v4/v5基础/压力共8既有报告的CPU事后核查，4组资格与原summaries逐项相同；只在内存注入duplicate拒绝，所有原始报告未改，额外原生样本0/新GPU0（qualification-case-identity-proof.json）。独立xreview xr-20261015-c2f4c2 round1 APPROVED，总0/open0，exec45213实际exit0，未再改源码。

新combined-candidate-v8.zip/独立combined-candidate-extracted-v8/84声明文件哈希及2真实CPU事后审计子进程通过（bundle-audit-v8.json记录argv/exit0）。从audit/source实际导入新qualification、pure stats依赖，核对导入路径/哈希；v5包内基础/压力原报告仍accepted，内存duplicate/missing/overlap均拒绝，分母不变。audit/source是原生运行后新源，simulation/source22冻结原生（含旧资格函数）精确保留，不混源、不声称新审计在原生跑过；不能把True参数当新native合同证明。默认导航/任务/视觉/模型/config/demo及已有CPU/原生证据与已验v7逐字节一致，继承对应CLI/HTTP证据，不重复不变测试或新增样本。原7SHA及v4-v7 ZIP未变。ZIP SHA b3aaa7552a14ae83abf18f55492b6b76cbec7d75232768a94d8527f022b79d6f；交接docs/qualification-case-identity-candidate-20261015.md。原v4 planner_blocked/v5 timeout失败保持。

新task c26-case-identity-gate-20261015-0714，doctor真实CLI/实际任务/validation均exit0，Luna1/Sol0 input259195/output1624/cached238592；累计Luna11/Sol0 input2537256/output24870/cached2146560（router-usage-case-identity-gate.json），reviewusage unknown。无GPU/Pi/运动/上传/合并/推送/删除/kill，PID39860不重复问。六项基础交付/后续已验证缺口现已收口；只继续实际新失败/覆盖缺口，09:51停新增GPU、10:21汇总暂停c26。

## 2026-10-15 10:24 截止收尾（本节优先）
工具确认10:23:35已过10:21授权截止，停止新增实现/测试/模型/GPU，应用工具更新c26为PAUSED并再读automation.toml确认。没有把排队心跳当执行轮次：07:33后至本轮无新增已记录模型/试验，不伪造持续10小时计算。

最后已实现/验证的T1缺口是原360scan未选入60束的0.04m或NaN会preview；先最终14RED/2pass，再Luna最小移动全量程finite/nonnegative检查至降采样之前，controller按原float64 min<.08、优先policy/arrival停止。原60束映射/clip/dtype/阈值/模型和执行零不变；75目标、575完整/24.08s/exit0、12真实ONNX CLI合成扫描、xreview xr-20261015-ce945a APPROVED/open0/实际exit0已于截止前完成。新v9独立88文件/两CLI/真实ONNX虚拟导航/12raw+12bound兼容回放通过，bundle-demo-v9.json，ZIP SHA eae3472570ea2a478b8e44c25f408baa1a4676a9ba34f575088e23b20d801f3a。新两个CPU模块未做原生/实车停车验收，原生/任务/视觉/审计等未变材料继承其原验证范围。

这项v9修复和raw-scan-stop-candidate文档在07:33前后已保存，但Git/中央状态尚未收口；本轮只核对现有源字节与既有proof、ZIP SHA及automation状态，不重跑测试或修改实现。源字节匹配，deadline-finalization-audit.json保存。最终完成/未完成及下一步docs/offline-improvement-20261015-final.md；本地整理提交随后执行，未跟踪缓存/路由状态保留。无Pi/运动/上传/合并/推送/删除/kill，39860不重复问。

最后路由Luna1/Sol0 input182651/output1325/cached145152；累计Luna12/Sol0 input2719907/output26195/cached2291712（router-usage-raw-scan-stop.json），reviewusage unknown；本轮新增模型/GPU0。原生192基础/191压力到达及1timeout、原v4planner_blocked均保留，硬件仍未验收。
