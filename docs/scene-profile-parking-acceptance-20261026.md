# C26 显式停车场景配置：修复与验收

日期：2026-10-26。代码提交：397b46839fa45ce3688d0130ba43a9f82b82b489。工作树：D:/c26_isaac/.worktrees/feat-project-readiness-20261019。

## 结果

原失败轨迹通过公共入口复验；原六开发场景6/6到达、6/6安全、6/6停车通过；冻结的两组独立布局2/2到达、2/2安全、2/2停车通过。全部任务场景障碍物接触峰值0，无到达误报，逐步参考包络余量为正。正对照确认碰撞检测器可检出故意制造的仿真相交，矩阵41×4×3；此正对照不计入任务成功。

停车门槛保持：零目标后0.5—1秒，车体≤0.01m/s、yaw≤0.01rad/s、轮缘≤0.005m/s。窗口包含完整241个物理样本，未增加等待、删掉峰值或改用均值。

|场景|车体峰值m/s|yaw峰值rad/s|轮缘峰值m/s|停车|
|---|---:|---:|---:|---|
|A_base|0.00016037|0.00026054|0.00002801|通过|
|A_noise|0.00038565|0.00041796|0.00005915|通过|
|A_delay_noise|0.00027191|0.00028006|0.00004006|通过|
|B_base|0.00059275|0.00048573|0.00007393|通过|
|B_noise|0.00061402|0.00056350|0.00005678|通过|
|B_delay_noise|0.00037463|0.00061113|0.00004286|通过|
|C_delay_noise|0.00012419|0.00017426|0.00005049|通过|
|D_delay_noise|0.00009457|0.00014243|0.00001110|通过|

这证明此次配置修复通过了上述仿真协议，不能折算为实机停车、全场景导航或整车部署完成。沿用原USD/模型/质量/惯量/滚子几何与0.5Nm轮上限、原阻尼；使用480Hz及既有八关节有限运输保持。没有重训或提高力矩。地面摩擦0.5/0.5、恢复系数0.8显式记录，停车profile采用PGS、bounceThreshold=0.2m/s；均不是实测地面标定。

## 实现与拒绝条件

新增deployment/scene_profile.py，统一settings/apply_scene_profile/read_scene_profile。legacy显式复现TGS/阈值0，parking显式使用PGS/阈值0.2；地面材料值两者一致。
写入前要求唯一、身份明确的有效PhysicsScene，唯一且确实绑定到地面碰撞的材料；重复场景、材料歧义、错误绑定均拒绝。SDK reset后再次读取并核对Scene和材料字段。非法参数回退警告直接拒绝验收。

deployment/wheel_diagnostics.py的run必须显式传--physics-profile，缺失时在启动SDK前拒绝；源码冻结加入scene_profile.py，子进程输出保存到native.log。即使SDK close返回0，只要有native-error、缺raw或参数回退，也不能通过。指定profile评分时，raw中的profile身份及数值必须匹配。
analyse未指定profile时保留历史未标记记录的开发诊断兼容性；不得把旧记录升级成新profile成绩。现有preflight/replay/observe/mission入口及硬件禁用边界不变。原候选包仍保留，未替换Pi上的任何服务或固件。

## 验证与复现

先观察8个模块缺失失败，再实现基础入口；CLI显式profile、非法地面记录等失败用例也均实际RED后修复。定向CPU回归27通过、1跳过；真实SDK单元检查9项通过。最终明确目录完整回归1051通过、2跳过、10子测试通过，97.45秒，零失败。测试集合有重叠，不能相加作独立样本量。
跳过项：deployment.test_field_session.test_record_refuses_symlink_manifest_before_writing_image: platform symlink privilege unavailable: [WinError 1314] 客户端没有所需的特权。: 'C:\\Users\\zzw\\AppData\\Local\\Temp\\pytest-of-zzw\\pytest-1040\\test_record_refuses_symlink_ma0\\outside.jsonl' -> 'C:\\Users\\zzw\\AppData\\Local\\Temp\\pytest-of-zzw\\pytest-1040\\test_record_refuses_symlink_ma0\\alias\\frames.jsonl'; deployment.test_scene_profile.test_actual_sdk_profile_and_ambiguous_scene_refusal: could not import 'pxr.Usd': No module named 'pxr'。

公共入口原失败轨迹复验命令（在工作树根目录执行；再次运行需改用新输出目录）：

```powershell
& 'C:/Users/zzw/AppData/Local/Programs/Python/Python311/python.exe' -B -m deployment.wheel_diagnostics run --mode replay --runtime-root D:/c26_isaac/c26_isaac --asset D:/c26_isaac/c26_isaac/assets/usd/c26.usd --damping-si legacy --physics-profile parking --trace .validation/unattended-20261023/native-multi-stress-r1.json --case B_base --output .validation/scene-repair-20261026/failed-replay-r1
```

六例→正对照→独立布局严格串行；独立启动包装器先检查前两项验收通过。继承旧冻结布局、种子及噪声：开发seed20261023，独立seed20261024；保持原100ms整帧延迟、位置/角度/扫描噪声、路径余量与安全门。独立布局保留其冻结的物理原点[4,4]，开发场景仍用原世界位置；没有凭独立成绩再调参数。当前候选源码单独冻结，旧布局文件中的历史候选SHA不充当新源码SHA。这两组独立布局现已使用，后续模型选择不可再把反复使用的结果当成新留出成绩。

近似日志建立至raw写出耗时：{"six": 833.96, "independent": 280.8, "positive": 43.34}秒，含启动、逐子步接触/余量采样和文件写入。仅记录诊断运行成本，未做严格同机TGS/PGS性能配对，不授予实时执行或Pi性能资格。

## 证据与剩余边界

证据根.validation/scene-repair-20261026-r2/：

- final-acceptance.json：总验收、完整回归及跳过原因。
- six/independent/positive-freeze.json：实际源码摘要；对应-process.json、-r1.log、-r1.json保存命令、退出码、日志和raw。
- six/independent/positive-acceptance.json：各自原门槛评分，evaluate.py可再次对现有raw核验。
- full-regression.log/xml：完整回归证据；xreview.log保留审查后端原始失败。
- 公共入口配对证据保留在.validation/scene-repair-20261026/failed-replay-r1/；早期被用户允许结束的六例没有raw，不计通过，未覆盖。

资源恢复后才重启验证，并加入可用物理内存低于2GiB时的研究脚本自行退出保护。本轮SDK子进程均自然退出，未新增kill；内核池增长问题另行保留，不把停止仿真当成已经修复该问题。

独立代码审查**待补**：xreview预检通过，但CLI0.153.4实际拒绝gpt-6.1-sol，未产生有效结论。路由doctor配置CLI不存在，沿用主会话授权；router Luna/Sol编码调用0，xreview尝试1次，输入/输出token unknown，未估算节省。

下一步是独立代码审查及现场真实定位/速度/停车验收；机械臂通道、限位、当前毫米标定、实际抓放和携物仍待现场。此次结果不要求重训导航，也不允许自动启用硬件运动。原模型、原USD、旧包及用户其他修改保留；不合并、推送、烧录或连接Pi。
