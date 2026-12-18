# 候选验收独立案例计数核查

2026-10-15 07:18，六项基础交付之后的已复现必要条件缺口。只修改CPU事后资格检查，不重跑原生仿真、不改原始报告或门槛、不连接Pi或运动。

## 根因和范围

修复前实际调用qualify：full中同一个case_id复制128次、near另一个case_id复制64次，全部arrived，返回simulation_candidate_accepted=true。原函数只按len(rows)检查“足够独立案例”，没有验证案例标识。

新检查要求非空字符串case_id，报告内无重复，full/near之间无重叠；缺失/无效ID拒绝，不把匿名行当独立案例。即使重复报告中仍有128个不同ID，也拒绝重复行，而不是删行去重后抬高结果。全部原始行仍进入原统计，失败分母、结果和比率保持。原128/64样本数、95%到达/1%姿态失败/2%近障终止、native-contract标记与hardware_motion_allowed=false不变。

唯一ID只是一项必要计数条件，不能证明独立随机种子、真实物理运行、来源/哈希可信或硬件资格；换名字的复制案例仍不是独立原生样本。这一改动未把原生合同的布尔参数变成自动证明，合同仍需外部实际证据。

## 验证证据

- 新test_qualification_case_identity.py先12失败/2原行为通过、exit1。重复全报告、单次重复/超出最少数量、near重复、跨报告重叠、缺/空/非法ID均被覆盖；有效报告及127/128带1超时仍保持原资格/分母。
- 原四个test_qualification.py的匿名重复引用fixture，改为独立字典/不同ID、full/near不同前缀，原result序列/计数、数字门槛和四个断言未改，没有弱化失败验证。
- 实际validation数组：Python311/python.exe -B -m pytest -q navigation_optimization/tests/test_qualification_case_identity.py navigation_optimization/tests/test_qualification.py；18 passed/exit0。
- 最新完整回归559 passed/21.12s/exit0，regression-case-identity-gate.log。独立xreview xr-20261015-c2f4c2 round1 APPROVED，总0/open0，exec45213实际exit0；审查记录保留，usage unknown。
- qualification-case-identity-proof.json：使用新检查器对v4/v5基础/压力四组、8份既有原生报告事后核查，所有资格与原summaries逐项一致；原报告SHA记录、原始文件未改。内存中注入重复case_id被拒绝。额外原生样本0、GPU作业0，不能重新累计这些已有样本。

原v4压力1次planner_blocked、v5压力1次timeout均保留。v5基础192/192、压力191/192与原生22文件冻结结果不变，新事后资格源不在此前原生运行中执行。

## v8 包及独立解包

产物根目录D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/。

combined-candidate-v8.zip，SHA256 b3aaa7552a14ae83abf18f55492b6b76cbec7d75232768a94d8527f022b79d6f。独立解压combined-candidate-extracted-v8/、84声明文件哈希通过，bundle-audit-v8.json记录实际验收argv/exit0。

audit/source/navigation_optimization/qualification.py是新CPU事后检查器；paired_evaluation.py仅提供既有纯CPU stats依赖、__init__.py为纯包声明。默认包根不会加载audit，CPU导入检查不启动Isaac。simulation/source中旧资格函数及其余22文件保持原生精确复现，不能把新审计源替换进去并假称原生执行过。

两次实际独立CPU子进程，从audit/source导入新qualification，核对导入路径与哈希，对包内v5基础/压力原始报告接受；内存重复/缺失/跨报告重叠拒绝，失败分母不变。报告中明确native合同来自先前独立保留的实际证据，不是本次新物理验证。

导航/任务/视觉入口、模型、配置、合成demo、已有CPU证据、全部冻结原生文件与已验v7逐字节一致。原7源码/模型、v4-v7旧ZIP均哈希未变。无需重复不变CLI/HTTP或把旧图与原生样本当新增测试；按相同源字节继承v7验证，新增审计入口单独实际验证。

本轮Luna1/Sol0，input259195/output1624/cached238592；累计Luna11/Sol0，input2537256/output24870/cached2146560，router-usage-case-identity-gate.json。doctor/实际路由任务/validation exit0，reviewusage unknown，不估算节省。

仍需ROS/雷达/定位与可信误差界、Pi/ARM64运行和实时采集、独立新图准确率、STM32映射/限位、低速停止/测量、实际夹取保持放置与整机闭环。截止10:21，09:51不新增GPU，只继续实际新失败/覆盖缺口。
