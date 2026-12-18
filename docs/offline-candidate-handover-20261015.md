# C26 六项离线交付与实机缺项

当前交付为隔离worktree中的离线候选，硬件运动禁用，原源码和原模型保留。十小时任务截至北京时间2026-10-15 10:21；六项基础交付已具备对应证据，后续只处理新失败或覆盖缺口。

| 项目 | 已实现及验证 | 仍需硬件或额外数据 |
| --- | --- | --- |
| T1 导航入口与停止 | 真实Worker ONNX JSON预览，传感器过期/异常/定位无效/停机输出零；新增显式绝对XY误差界到达守卫，54针对性测试/12真实CLI输入通过 | ROS原生通信、雷达角度与坐标、真实里程计/定位及可信误差上界、急停和低速试车 |
| T2 姿态根因 | 自然竖直/俯仰/横滚响应、100Hz物理/20Hz控制、重复场景会话隔离及所有子步峰值；独立128+64全到达 | 仿真速度控制不能代替轮电机与真实动力学；实车姿态与停机 |
| T3 有界鲁棒性 | v4压力127/128及64/64；区域候选基础192/192、压力191/192，1超时保留；新事后ID检查拒绝重复/重叠，既有8报告结果未变；偏差非统一3cm模型 | 完整定位不确定性/多地图与实机资格；唯一ID不证明独立随机种子或来源；区域端点余量不足仍可能超时 |
| T4 视觉只观察 | 真实ONNX HTTP6旧图/同帧/过期/坏帧；新增捕获/读取时钟水位，旧帧400推理前拒绝、时钟回拨不复活检测框，19针对性与独立包HTTP通过 | Pi实时采集、端到端延迟及独立新数据准确率；旧开发图与注入store时钟不作实机证据 |
| T5 模拟整机流程 | 导航/停稳/对准/人工确认/返回/放置及异常退出；新增采样中断重置停稳窗口，47针对性测试/9真实CLI合成场景通过 | STM32身份/映射/安全限位、实际机械臂响应、真实测量与停稳、抓取/保持/放置及整机闭环 |
| T6 统一候选包 | v4-v7保留；最新v8独立84文件/2实际CPU事后审计入口通过；不变CPU运行入口/模型/配置/冻结源等字节继承v7的CLI/HTTP证据 | ARM64依赖、实际硬件部署和实机验收；包不含Isaac依赖/资产，新CPU守卫/审计未做原生验收 |

## 可直接检查的产物

根目录：`D:/c26_isaac/arm_runs/visual_alignment/20261015_offline_improvement/`。

- `combined-candidate-v4.zip`：统一候选包；SHA256 `87c77f3a13cfc5802c418a995cea6c5966d95c3502394d9b969bcf1f405bc1ce`。
- `combined-candidate-extracted-v4/`：独立解压副本，`bundle-demo-v4.json`记录53文件及实际CLI运行。
- `package-http-v4-fixed.json/log`：独立包视觉HTTP6旧图、过期stale、坏帧400及清理验证。首次驱动误以为旧记录含image_base64，KeyError前后均finally关闭服务器；失败脚本/log保留，修正版从原数据集按ID取JPEG并核对原SHA。未将此驱动错误当模型错误。
- `qualification-v4.json`与`stress-qualification-v4.json`：基础与独立有界压力门槛，两者硬件许可false。
- `single-scene-qualified-full/near.json`、`stress-qualified-full/near.json`及逐帧trace：原生仿真原始结果；原生作业02:30/02:38结束，本轮05:21后核对，不伪造中间工作记录。
- `substep-timing-session.json`：10控制周期约0.5s、50物理回调、会话层编辑证明。
- `stress-full-blocked-root-cause.json`：保留1次拒绝通行的CPU根因复现，不修改失败计数。

在解压目录运行`python -B -m deployment.offline_bundle demo --package .`验证CPU入口；启动只观察HTTP用`python -B -m visual_alignment.observation_service --config runtime.json --port 8100`。只绑定127.0.0.1，必须由已旋转180°的320×240 JPEG送帧；不会连接Pi、ROS或串口。依赖需事先可用，不自动安装。

`simulation/source/`是隔离附带的代码与配置，默认CPU入口不会导入或执行它。profile记录本机已验证CLI及外部原生项目路径，非自动加载器或可直接套用的ROS配置；迁移机器后须明确提供并检查对应Isaac版本、原环境源码、资产和模型，不能宣称此包独立启动原生仿真。

## 接续要求

v4代码历史回归484 passed/22.97s/exit0。v5到达误差界守卫两组回归525项、xreview xr-20261015-7bca5c APPROVED/open0。最新停稳采样连续性修复完整534 passed/21.22s/exit0，独立xreview xr-20261015-9794e5 round1 APPROVED/open0/exit0；原7源码/模型SHA及v4/v5 ZIP本轮再次未变，审查记录保留。

路由累计Luna11/Sol0，input2537256/output24870/cached-input2146560，明细router-usage-case-identity-gate.json；独立审查usage未知。所有旧权重、失败日志、旧包、缓存和路由状态保留，无合并/推送/上传/删除/kill。PID39860仍待此前用户结束许可，不重复询问。

新拒绝案例的区域目标实验及四组新种子原生资格已结束。详见docs/navigation-goalregion-candidate-20261015.md；v5 ZIP SHA256 4d02f5c3b0bf034210502ef9c10c9620e70ab4e18981fca6cb7367179533c98e，bundle-demo-v5.json/package-http-v5.json为独立包实际验证。保持原门槛和膨胀，不能把新的CPU误差界守卫冒充已在原生运行或实机验证。后续只处理独立审查新发现或新的覆盖缺口，不重复成功试验凑时长。

v6阶段包及停稳采样中断修复详见docs/mission-rest-continuity-candidate-20261015.md；combined-candidate-v6.zip SHA256 b22fb2e69d3c24fe1257ecd258256d45020807322cdadca8e4f7acf7b7a9f4d1，bundle-demo-v6.json/package-http-v6.json为独立解包实际证据。新增CPU修复未做原生/实机验收，原生基础192/192、压力191/192及1超时保持。

v7阶段只观察时序修复详见docs/observation-ordering-candidate-20261015.md；545完整回归、xreview xr-20261015-c7754a APPROVED/open0/exit0。ZIP SHA256 fe097df5d83cb5047b15f39f9b53329ae6f2d77ba8a8b9387df781d119b26fe9，独立77文件与实际HTTP时序故障验证通过。旧图正样本误选/Windows路径驱动两次前置失败均保留，未改模型/阈值或原生结果。

最新v8事后资格检查详见docs/qualification-case-identity-candidate-20261015.md；559完整回归/18针对性、xreview xr-20261015-c2f4c2 APPROVED/open0/exit0。ZIP SHA256 b3aaa7552a14ae83abf18f55492b6b76cbec7d75232768a94d8527f022b79d6f，独立84文件/2审计子进程通过，bundle-audit-v8.json。新审计源在audit/source，旧22原生源在simulation/source精确保留；对8份旧报告的CPU核查不增加物理样本/不改失败分母，唯一ID仅为必要计数条件。

## 最终截止状态
授权已于2026-10-15 10:21结束，自动化c26已暂停。最新既有交付是v9（88文件/575完整回归/24实际CPU导航输入，源与原始扫描停止修复对应），先前v8等版本仍保留。最终完成项、真实硬件缺项、证据、调用计量与收尾时序统一见docs/offline-improvement-20261015-final.md；不要继续按上文历史状态启动新工作。
