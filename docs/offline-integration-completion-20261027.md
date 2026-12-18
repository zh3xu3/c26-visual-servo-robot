# C26 离线接入与现场交付结果

完成核查日期：2026-10-27；从1439a42工作树继续。此次只使用本地回放、内存串口和模拟设备；没有连接Pi、打开真实STM32串口、烧录、重启既有服务或启用运动。既有未提交修改、原模型、USD和旧包保留。

## 六项交付状态

| 工作 | 状态与交付 | 尚未授予的资格 |
|---|---|---|
| 任务执行适配 | 已实现、离线验证：StageAdapter显式阶段路由，共用MotionLink；导航接当前有界接近、投影与守卫接口；对准复用有界五通道预览；PreparedArm接受显式配置的阶段计划 | 真实执行后端现场绑定、实际关节数量和安全动作未验收；导航/对准后端仍为预览 |
| 反馈接入接口 | 已实现、离线验证：注册sensor/simulated生产者，绑定包内容、时间、任务与安装标定身份；历史回放、人工确认、命令接受分开 | 规则不是实景抓稳/释放检测器；没有真实传感器就保持unknown |
| 数据审核准备 | 已验证208张开发图、16张无尺参考SHA和解码，原标签未改；生成检测框/顶面点待审草稿、失败复核项 | 人工真值待审；一次物理会话不能算3个独立会话，不发布独立精度 |
| 标定与阶段计划门禁 | 已实现、离线验证：身份、相机、区域、通道方向、脉宽限位、工作范围、独立验证状态；空模板拒绝动作；无默认居中与自动就绪 | 当前安装毫米标定、逐关节响应、动力停止待现场 |
| 任务页面 | 已实现、实际浏览器验证：红蓝完整演练、人工闭爪确认、暂停显示、刷新新空会话、未知抓稳超时停止；无相机明确标注 | 此次不接实时相机，不恢复已暂停的画面故障；不是实机控制台 |
| 候选包与交接 | 已构建、Windows/Linux独立解压验证，80声明文件、每平台38条实际命令符合退出码；现场手册齐全 | 当前ARM64未复验；独立审查后端超时，仍待审 |

## 验证证据

证据目录 `.validation/offline-integration-20261026-r1/`：

- `completion.json`：最终索引、源码摘要、平台结果、审核与硬件边界。
- `full-regression.log/xml`、`full-regression-receipt.json`：明确目录完整回归 **1099通过、2跳过、10子测试通过**；pytest 63.06秒，包装器含启动等约65.63秒，exit0；运行前后源码摘要一致。
- 跳过1：Windows缺少创建符号链接权限；跳过2：普通Python无pxr。此次未改物理源码，不重跑SDK；之前真实SDK及停车结果仍只按其冻结版本解释。
- `windows-r2/acceptance.json`、`linux-r1/acceptance.json`：同一ZIP的独立提取，Windows AMD64 / WSL Ubuntu x86_64，每平台38命令。含实际ONNX预检、红蓝正常和28条模拟故障、旧核心兼容、内存链路、空标定拒绝与历史图像推理。集合有重叠，不累加成独立任务样本。
- `windows-r1/` 保留第一次验收脚本按UTF-8解码Windows本地编码输出的失败；随后显式PYTHONIOENCODING=utf-8，新目录复验通过。不是隐藏模型失败或覆盖旧收据。
- `data-audit/`：208+16原图SHA均一致，208原图SHA唯一；近似重复未授予结论。50条“无检测需核对场景”、10条“可能边缘截断”仅是审核提示，不自动计为漏检或错误真值。
- `console-blue-complete.png`：实际本地浏览器蓝色模拟流程完成画面；浏览器还验证了红色、人工门禁、暂停显示与刷新、未知抓稳停止，控制台未检出error/warn。
- `xreview.log`：preflight通过，实际review **CODEX_TIMEOUT，45秒未返回**，exit1；未获得独立审查结论。

生产变更先经历失败测试：新适配层7RED、标定/数据工具14RED、模拟页面会话19RED、交付器2RED，再最小实现；另外有界对准缺口、启动状态、非法HTTP JSON和拒绝新机械臂请求后遗留旧计划均先复现失败再修正。最终新增48项定向用例通过；这些已经包含在1099中。

## 候选与运行

候选 `.validation/offline-integration-20261026-r1/c26-offline-v16-r1.zip`，约15.91MiB。

SHA256：`d45812d707aa3fc686bcd667ea9e8b2c3967fc4ea04556323f018f12efc59baf`。

独立解压后在包目录运行：

```text
python -B -m deployment.field_delivery verify --package .
python -B -m deployment.offline_cli preflight --package .
python -B -m deployment.execution_console --demo red
python -B -m deployment.execution_console --demo blue --fault unknown_grasp
python -B -m deployment.execution_console --port 8110 --duration 1800
```

最后一条仅启动本机模拟任务页，地址 http://127.0.0.1:8110/。与既有Pi端8100/8102服务无关；若端口被占，选另一个空闲本机端口，不结束其他进程。验证过程中创建的本机预览进程有自然退出期限，没有kill既有进程。

包内`readiness.json`绑定最新接口与配置源码摘要，`LEGACY-README.md`保留旧说明。旧包内历史资格JSON仍是旧版本证据；新包并不因包含停车profile代码而获得实车导航资格。独立审查在readiness中仍为pending。

## 路由与待完成项

路由doctor exit1：配置的版本化Codex可执行文件不存在；按已获主会话授权继续实现及测试，没有静默改PATH或绕过运行时检查。Luna编码0次、Sol编码0次；xreview审查尝试1次，无有效结果；输入/输出token计量unknown，不估算节省。

现场按手册依次核对设备/固件、方向限位、当前安装标定、动力停止、固定底盘抓放，再真实定位停车与携物。抓稳/释放感知及自动动作资格仍待真实数据和监督验证。先受监督导航与对准、人工闭爪；不因本次软件闭环通过就跳到无人全自动。
