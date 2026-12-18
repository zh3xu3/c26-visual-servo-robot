# C26 树莓派统一测试台（Test Hub）

一个入口、固定清单、无动力测试。Windows 双击启动，经 Tailscale 上的 SSH 启动树莓派
总控服务，只建立一条端口转发，健康检查通过后才打开网页；所有子页面都在
`http://127.0.0.1:8100/tests/<模块>/` 下同源提供。

> 本版范围：**无动力测试**。轮组使用**假串口**，机械臂只做**离线回放**，板端诊断**只读**。
> 本轮**未**做：实机架空、低速落地、STM32 动作与刷写。这些留给单独的现场验收，
> 本轮的日志和报告**不构成**实机动作证据。

## 1. 快速开始

1. 安装（只需一次，在树莓派上）：

   ```bash
   cd ~/c26_isaac   # 或任意已同步的工作树/部署副本
   bash deploy/pi/install-c26-test-hub.sh
   ```

   重部署时重复执行同一条命令即可；若总控已在运行，脚本会重启它并等待
   `/healthz`，让新代码生效（不会触碰 8092/8097 的既有服务）。

2. 启动（Windows）：双击 `Start-C26-TestHub.cmd`（或运行
   `pwsh -File Start-C26-TestHub.ps1`）。

3. 浏览器会打开 `http://127.0.0.1:8100/`。首页列出全部模块、就绪状态与
   启动／打开／停止／日志入口。

脚本执行的顺序是固定的：校验 known_hosts 主机身份 → 用**一条** SSH 连接启动
`c26-test-hub.service` 并同时建立 `-L 8100:127.0.0.1:8100` → 轮询 `/healthz` →
健康检查通过后才打开网页。任何一步失败都会以非零退出码结束，并且**不会**打开网页。

认证复用本机现有 SSH 机制：已配置的密钥／ssh-agent 直接生效；没有密钥时由 OpenSSH
在本窗口自行提示输入密码（不回显、不落盘）。脚本不保存、不读取也不传递任何密码。

## 2. 端口与模块

**唯一入口是 8100。** 下表的「Pi 端口」是各服务在本机监听的后端端口，
不是给人打开的地址——所有页面都在 `http://127.0.0.1:8100/tests/<模块>/`。

| 模块 | 后端端口 | 页面 | 交付形态 |
|---|---:|---|---|
| 总控首页 | **8100** | `/` | 本仓库新服务，仅绑定 `127.0.0.1` |
| 相机与采图 | 8092 | `/tests/camera/` | **复用**已部署固定 640×480 取流服务 |
| 连续采图 | 8097 | `/tests/capture/` | **复用**已部署采图页与既有落盘数据 |
| 轮组测试 | 8099 | `/tests/chassis/` | `c26-test-chassis.service`，复用 `chassis_power_web/` 与 `designs/c26-chassis-power/index.html` |
| 识别模型 | 8098 | `/tests/detector/` | `c26-test-detector.service`，独立服务接入（旧 8098 依赖旧相机协议，已弃用） |
| 机械臂回放 | 8101 | `/tests/arm/` | `c26-test-arm.service`，复用 Pi 上 `s2-ff-target-20261120-r1` |
| Pi 压力测试 | 8102 | `/tests/stress/` | `c26-test-stress.service`，30 秒 / 5 分钟两档 |
| 板端诊断 | 共用 8100 | `/tests/diagnostics/` | 总控内嵌，只读枚举 |

只有 **8100** 会被转发。浏览器不会直接访问任何 Pi 端口，子页面全部经总控同源提供：
`/tests/camera/frame` 之类的资源由总控 8100 代理到对应的回环服务。

> **轮组页只有一个入口**：`http://127.0.0.1:8100/tests/chassis/`。
> 8099 是 chassis 服务的内部后端，由总控转发，**不单独转发、不作为人工入口**。
> 直接 `ssh -L 8099:...` 属调试手段，会绕过总控的会话与端口规则，交付验收不采用。

> **监听地址差异**：8092 绑定 `127.0.0.1`；已部署的 8097 绑定 Pi 的 Tailscale 地址
> `100.97.4.90`。两者都只在 Pi 本地可达，总控按清单里的实际地址探测与转发，浏览器
> 仍然只见 8100。

## 3. 服务管理（固定清单）

网页上的每个按钮只映射到预定义模块与预定义用户服务：

- **启动**：`systemctl --user start <模块固定 unit>`，随后等待 unit active 且
  健康检查通过。重复启动返回 `already_running`，不会重复执行。
- **端口占用**：返回 `conflict`（HTTP 409），**保留现有进程**，绝不 stop/kill 或改绑端口。
- **崩溃**：unit 进入 failed 立即报 `process_exited`，不等满整个就绪窗口。
- **拒绝任意输入**：请求体只接受 `session`、`module`、`options`；模块 id 必须命中
  清单，否则 400。控制器不接受命令、路径、地址或端口字符串。
- **会话**：`POST /api/session` 发放令牌；换新令牌会立即作废旧令牌（旧令牌 403
  `bad_session`）。缺令牌 403 `missing_session`，跨源 `Origin` 403 `cross_origin`，
  非回环 `Host` 403 `bad_host`。
- **端口独占**：总控拒绝与其它进程共用监听端口（Windows 上显式关闭 `SO_REUSEADDR`），
  端口被占时报错退出而不是把请求分给两个进程。
- **日志**：`/api/logs?module=<id>&lines=<1..1000>`，行数越界返回 400，
  journal 不可用时返回 503 并带原因。
- **报告下载**：`/api/report?name=<文件名>`，只允许直达 `reports/` 下
  `.json/.log/.txt/.md` 文件；路径穿越、隐藏文件、其它后缀一律 400/404。

## 4. 模型配置

| 用途 | 路径 | 说明 |
|---|---|---|
| 冻结 320 检测器 | `/home/zh3/c26_deploy/releases/readiness-v12-r5-20261021/runtime.json` | `model.onnx` + SHA-256，`motion_enabled=false` |
| 640 搜索模型（可选） | `/home/zh3/c26_deploy/search640/runtime_search_640.json` + `model_search_640.onnx` | 缺任一文件时页面标记「待就绪」 |
| 机械臂 S2 | `/home/zh3/c26_deploy/validation/s2-ff-target-20261120-r1/` | `s2_ff_target.onnx`、`parity.npz`、`verify.py`、`SHA256SUMS.json` |

识别模型链路与导航代码一致：取**原生 640×480** 帧 → `cv2.INTER_AREA` 缩到
**320×240** → 跑已验收的冻结检测器。页面显示红蓝物块框、置信度与延迟，并明确标注
`source_resolution` / `canonical_resolution` / `resampling: area`。

> **实测提示（2026-11-23）**：当前台面场景下实拍帧最高置信度约 0.06，低于冻结阈值
> 0.25，因此页面显示 0 个框；而同一服务对已验收归档帧仍给出 0.543 的蓝框（正对照见
> `.validation/visual-servo-nav-dsh-20261122/test-hub/REPORT.md` §6）。这是场景/域问题，
> 不是链路问题。**不要为此下调冻结阈值**；应调整摆位、光照或补采现场数据。

模型文件缺失或哈希不符时，模块状态为**待就绪**并给出具体原因
（`missing_model`、`model_hash_mismatch`、`missing_runtime_search_640` 等），
不会用占位模型冒充推理成功。

## 5. 日志与报告下载

- 服务日志来自 `systemctl --user journalctl -u <unit>`，网页「查看日志」即读取它。
- 运行期证据写入 `$C26_ARTIFACTS`（默认 `/home/zh3/c26_deploy/test-hub/`）：
  `reports/`（JSON 报告）、`arm/`（回放报告）、`logs/chassis-journal.jsonl`（点动逐事件）。
- 网页「报告」入口只从 `reports/` 取文件，通过 `/api/report?name=...` 下载。
- 本机验收日志与最终报告另存于
  `D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/test-hub/`。

## 6. 重启恢复

- `c26-test-hub.service` 设为 `Restart=on-failure`，`StartLimitIntervalSec=0`，
  异常退出后 3 秒自动重启。
- 只有总控 unit 被 `enable`；子模块 unit 保持 `disable`，由网页按需拉起，
  避免开机即占用端口。
- 树莓派重启后：重新双击 `Start-C26-TestHub.cmd` 即可。脚本会重新 `start` 总控，
  再建立转发与健康检查；子模块按需启动，状态在首页可见。
- 需要用户级开机自启（不依赖 SSH 登录）时，执行一次
  `loginctl enable-linger zh3`；脚本本身不改动 linger 设置。

## 7. 卸载

```bash
bash deploy/pi/install-c26-test-hub.sh --uninstall
```

卸载会 `disable --now` 并删除 `c26-test-*.service`，然后 `daemon-reload`。
**不会**删除代码目录（默认 `/home/zh3/c26_test_bench`）和证据目录
（默认 `/home/zh3/c26_deploy/test-hub/`），也不会触碰 8092/8097 的既有服务。

## 8. 安全与边界

- `motion_enabled=false`、`hardware_io=false` 贯穿首页、子页面、检测结果、压测指标与诊断报告。
- 轮组页面顶部固定标注**假串口**；实测轮速恒为 `未知`，协议回执只代表链路状态，
  不代表轮子真的转动。
- 机械臂只调用离线校验脚本，不打开任何设备；报告带 `hardware_qualified=false`。
- 板端诊断只做 `glob` / 读文件 / `statvfs`，设备枚举**只读**，不打开串口。
- 未验证项：实机架空点动、低速落地行驶、STM32 串口动作、固件刷写、障碍与轮速反馈
  接入。**假串口回执、历史报告和测试替身都不能当作本轮硬件动作证据。**

## 8.1 实测状态（2026-11-23，板端无动力验收）

| 项 | 结果 |
|---|---|
| 一键启动 + 单端口转发 + 健康检查 | 通过（`20-launcher.log`） |
| 7 个模块页 / 同源转发 / 会话与来源门禁 | 30/30 通过（`21-forwarded-entry.json`） |
| 相机 640×480 实拍解码 | 通过，帧龄 0.01–0.07 s |
| 冻结 320 检测器 | 链路正常；当前台面场景 0 框（见 §4 提示） |
| 机械臂数值对齐 + 15 Hz 回放 | 通过：max\|Δ\| 1e-7、15.0000 Hz、0 错过 |
| 30 秒压测（detector320 / arm_s2） | 通过：0 错误，P50/P95/P99 已记录 |
| 5 分钟档启动 / 取消 / 槽位回收 | 通过 |
| 端口冲突保留既有进程 | 通过（409，外部进程存活） |
| 模块与总控崩溃恢复 | 通过（systemd 自动拉起，状态正确） |
| 8092 / 8097 全程可用 | 通过 |
| STM32 串口 / 运动指令 | **全程未打开、未发送** |

完整证据与判据见 `.validation/visual-servo-nav-dsh-20261122/test-hub/REPORT.md`。

## 9. 代码结构

| 路径 | 作用 |
|---|---|
| `c26_test_hub/catalog.py` | 固定模块清单（端口、路径、unit、健康路径） |
| `c26_test_hub/services.py` | `systemctl --user` 状态机、冲突检测、幂等启动 |
| `c26_test_hub/server.py` | 单入口 HTTP、会话、同源与 Host 校验、报告/日志、代理 |
| `c26_test_hub/pages.py` | 首页与模块页（由清单生成） |
| `c26_test_hub/camera.py` | 只读取流客户端（尺寸、帧 ID、帧龄） |
| `c26_test_hub/detector.py` | `INTER_AREA` 缩放到 320 + 冻结检测器 + 就绪状态 |
| `c26_test_hub/arm_replay.py` | S2 校验包哈希复核与 15 Hz 回放调度 |
| `c26_test_hub/stress.py` | 单任务压测、取消、超时回收、P50/P95/P99 |
| `c26_test_hub/diagnostics.py` | 只读板端诊断 |
| `c26_test_hub/chassis.py` | 复用既有轮组控制器（仅假串口） |
| `c26_test_hub/__main__.py` | 总控进程入口 |
| `c26_test_hub/*_service.py` | 8098 / 8101 / 8102 独立服务入口 |
| `Start-C26-TestHub.ps1` / `.cmd` | Windows 一键启动与双击入口 |
| `deploy/pi/install-c26-test-hub.sh` | 树莓派用户服务安装／卸载 |
| `deploy/pi/c26-test-hub.service` | 参考 unit 模板（回环 8100） |

## 10. 本地验证

```bash
python -B -m pytest -q -p no:cacheprovider c26_test_hub/tests
```

覆盖：清单与 unit 约束、重复启动、端口占用保留进程、错误／过期会话、跨源与 Host
校验、子页面访问、进程异常、模型缺失与哈希不符、640 选项待就绪、压测单任务／取消／
超时回收、机械臂哈希与回放、诊断只读、启动脚本单端口与健康检查顺序、安装脚本范围。
