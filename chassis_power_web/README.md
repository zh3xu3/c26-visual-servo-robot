# C26 底盘动力网页测试 — 使用说明

配套计划：[CHASSIS_POWER_WEB_TEST_PLAN_20261123.md](../CHASSIS_POWER_WEB_TEST_PLAN_20261123.md)

代码位置（工作树 `D:/c26_isaac/.worktrees/codex/visual-servo-nav-20261122`）：

| 路径 | 作用 |
|------|------|
| `chassis_power_web/controller.py` | 锁定默认、单租约点动状态机 |
| `chassis_power_web/server.py` | 仅回环 HTTP 服务、同源校验、后端计时器 |
| `chassis_power_web/demo_wire.py` | 假串口（仅回执与轮帧记录，无实测轮速） |
| `designs/c26-chassis-power/index.html` | 操作页 |

## 0. 端口：只用 8100

本页**不是**一个独立入口。统一测试台是唯一入口：

```
http://127.0.0.1:8100/tests/chassis/
```

`c26-test-chassis.service` 仍在回环 `8099` 上提供内部后端，但那是**进程内部细节**：
不经浏览器直连，也不单独转发。总控 8100 通过白名单把
`/tests/chassis/{operator,state,session,unlock,jog,stop}` 同源转发过去，
页面本身用相对路径，不含任何端口。

| 端口 | 角色 |
|---|---|
| **8100** | **唯一入口**（总控，回环；Windows 启动脚本只转发这一个） |
| 8099 | chassis 服务内部后端（回环，仅由 8100 转发，非人工入口） |
| 8092 / 8097 | 既有相机与采图（沿用） |

## 1. 启动（假串口，无动力）

由总控按需拉起，通常不需要手工执行。手工调试时：

```bash
cd /path/to/c26_isaac          # 仓库根目录（含 c26_isaac/ 与 chassis_power_web/）
python -B -m chassis_power_web.server \
  --port 8099 \
  --journal /var/log/c26/chassis-power-journal.jsonl \
  --duration 3600
```

启动后第一行输出会给出实际地址：

```json
{"url": "http://127.0.0.1:8099/", "hardware_mode": false, "fake_serial": true}
```

这只是后端就绪信号，**不是给人打开的入口**——请在 8100 的
`/tests/chassis/` 下操作。

参数（默认值即首轮上限，可调低不可调高）：

| 参数 | 默认 | 上限 | 说明 |
|------|------|------|------|
| `--linear-limit` | 0.05 | 0.05 m/s | 线速度命令上限 |
| `--yaw-limit` | 0.10 | 0.10 rad/s | 偏航命令上限 |
| `--max-jog` | 0.5 | 1.0 s | 单次按住上限 |
| `--lease` | 0.15 | 0.30 s | 保活租约 |
| `--arm-timeout` | 0.3 | 1.0 s | 解锁回执超时 |
| `--duration` | 3600 | — | 到时自动关停 |

`--port` 默认 8099。**部署前必须核对端口占用**：

```bash
ss -ltnp | grep -E ':(8099)\b' || echo '8099 free'
```

`--serial-port` 会被显式拒绝（见 §4）。

## 2. 打开方式（经总控，单端口转发）

不需要为本页单独转发任何端口。双击 `Start-C26-TestHub.cmd`，它只建立

```
-L 8100:127.0.0.1:8100
```

然后浏览器打开 `http://127.0.0.1:8100/tests/chassis/`。

同源与租约语义不变：后端校验 `Host` 与 `Origin`，转发的请求由总控代填为
chassis 后端自身的回环地址；其他来源的控制请求返回 403。
一个浏览器窗口持有控制租约；再开一个窗口会接管并让前一个失效（同时停机）。

> 直接 `ssh -N -L 8099:...` 直连后端属于调试手段，会绕过总控的会话与
> 端口规则，**不作为交付入口**。

## 3. 操作顺序

1. 打开页面，确认顶部徽标是「假串口（或实机架空）· 已锁定」。
2. 勾选「四轮已完全离地，车架已固定」和「现场有人守物理断电开关」。
3. 点「申请解锁本次点动」。**看到「已收到 @C26:ARMED:1!」才表示本次解锁成功**。
4. 按住任一方向按钮。松开、移出按钮、切换标签页、窗口失焦都会立即停机。
5. 单次最多 0.5 秒，到时会自动停机并锁定；再次点动必须重新申请解锁。
6. 任何时候可点红色「停止并锁定」。

页面不提供串口选择、原始协议发送或在线修改限速。

## 4. 首轮为假串口

本版**只发布假串口路径**。真实串口模式需要现场阶段单独评审：

```
refusing --serial-port: real chassis motion requires the field stage.
```

原因：真实底盘上电需要现场急停、人工守断电、车轮悬空确认，并且要有真实轮速反馈才能判断物理停转。本仓库的桌面端协议层 `MotionLink.feedback()` 的
`measured_positions` 仍为 `None`；STM32 侧虽有 `$C26DIAG` 的 `rt_mmps` 字段，
但尚未在实机上标定核对，因此页面把「实测轮速」一律显示为未知。

## 5. 证据

`--journal` 写入逐事件 JSONL：`unlock_requested`、`jog_started`、`unlock_confirmed`、`stopped`（含 `reason`）、`command_refused`。每行 `measured_wheel_speeds` 恒为 `null`——不编造遥测。

停机原因取值：`released`、`operator`、`hold_cap`、`lease_expired`、`arm_timeout`、`serial_error`、`session_taken`、`service_exit`。

## 6. 本地验收（无需硬件）

```bash
python -B -m pytest -q -p no:cacheprovider chassis_power_web/tests
```

覆盖：默认锁定、缺回执、非法参数、非法方向、互斥、长按上限、松手、租约超时、迟到回执、重复请求号、过期序号、串口故障、服务退出、重连不复动、同源与会话、页面静态契约，以及基于真实 `MotionLink` 与 `$Car:`/`$DST!` 编码的集成用例。

另在 `c26_test_hub/tests/test_single_entry_ports.py` 固定单入口约束：
文档不得宣传第二入口端口，页面不得含绝对端点。

## 7. 首轮不做什么

不刷写 STM32；不接机械臂、夹爪、视觉导航；不做落地行驶；不做串口选择或在线改限速。
