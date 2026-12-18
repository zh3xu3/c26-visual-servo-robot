#!/usr/bin/env bash
# C26 树莓派统一测试台 —— 用户服务安装 / 卸载脚本
#
# 安装：
#   bash deploy/pi/install-c26-test-hub.sh
#   bash deploy/pi/install-c26-test-hub.sh --prefix /home/zh3/c26_test_hub_bench
# 卸载（保留日志与报告）：
#   bash deploy/pi/install-c26-test-hub.sh --uninstall
#
# 只安装 c26-test-* / c26-arm-hand-eye(8095) / c26-auto-grasp(8099) 用户服务，监听 127.0.0.1；不启停、不改写既有的
# c26-openmv-20261120.service 与 c26-vga640-capture-web.service（8092/8097），
# 不打开串口、不发送运动指令。
set -euo pipefail

UNIT_HUB=c26-test-hub.service
UNIT_CHASSIS=c26-test-chassis.service
UNIT_DETECTOR=c26-test-detector.service
UNIT_ARM=c26-test-arm.service
UNIT_STRESS=c26-test-stress.service
UNIT_ARM_HAND_EYE=c26-arm-hand-eye.service
UNIT_AUTO_GRASP=c26-auto-grasp.service

ARTIFACT_ROOT="${ARTIFACT_ROOT:-/home/zh3/c26_deploy/test-hub}"
PREFIX="${PREFIX:-/home/zh3/c26_test_bench}"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
REPO_SRC="${REPO_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON="${PYTHON:-/home/zh3/c26_deploy/.venv/bin/python}"
ARM_PYTHON="${ARM_PYTHON:-/home/zh3/c26_deploy/validation/v16-20261027-r2/venv/bin/python}"

usage() {
  sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

UNINSTALL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --uninstall) UNINSTALL=1; shift ;;
    --prefix) PREFIX="$2"; shift 2 ;;
    --artifacts) ARTIFACT_ROOT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ "$UNINSTALL" -eq 1 ]; then
  echo "==> 停止并移除 C26 测试台用户服务（保留 $ARTIFACT_ROOT 下的日志与报告）"
  for unit in "$UNIT_STRESS" "$UNIT_ARM" "$UNIT_ARM_HAND_EYE" "$UNIT_AUTO_GRASP" \
              "$UNIT_DETECTOR" "$UNIT_CHASSIS" "$UNIT_HUB"; do
    systemctl --user disable --now "$unit" 2>/dev/null || true
    rm -f "$UNIT_DIR/$unit"
  done
  systemctl --user daemon-reload
  systemctl --user reset-failed 2>/dev/null || true
  echo "==> 已卸载。代码目录 $PREFIX 与证据目录 $ARTIFACT_ROOT 未被删除。"
  exit 0
fi

echo "==> 检查 Python 运行时"
for bin in "$PYTHON" "$ARM_PYTHON"; do
  if [ ! -x "$bin" ]; then
    echo "缺少可执行 Python: $bin" >&2
    exit 1
  fi
done

echo "==> 准备证据目录 $ARTIFACT_ROOT"
mkdir -p "$ARTIFACT_ROOT/logs" "$ARTIFACT_ROOT/reports" "$ARTIFACT_ROOT/arm" \
         "$ARTIFACT_ROOT/hand_eye_arm"

echo "==> 校验核心产物（只读）"
READINESS=/home/zh3/c26_deploy/releases/readiness-v12-r5-20261021
if [ ! -f "$READINESS/runtime.json" ]; then
  echo "缺少冻结检测器 runtime.json: $READINESS" >&2
  exit 1
fi
if [ ! -d /home/zh3/c26_deploy/validation/s2-ff-target-20261120-r1 ]; then
  echo "缺少机械臂校验包 s2-ff-target-20261120-r1" >&2
  exit 1
fi

echo "==> 部署代码到 $PREFIX"
mkdir -p "$PREFIX"
for path in c26_test_hub visual_servo_nav visual_alignment chassis_power_web designs \
            navigation_optimization calibration visual_servo_config.json; do
  if [ -e "$REPO_SRC/$path" ]; then
    cp -a "$REPO_SRC/$path" "$PREFIX/"
  fi
done

# 轮组假串口复用 c26_isaac.control_link（仅标准库）。只拷贝该协议模块，
# 不引入依赖 Isaac Sim 的其它 c26_isaac 子模块。
echo "==> 部署协议模块 c26_isaac.control_link"
mkdir -p "$PREFIX/c26_isaac"
: > "$PREFIX/c26_isaac/__init__.py"
cp -a "$REPO_SRC/c26_isaac/control_link.py" "$PREFIX/c26_isaac/"

echo "==> 写入 $UNIT_DIR 下的用户服务"
mkdir -p "$UNIT_DIR"

write_unit() {
  local name="$1"; shift
  cat > "$UNIT_DIR/$name"
}

write_unit "$UNIT_HUB" <<UNIT
[Unit]
Description=C26 Test Hub (loopback 8100, no motion)
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=$PREFIX
Environment=PYTHONPATH=$PREFIX
Environment=PYTHONUNBUFFERED=1
Environment=C26_ARTIFACTS=$ARTIFACT_ROOT
ExecStart=$PYTHON -B -m c26_test_hub --host 127.0.0.1 --port 8100 --reports $ARTIFACT_ROOT/reports
Restart=on-failure
RestartSec=3
KillMode=mixed
TimeoutStopSec=15
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=full
ProtectHome=read-only
ReadWritePaths=$ARTIFACT_ROOT

[Install]
WantedBy=default.target
UNIT

write_unit "$UNIT_ARM_HAND_EYE" <<UNIT
[Unit]
Description=C26 arm + eye-in-hand station (loopback 8095, boots LOCKED, no motion)
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=$PREFIX
Environment=PYTHONPATH=$PREFIX
Environment=PYTHONUNBUFFERED=1
# --hardware only selects the real STM32 wire factory: the controller still boots
# with unlocked=false and opens the CH340 by-id node lazily on an on-site UI unlock,
# so a cold boot emits no servo frame and the serial stays unheld.
ExecStart=$PYTHON -B -m calibration.arm_hand_eye_web --host 127.0.0.1 --port 8095 --hardware --storage $ARTIFACT_ROOT/hand_eye_arm
Restart=on-failure
RestartSec=3
KillMode=mixed
TimeoutStopSec=15
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=full
ProtectHome=read-only
ReadWritePaths=$ARTIFACT_ROOT/hand_eye_arm

[Install]
WantedBy=default.target
UNIT

write_unit "$UNIT_AUTO_GRASP" <<UNIT
[Unit]
Description=C26 auto-grasp supervised console (loopback 8099, boots idle & locked)
After=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=$PREFIX
Environment=PYTHONPATH=$PREFIX
Environment=PYTHONUNBUFFERED=1
# Boot state is idle/locked: running=false, motion_enabled=false, unlocked=false
# until an operator starts a session. --chassis-config points at the CALIBRATED
# sign truth; a missing file degrades to dry-run instead of guessing wheel signs.
# 8099 端口互斥：本服务与 c26-test-chassis.service 都绑定 8099，绝不能同时启用。
ExecStart=$PYTHON -B -m visual_servo_nav.auto_grasp_web --host 127.0.0.1 --port 8099 --chassis-config /home/zh3/c26_deploy/visual_servo_config_calibrated.json
Restart=on-failure
RestartSec=3
KillMode=mixed
TimeoutStopSec=15
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=full
ProtectHome=read-only

[Install]
WantedBy=default.target
UNIT

write_unit "$UNIT_CHASSIS" <<UNIT
[Unit]
Description=C26 Test Hub - chassis jog panel (fake serial only, loopback 8099)
After=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=$PREFIX
Environment=PYTHONPATH=$PREFIX
Environment=PYTHONUNBUFFERED=1
ExecStart=$PYTHON -B -m chassis_power_web.server --port 8099 --journal $ARTIFACT_ROOT/logs/chassis-journal.jsonl --duration 86400
Restart=on-failure
RestartSec=3
TimeoutStopSec=10
NoNewPrivileges=yes
PrivateTmp=yes

[Install]
WantedBy=default.target
UNIT

write_unit "$UNIT_DETECTOR" <<UNIT
[Unit]
Description=C26 Test Hub - frozen 320 detector over native VGA (loopback 8098)
After=c26-openmv-20261120.service
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=$PREFIX
Environment=PYTHONPATH=$PREFIX
Environment=PYTHONUNBUFFERED=1
ExecStart=$PYTHON -B -m c26_test_hub.detector_service --host 127.0.0.1 --port 8098 --runtime $READINESS/runtime.json --search640-runtime /home/zh3/c26_deploy/search640/runtime_search_640.json --grasp320-runtime /home/zh3/c26_deploy/grasp320/runtime_grasp_320.json
Restart=on-failure
RestartSec=3
TimeoutStopSec=10
NoNewPrivileges=yes
PrivateTmp=yes
ProtectHome=read-only

[Install]
WantedBy=default.target
UNIT

write_unit "$UNIT_ARM" <<UNIT
[Unit]
Description=C26 Test Hub - S2 five-axis offline replay (loopback 8101)
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=$PREFIX
Environment=PYTHONPATH=$PREFIX
Environment=PYTHONUNBUFFERED=1
ExecStart=$PYTHON -B -m c26_test_hub.arm_service --host 127.0.0.1 --port 8101 --root /home/zh3/c26_deploy/validation/s2-ff-target-20261120-r1 --python $ARM_PYTHON --reports $ARTIFACT_ROOT/arm
Restart=on-failure
RestartSec=3
TimeoutStopSec=10
NoNewPrivileges=yes
PrivateTmp=yes
ProtectHome=read-only

[Install]
WantedBy=default.target
UNIT

write_unit "$UNIT_STRESS" <<UNIT
[Unit]
Description=C26 Test Hub - fixed-input stress jobs (loopback 8102)
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=$PREFIX
Environment=PYTHONPATH=$PREFIX
Environment=PYTHONUNBUFFERED=1
ExecStart=$PYTHON -B -m c26_test_hub.stress_service --host 127.0.0.1 --port 8102 --runtime $READINESS/runtime.json --arm-root /home/zh3/c26_deploy/validation/s2-ff-target-20261120-r1 --arm-python $ARM_PYTHON --reports $ARTIFACT_ROOT/reports
Restart=on-failure
RestartSec=3
TimeoutStopSec=10
NoNewPrivileges=yes
PrivateTmp=yes
ProtectHome=read-only

[Install]
WantedBy=default.target
UNIT

echo "==> 重新加载用户 systemd"
systemctl --user daemon-reload

echo "==> 启用（不自动启动）$UNIT_HUB / $UNIT_ARM_HAND_EYE / $UNIT_AUTO_GRASP"
for unit in "$UNIT_HUB" "$UNIT_ARM_HAND_EYE" "$UNIT_AUTO_GRASP"; do
  systemctl --user enable "$unit" >/dev/null
done

# 8099 端口互斥保护（必须保持）：c26-test-chassis.service（chassis_power_web 假串口
# 后端）与本轮新增的 c26-auto-grasp.service 都绑定 127.0.0.1:8099。8099 已归自动抓取
# 控台所有，因此这里显式把 chassis 置为 disabled（即使历史上被 enable 过），
# 也绝不 enable/start 它——否则两个服务抢端口，冷启动健康门禁将变得不可判定。
for unit in "$UNIT_CHASSIS" "$UNIT_DETECTOR" "$UNIT_ARM" "$UNIT_STRESS"; do
  systemctl --user disable "$unit" >/dev/null 2>&1 || true
done

# 重新部署后，已运行的总控仍加载着旧模块；重启一次让新代码生效。
# 只重启总控自己，不触碰 8092/8097 既有服务，也不改动正在运行的子模块。
if systemctl --user is-active --quiet "$UNIT_HUB"; then
  echo "==> 重启已在运行的总控以加载新代码"
  systemctl --user restart "$UNIT_HUB"
  for _ in $(seq 1 50); do
    systemctl --user is-active --quiet "$UNIT_HUB" && break
    sleep 0.2
  done
  if command -v curl >/dev/null 2>&1; then
    for _ in $(seq 1 50); do
      curl -fsS --max-time 2 http://127.0.0.1:8100/healthz >/dev/null 2>&1 && break
      sleep 0.2
    done
    if curl -fsS --max-time 2 http://127.0.0.1:8100/healthz >/dev/null 2>&1; then
      echo "    健康检查通过"
    else
      echo "    警告：总控重启后健康检查未通过，请查看 journalctl --user -u $UNIT_HUB" >&2
    fi
  fi
fi

cat <<DONE

==> 安装完成
    代码目录 : $PREFIX
    证据目录 : $ARTIFACT_ROOT
    启动总控 : systemctl --user start $UNIT_HUB
    健康检查 : curl -fsS http://127.0.0.1:8100/healthz
    8095 调姿 : systemctl --user start $UNIT_ARM_HAND_EYE   # 启动即 locked
    8099 抓取 : systemctl --user start $UNIT_AUTO_GRASP     # 启动即 idle/locked
    Windows  : 双击 Start-C26-TestHub.cmd

    8092 / 8097 既有服务未被改动；$UNIT_CHASSIS 保持 disabled（8099 归自动抓取控台）。
    本轮不打开 STM32 串口、不发送运动指令；两个新服务启动时均为 locked/idle。
DONE
