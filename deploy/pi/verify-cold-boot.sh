#!/usr/bin/env bash
# C26 无动力冷启动验收脚本（只读校验，不打开 STM32 串口、不发运动指令）
#
# 覆盖：托管服务存活、8092 相机、8098 检测器（search640/grasp320 双尺寸）、
#      OpenMV/STM32 串口占用、手眼标定产物、4 轴抓取 ONNX 产物（含 SHA256）、
#      8100/8095 无动力与锁定状态、8099 自动抓取控台锁定状态、
#      标定底盘配置（calibrated/signs）与方案三模块可导入性。
# 任何一项失败即以非 0 退出；脚本自身绝不写串口、不启动运动。
set -euo pipefail

PASS=0
FAIL=0
check() {
  local name="$1"; shift
  if "$@" >/dev/null 2>&1; then
    echo "[PASS] $name"
    PASS=$((PASS + 1))
  else
    echo "[FAIL] $name"
    FAIL=$((FAIL + 1))
  fi
}
# Proving "this device has exactly N holders" needs a tool that can actually see
# holders. A missing fuser/lsof must FAIL the gate: silently counting zero is how
# the superseded form (fuser | wc -w inside bash -c) passed while the port was
# open to anything that felt like opening it.
check_owner_count() {
  local name="$1" pattern="$2" expected="$3" count
  if command -v fuser >/dev/null 2>&1; then
    count=$( { fuser $pattern 2>/dev/null || true; } | wc -w)
  elif command -v lsof >/dev/null 2>&1; then
    count=$( { lsof -t $pattern 2>/dev/null || true; } | wc -l)
  else
    echo "[FAIL] $name (neither fuser nor lsof is installed; ownership cannot be proven)"
    FAIL=$((FAIL + 1))
    return
  fi
  if [ "$count" -eq "$expected" ]; then
    echo "[PASS] $name"
    PASS=$((PASS + 1))
  else
    echo "[FAIL] $name (holders=$count expected=$expected)"
    FAIL=$((FAIL + 1))
  fi
}


# Verified deployment paths (read-only reuse of accepted artifacts).
HAND_EYE_RESULT="/home/zh3/c26_deploy/test-hub/hand_eye_arm/latest_eye_in_hand_result.json"
GRASP_MODEL_DIR="/home/zh3/c26_deploy/validation/arm-4dof-grasp-20261208-r1"
GRASP_MODEL="${GRASP_MODEL_DIR}/s2_ff_target_4dof.onnx"
GRASP_MODEL_SHA256="5b1d349cd3ac6da7b219059bb086c0d7dbed4a412bec1be3158d2d9f1e252d3d"
GRASP_VERIFY="${GRASP_MODEL_DIR}/verify.py"
GRASP_PARITY="${GRASP_MODEL_DIR}/parity.npz"
PY="/home/zh3/c26_deploy/.venv/bin/python"

echo "=== C26 Cold-Boot Readiness Verification ($(date -Iseconds)) ==="
# Services auto-start at boot either through user lingering or through an enabled
# GDM auto-login (this Pi runs AutomaticLoginEnable=true for the service user).
# Either mechanism is sufficient and both are checked read-only.
AUTOSTART_CMD='set -e
if loginctl show-user "$USER" -p Linger 2>/dev/null | grep -qx "Linger=yes"; then
  exit 0
fi
if grep -qs "^[[:space:]]*AutomaticLoginEnable[[:space:]]*=[[:space:]]*true" /etc/gdm3/custom.conf \
   && grep -qs "^[[:space:]]*AutomaticLogin[[:space:]]*=[[:space:]]*$(id -un)[[:space:]]*$" /etc/gdm3/custom.conf; then
  exit 0
fi
echo "neither user linger nor GDM auto-login is enabled for $(id -un)" >&2
exit 1'
check "user services auto-start on reboot (linger=yes or GDM auto-login)" bash -c "$AUTOSTART_CMD"
linger_now=$(loginctl show-user "$USER" -p Linger 2>/dev/null | cut -d= -f2)
echo "[INFO] loginctl Linger=${linger_now:-unknown}; GDM AutomaticLoginEnable is the boot path here"
check "c26-openmv-20261120 active" systemctl --user is-active c26-openmv-20261120.service
check "c26-test-hub active" systemctl --user is-active c26-test-hub.service
check "c26-test-detector active" systemctl --user is-active c26-test-detector.service
check "8100 /healthz responds 200" curl -fsS --max-time 3 http://127.0.0.1:8100/healthz
check "8100 stays motion-free (motion_enabled=false)" python3 -c "import json, urllib.request; d=json.loads(urllib.request.urlopen('http://127.0.0.1:8100/healthz', timeout=3).read()); assert d.get('motion_enabled') is False, d"
# /healthz does not carry hardware_io; the invariant lives in the deployed hub source.
check "8100 hub source pins hardware_io=false (deployed code invariant)" python3 -c "import pathlib; src=pathlib.Path('/home/zh3/c26_test_bench/c26_test_hub/server.py').read_text(encoding='utf-8'); assert \"'hardware_io': False\" in src and \"'motion_enabled': False\" in src"
check "8092 camera streaming 640x480 with fresh frame" python3 -c "import json, urllib.request; d=json.loads(urllib.request.urlopen('http://127.0.0.1:8092/status', timeout=3).read()); assert d.get('last_error') is None and d.get('last_frame_age_s', 9) < 0.75 and d.get('frame_id', 0) > 0"
check "8098 detector frozen320 & search640 both ready & motion_enabled=false" python3 -c "import json, urllib.request; d=json.loads(urllib.request.urlopen('http://127.0.0.1:8098/status', timeout=5).read()); assert d['options']['frozen320']['ready'] and d['options']['search640']['ready'] and d['motion_enabled'] is False and d['hardware_io'] is False"
check "8095 arm station locked (healthz ok & unlocked=false)" python3 -c "import json, urllib.request; d=json.loads(urllib.request.urlopen('http://127.0.0.1:8095/healthz', timeout=5).read()); assert d.get('ok') is True and d.get('hardware_mode') is True and d.get('unlocked') is False"
# 8099 is the supervised auto-grasp console. It may legitimately be absent before
# the unit is installed, so an offline station is [INFO]; only an ONLINE station
# that reports motion/unlocked fails. The early curl keeps the python assert from
# raising on a dead port (that is a skip, not a gate failure).
if curl -fsS --max-time 3 http://127.0.0.1:8099/healthz >/dev/null 2>&1; then
  check "8099 auto-grasp idle & locked (unlocked=false & motion_enabled=false)" python3 -c "import json, urllib.request; d=json.loads(urllib.request.urlopen('http://127.0.0.1:8099/healthz', timeout=3).read()); assert d.get('ok') is True and d.get('port') == 8099 and d.get('unlocked') is False and d.get('motion_enabled') is False, d"
else
  echo "[INFO] 8099 auto-grasp console offline (c26-auto-grasp.service not running); locked state not asserted"
fi
check_owner_count "OpenMV serial owned by <=1 process" '/dev/serial/by-id/usb-OpenMV_*' 1
check_owner_count "STM32 serial owned by 0 processes (actuators stay locked)" '/dev/serial/by-id/usb-1a86_*' 0
check_owner_count "ttyUSB0 unheld (0 processes)" /dev/ttyUSB0 0

# --- verified Eye-in-Hand calibration artifact (read-only truth) -------------------
check "eye-in-hand calibration artifact present" test -f "${HAND_EYE_RESULT}"
check "eye-in-hand calibration passed gate (median<=2.0 & max<=3.0 & passed=true)" python3 -c "import json; d=json.load(open('${HAND_EYE_RESULT}')); g=d['stationary_board_gate']; assert d.get('samples',0) >= 4 and g['passed'] is True and g['median_err_mm'] <= 2.0 and g['max_err_mm'] <= 3.0"
check "eye-in-hand calibration keeps ID 4 disabled & desk_z present" python3 -c "import json; d=json.load(open('${HAND_EYE_RESULT}')); ch=d['servo_calibration']['channels']; assert ch['4']['enabled'] is False and abs(float(d['stationary_board_gate']['mean_board_base_mm'][2])) > 1.0"

# --- accepted 4-DOF grasp ONNX artifact (read-only truth) -------------------------
check "grasp320 model s2_ff_target_4dof.onnx present" test -f "${GRASP_MODEL}"
check "grasp ONNX SHA256 matches accepted digest" python3 -c "import hashlib; h=hashlib.sha256(open('${GRASP_MODEL}','rb').read()).hexdigest(); assert h == '${GRASP_MODEL_SHA256}', h"
check "grasp ONNX verify.py + parity.npz present" bash -c "test -f '${GRASP_VERIFY}' && test -f '${GRASP_PARITY}'"
check "grasp ONNX contract: proprio[1,10]+target[1,5] -> target_joints[1,5]" python3 -c "import onnxruntime as ort; s=ort.InferenceSession('${GRASP_MODEL}', providers=['CPUExecutionProvider']); i={x.name:(tuple(x.shape),x.type) for x in s.get_inputs()}; o=[(x.name,tuple(x.shape)) for x in s.get_outputs()]; assert i == {'proprio':((1,10),'tensor(float)'),'target':((1,5),'tensor(float)')}, i; assert o == [('target_joints',(1,5))], o"
check "grasp ONNX offline verify.py parses and declares no device/actuator interface" python3 -c "import ast, pathlib; src=pathlib.Path('${GRASP_VERIFY}').read_text(encoding='utf-8'); ast.parse(src); assert 'hardware_interface' in src, 'missing hardware_interface declaration'; assert 'hardware_interface' in src and 'none (offline' in src, 'must declare no hardware interface'; assert 'import serial' not in src and 'import cv2' not in src, 'verify.py must not import device interfaces'"

# --- calibrated chassis config (field truth lives on the Pi, not in the repo) ------
# The repo template visual_servo_config.json stays calibrated=false on purpose. The
# 8099 console reads the calibrated copy; if the file is absent the console stays in
# dry-run, so a missing file is [INFO] and never a gate failure. A present file must
# be well-formed AND truly calibrated AND carry exactly +/-1 wheel signs, otherwise
# the sign truth is unproven and the chassis must not be driven.
CALIBRATED_CHASSIS_CONFIG="/home/zh3/c26_deploy/visual_servo_config_calibrated.json"
if [ -f "${CALIBRATED_CHASSIS_CONFIG}" ]; then
  check "calibrated chassis config valid (calibrated=true & signs vx/vy/omega in {1,-1})" python3 -c "import json; d=json.load(open('${CALIBRATED_CHASSIS_CONFIG}')); assert d.get('calibrated') is True, d.get('calibrated'); signs=d.get('signs') or {}; bad=[a for a in ('vx','vy','omega') if not (type(signs.get(a)) is int and signs[a] in (1,-1))]; assert not bad, (signs, bad)"
else
  echo "[INFO] calibrated chassis config absent: ${CALIBRATED_CHASSIS_CONFIG} (8099 stays dry-run; wheel signs not yet field-calibrated)"
fi

# --- deployed dry-run modules must import with the runtime python ------------------
check "mission orchestrator + hand-eye bridge importable (dry-run modules deployed)" bash -c "cd /home/zh3/c26_test_bench && PYTHONPATH=/home/zh3/c26_test_bench ${PY} -B -c 'import visual_servo_nav.mission_orchestrator, visual_servo_nav.hand_eye_bridge'"
check "cube yaw estimator + auto-grasp controller importable (Plan-3 modules deployed)" bash -c "cd /home/zh3/c26_test_bench && PYTHONPATH=/home/zh3/c26_test_bench ${PY} -B -c 'import visual_servo_nav.cube_yaw_estimator, visual_servo_nav.auto_grasp_controller'"

echo "=== Summary: PASS=$PASS FAIL=$FAIL ==="
[ "$FAIL" -eq 0 ]