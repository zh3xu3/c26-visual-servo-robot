# C26 Track Opt2 · 4 轴抓取策略 v3（零手动 ΔX 补偿 + 物理 tip_x_bias）离线验收报告

- **任务 ID**：`C26-OPT2-POLICY-V3-CALIB-20261218`
- **Workspace**：`D:\c26_isaac\.worktrees\dsh2-policy-v3`（分支 `c26/opt2-policy-v3`，基线 `4642e0f610bb9007dc5223d09e3b9583f3c66ee0`）
- **交付目录**：`D:\c26_isaac\.validation\visual-servo-nav-dsh-20261122\arm-4dof-grasp-v3-20261218\`
- **结论**：**PASS**（离线；未做硬件验收，`hardware_qualified=false`；未 SSH 树莓派、未打开串口）
- **未执行**：`git commit` / `git push` / 修改任何只读标定 JSON 或 v1/v2 既有产物。

## 1. 交付物

| 文件 | 说明 |
|---|---|
| `s2_ff_target_4dof_v3.onnx` | 定 batch 1 ONNX（opset 17），输入 `proprio(1,10)` + `target(1,7)`，输出 `target_joints(1,5)`，index 4 恒 0.0 |
| `parity.npz` | 128 条固定输入 + PyTorch golden（覆盖 0/+25/+35 mm X 偏置、3 档轴向偏置、3 个 stage） |
| `verify.py` | 自包含只读校验器（SHA256 / 张量契约 / 非法输入 / parity / 安全 / 延迟） |
| `model-card.json` | IO 契约、归一化、物理模型、训练指标、来源、限制 |
| `SHA256SUMS.json` | 5 个产物 SHA256 清单 |
| `eval_report.json` | v3 官方 100 目标 × 3 偏置门禁 + v1/v2/v3 同协议对比 |
| `hand_eye_outlier_audit.json` / `.md` | 严格只读手眼标定 LOO + Huber 异常样本审计 |
| `eval/verify-local.json`、`logs/*` | 本机验证与训练/导出/评测证据 |
| `checkpoints/best.pt`、`train-report.json`、`train-log.jsonl` | 训练产物（best tag `snap-130`） |

主要 SHA256：
- `s2_ff_target_4dof_v3.onnx` = `18d4babb22d671d50d37965e688682e0efa770ab96b54637bfe099e88eafa938`
- `parity.npz` = `d45c0df22f086124150bb8619138178397fe301e17756b7814e86d558d965f08`
- `verify.py` = `ba9bc6a8216f646cdb71d858b3a1b7424d34996061b501b8d57da320fc47a300`

## 2. v3 契约与物理模型

```
proprio float32 [1,10] : 5 关节角(rad, index4=0) + 5 关节速度(rad/s)
target  float32 [1,7]  : [x_m, y_m, z_m, is_pregrasp, is_grasp,
                          tip_axial_offset_m, tip_x_bias_m]
target_joints [1,5]    : 绝对关节目标(rad)，index 4 ≡ 0.0
```

- `tip_x_bias_m ∈ [-0.01, +0.04] m`（-10..+40 mm），官方门禁 0 / +25 / +35 mm。
- 符号约定（与 8099 台架 `前后补偿 ΔX` 一致）：
  `physical_tip = FK(q) + tip_axial_offset*z_axis(q) - tip_x_bias*[1,0,0]`，
  等价于 IK 目标 `target + [tip_x_bias, 0, 0]`；因此 `tip_x_bias=+25 mm` 与旧手动 `ΔX=+25 mm` 命令同一个名义 FK 点，现场无需 UI 手动补偿。
- stage flags 顺序 `[is_pregrasp, is_grasp]`：grasp(z≤-55mm)=[0,1]，pregrasp(-55<z≤-15)=[1,0]，approach=[0,0]。
- 180° 垂直优先、轴向偏置 `[-25,+10] mm`、ID 4 永久 0、活跃轴 PWM 恒在 [900,2100]。

## 3. 训练与官方离线门禁

训练：RTX 4070 SUPER / torch 2.11.0+cu128，386,272 样本，405,764 参数，`snap-130`（耗时 889 s）。
官方 100 目标 × 3 偏置（0/+25/+35 mm）= 300 样本，seed 20261218：

| 模式 | 中位 (mm) | P95 (mm) | 最大 (mm) | 软限位违例 | ID4 非零 | 门禁 |
|---|---|---|---|---|---|---|
| analytic（官方） | **0.2601** | **0.4770** | **0.7732** | 0 | 0 | PASS |
| zeroed（官方反泄漏） | **0.2704** | **0.4868** | **0.6280** | 0 | 0 | PASS |
| jittered（参考） | 0.2640 | 0.5038 | 0.7732 | 0 | 0 | info |
| randomised（参考） | 1.9642 | 2.8834 | 3.5896 | 0 | 0 | info |

阈值：中位 ≤0.5 / P95 ≤1.0 / max ≤2.0，软限位违例=0，ID4 非零=0。解析专家量化地板 P95=0.4724 mm。

### v1 vs v2 vs v3（同一 100 目标 × 3 偏置；v1/v2 使用旧手动 ΔX=+bias，v3 使用 `tip_x_bias_m` 零手动偏置）

| 模型 | 模式 | 中位 (mm) | P95 (mm) | 最大 (mm) | 门禁 |
|---|---|---|---|---|---|
| v1 | analytic | 0.8365 | 2.8349 | 4.9709 | FAIL |
| v2 | analytic | 0.2713 | 0.9235 | 4.5155 | FAIL |
| **v3** | **analytic** | **0.2601** | **0.4770** | **0.7732** | **PASS** |
| **v3** | **zeroed** | **0.2704** | **0.4868** | **0.6280** | **PASS** |

## 4. ONNX 交付自校验

- PyTorch ↔ ORT parity：128 样本 `max_abs_diff = 5.96e-07 < 1e-4` PASS；输入自洽 `1.49e-08` PASS。
- 安全：ID4 恒 0.0、joint/PWM 越限=0；PWM 范围 [902, 2090]。
- 非法输入拦截：8/8 拒绝（NaN/远目标/超域/轴向/偏置/stage 非二值/Inf proprio/NaN proprio）。
- 单样本延迟：p50 0.294 ms / P95 1.410 ms / max 3.132 ms < 5 ms；`verify.py passed=True`，exit 0。

## 5. HandEyeGraspBridge 接线

- `GRASP_SOLVERS = ('analytic_ik', 'onnx_4dof', 'onnx_4dof_v2', 'onnx_4dof_v3')`，v1/v2 原有分支、键与行为保持不变。
- `Onnx4DofV3PolicySolver`：SHA256 固定 `18d4babb...f938`，缺失/篡改/摘要不符/契约不符/NaN/越界/stage 非二值/ID4 非零/PWM 越限全部 fail-closed；`validate_output` 纯函数可测。
- `tip_x_bias_mm` 解析优先级：显式 kwarg > `servo_calibration.json` `gripper.tip_x_bias_mm` > 持久化 gripper 块默认 25.0 mm > 缺失/无块 0.0 mm；非法值 fail-closed。
- `plan_4axis_grasp` 与 `compare_solvers` 支持 `solver='onnx_4dof_v3'`、`tip_x_bias_mm`，新增 `onnx_v3` 对比块与 `agreement` v3 字段，旧 `onnx`/`onnx_v2` 字段不变。
- 显式 `allow_fallback=True` 时 v3 失败回退 analytic 并按 +bias 平移名义目标；默认仍 fail-closed。

## 6. 手眼标定只读异常审计

`calibration/analyze_hand_eye_outliers.py` 严格只读 `calibration/eye_in_hand_c26_20261208.json`（审计后 SHA256 与 mtime 不变；文件 SHA256 `3e0d149dbc5418c41f3344937b562704d29e380c5b61027dd1ed5ea65acf8753`）。

| 指标 | 基线（9 样本） | 移除 Sample #1（8 样本） | 变化 |
|---|---|---|---|
| 中位误差 (mm) | 1.3020 | 1.1512 | -0.1490 (-11.46%) |
| P95 误差 (mm) | 2.5326 | 1.8699 | -0.6642 (-26.21%) |
| 最大误差 (mm) | 2.9990 | 2.0133 | -0.9878 (-32.92%) |

- Sample #1 为最大误差样本，也是 LOO 中移除后剩余 max 最低的异常候选。
- `T_cam2base` 平移偏移（基座系板原点）：`[+0.2125, -0.1178, +0.2858] mm`，范数 **0.3751 mm**。
- Huber 重加权（delta=1.5 mm）：Sample #1 权重 **0.4668**（最低），稳健板原点偏移范数 0.216 mm。
- 旋转偏移：归档 JSON 只含板原点预测，无原始 `T_gripper2base`/`T_board2cam` 旋转对，旋转不可辨识；报告显式记录 `rotation_deg=0.0` 且 `rotation_observable=false`，不虚构角度。

## 7. 验证命令

```text
python -B -m pytest -q -p no:cacheprovider visual_servo_nav/tests/test_hand_eye_bridge.py calibration/test_analyze_hand_eye_outliers.py
→ exit 0, 51 passed in 3.04s

cd <delivery>; python -B verify.py --json eval/verify-local.json
→ exit 0, passed=True
```

## 8. 已知限制 / 风险

1. 未做真机、树莓派、串口或硬件运动验收；所有结论为离线数值/单元测试结论。
2. 归档手眼 JSON 无原始逐姿态旋转对，所以审计的 `T_cam2base` 旋转偏移不可辨识（显式为 0.0 并标注），仅平移偏移可精确量化。
3. `GRASP_SOLVERS` 扩展为 4 项属于预期 API 扩展（`test_hand_eye_bridge.py` 已同步）；仓库其它模块中硬编码旧 3 项列表的既有断言（如 `calibration/test_arm_hand_eye_web.py:768`，不在本任务允许修改范围内）会报旧列表不匹配，需由拥有该文件的并行轨道同步。
4. 全量 `visual_servo_nav/tests` 中 `deploy/pi/verify-cold-boot.sh` 的 CRLF 失败为基线工作树既有问题（`git ls-files --eol` 显示 `i/lf w/crlf`），未修改该禁止路径文件。
