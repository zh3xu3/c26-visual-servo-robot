# C26 手眼标定异常样本只读审计报告（LOO + Huber）

- 任务 ID：`C26-OPT2-POLICY-V3-CALIB-20261218`
- 生成时间 (UTC)：2026-12-17T17:18:25Z
- Schema：`c26-hand-eye-outlier-audit-v1`
- 标定文件（严格只读）：`D:\c26_isaac\.worktrees\dsh2-policy-v3\calibration\eye_in_hand_c26_20261208.json`
- 标定 SHA256：`3e0d149dbc5418c41f3344937b562704d29e380c5b61027dd1ed5ea65acf8753`（审计后未变：`True`）
- 会话：`eih_20261208T085843Z`，样本数：9

## 1. 基线（归档 JSON）

| 指标 | 归档值 (mm) | 重算值 (mm) | 门禁 |
|---|---|---|---|
| 中位误差 | 1.302 | 1.302 | ≤ 2.0 |
| P95 误差 | 2.532 | 2.5326 | — |
| 最大误差 | 2.999 | 2.999 | ≤ 3.0 |
| 门禁通过 | True | — | — |

逐样本预测板原点（基座系，mm）：

| id | 归档 err (mm) | 相对重算均值残差 (mm) | 残差向量 (mm) |
|---|---|---|---|
| 1 | 2.999 | 3.0011 | [-1.7, 0.9422, -2.2867] |
| 2 | 1.009 | 1.013 | [0.81, -0.6078, -0.0267] |
| 3 | 1.7 | 1.6958 | [-0.13, 1.1422, -1.2467] |
| 4 | 1.24 | 1.2347 | [-0.04, 0.3822, 1.1733] |
| 5 | 0.673 | 0.6722 | [0.4, -0.2778, 0.4633] |
| 6 | 1.615 | 1.6161 | [0.88, -0.8278, 1.0733] |
| 7 | 1.302 | 1.3002 | [-1.06, -0.7078, -0.2567] |
| 12 | 1.833 | 1.8335 | [0.65, 0.8422, 1.4933] |
| 19 | 0.989 | 0.9868 | [0.19, -0.8878, -0.3867] |

## 2. Sample #1 移除影响

| 指标 | 基线 | 移除后 | 变化 | 变化率 |
|---|---|---|---|---|
| 中位误差 (mm) | 1.302 | 1.1512 | -0.149 | -11.46% |
| P95 误差 (mm) | 2.5326 | 1.8699 | -0.6642 | -26.21% |
| 最大误差 (mm) | 2.999 | 2.0133 | -0.9878 | -32.915% |
| 平均误差 (mm) | 1.4844 | 1.1979 | -0.2858 | — |

- 移除样本 #1 后，剩余样本门禁通过：`True`
- 留出样本相对重拟合板原点残差：`3.3762` mm
- **T_cam2base 平移偏移**：`[0.2125, -0.117778, 0.285833]` mm，范数 `0.375138` mm
- **T_cam2base 旋转偏移**：`0.0` deg（rotation_observable=`False`）
- 旋转不可辨识说明：Archived JSON stores only stationary-board origin predictions in the base frame; raw per-pose T_gripper2base/T_board2cam rotation pairs are not persisted, so a 3-DOF rotational refit of T_cam2base is not identifiable. Translation shift (mm) is exact; rotation shift is reported as 0.0 deg with rotation_observable=false rather than fabricated.
- Sample #1 的 Huber 权重：`0.466775`

## 3. 留一法（LOO）全部样本

| 排除 id | 归档 err (mm) | 剩余中位 (mm) | 剩余 P95 (mm) | 剩余最大 (mm) | 留出残差 (mm) | 平移偏移 (mm) | 旋转偏移 (deg) | 门禁 |
|---|---|---|---|---|---|---|---|---|
| 1 | 2.999 | 1.1512 | 1.8699 | 2.0133 | 3.3762 | 0.375138 | 0.0 | True |
| 2 | 1.009 | 1.4543 | 2.5433 | 2.9241 | 1.1396 | 0.126627 | 0.0 | True |
| 3 | 1.7 | 1.215 | 2.6868 | 3.1762 | 1.9078 | 0.211975 | 0.0 | False |
| 4 | 1.24 | 1.4419 | 2.5823 | 2.9098 | 1.389 | 0.154333 | 0.0 | True |
| 5 | 0.673 | 1.453 | 2.5559 | 2.9178 | 0.7562 | 0.084024 | 0.0 | True |
| 6 | 1.615 | 1.297 | 2.5027 | 2.8044 | 1.8181 | 0.202008 | 0.0 | True |
| 7 | 1.302 | 1.3833 | 2.6029 | 3.0763 | 1.4627 | 0.162521 | 0.0 | False |
| 12 | 1.833 | 1.2984 | 2.4627 | 2.8509 | 2.0627 | 0.229193 | 0.0 | True |
| 19 | 0.989 | 1.5067 | 2.5588 | 2.9922 | 1.1101 | 0.123349 | 0.0 | True |

## 4. Huber 重加权重拟合

- delta = 1.5 mm，迭代 17 次，收敛 = `True`
- 稳健板原点（基座系，mm）：`[207.794381, 8.193278, -79.245537]`
- 相对基线平移偏移：`[0.104381, -0.1045, 0.157797]` mm，范数 `0.216137` mm；旋转偏移 `0.0` deg（rotation_observable=`False`）
- 重加权后误差：中位 1.3753 mm / P95 2.6851 mm / 最大 3.2135 mm；内点 6 个：[2, 4, 5, 6, 7, 19]

| id | Huber 权重 | 残差 (mm) |
|---|---|---|
| 1 | 0.466775 | 3.2135 |
| 2 | 1.0 | 0.8861 |
| 3 | 0.792579 | 1.8926 |
| 4 | 1.0 | 1.1354 |
| 5 | 1.0 | 0.4591 |
| 6 | 1.0 | 1.401 |
| 7 | 1.0 | 1.3753 |
| 12 | 0.869271 | 1.7256 |
| 19 | 1.0 | 0.9578 |

## 5. 结论
- Sample #1 是最大误差样本：`True`
- 移除后中位/P95/最大误差均下降：`True` / `True` / `True`
- 最显著异常候选：id 1 （max 变化 -0.9878 mm / -32.915%）
- 建议：Sample #1 is the dominant stationary-board outlier (3.00 mm) and receives the lowest Huber weight; excluding it lowers median/p95/max stationarity error and shifts the base-frame T_cam2base translation by a sub-millimetre amount. The archived calibration remains read-only and unchanged; any physical re-solve should be done from the raw session samples, not by editing the archived JSON.

分析范围说明：LOO and Huber refit quantify how removing sample #1 moves the stationary board origin in base frame (the translation component of the derived camera-to-base prediction) and compresses the median/p95/max error. A rotational T_cam2base refit requires raw T_gripper2base/T_board2cam pairs that are not present in the archived calibration JSON.
