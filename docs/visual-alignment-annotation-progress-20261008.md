# 视觉对准标注与离线评估进度

更新时间：2026-10-08T05:05Z。对应主计划：`D:/c26_isaac/docs/visual-alignment-manual-gripper-plan.md`。

## 本次交付

- 在 `visual_alignment/annotations.py` 增加严格 JSONL 标注读取：固定 320×240 图像；8 个角点与 8 个可见性标签逐点一致；坐标必须有限且位于图像范围；目标状态限于 `present`、`absent`、`ambiguous`。不存在或有歧义的目标不提供角点监督。
- 图像路径必须相对标注文件且解析后留在录制根目录；拒绝路径穿越、符号链接逃逸、重复 JSON 字段、重复 `(session_id, frame_id)`、缺失/不可解码/尺寸错误图像及额外字段。
- `split_by_session` 要求操作者提供完整、互斥的 train/validation/test 会话映射，避免相邻帧或同会话同时进入训练与测试。
- `evaluate_replay` 要求预测结果与标注帧集合精确一致，汇总 present 样本接受率、absent/ambiguous 误接受数、可见角点 precision/recall、像素 MAE 与 nearest-rank p95。缺失角点通过 recall 单独反映，不会从坐标误差分母中伪装成准确。
- 该模块是数据契约与评估器，不含关键点网络、训练代码、自动标注或硬件传输。

## 验证

先运行新增测试观察到 9 项因 API 不存在按预期失败；补充重复字段和错误预测类型回归后，分别观察到未拒绝/异常泄漏；修复后新增 11 项通过。当前完整视觉对准套件新鲜结果为 108 passed，exit 0。

实际验收 argv：

```json
["C:/Users/zzw/AppData/Local/Programs/Python/Python311/python.exe","-B","-m","pytest","-q","visual_alignment/tests/test_annotations.py","visual_alignment/tests/test_geometry.py","visual_alignment/tests/test_observations.py","visual_alignment/tests/test_safety.py","visual_alignment/tests/test_replay.py","--tb=short"]
```

## 尚未通过的计划门槛

本地仍没有经核验的目标长方体三会话实拍与人工关键点标注；本轮所有测试图均为临时合成夹具，不是训练/验证数据。没有模型训练、像素/毫米精度结论、仿真闭环、ONNX/Pi 或现场动作验收。阶段 A 的真实五路通道/限位、物品尺寸/纹理、夹爪间隙、相机一致性和五次独立示教仍待现场资料。不得用本地夹具或旧抓放数据填补这些门槛。

下一步：取得目标一致的三会话录制帧与人工标签后，冻结会话划分，运行此离线回放评估；在这之前不训练占位模型，也不接串口。
