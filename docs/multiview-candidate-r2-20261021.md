# 多视图漏检修复候选 r2（2026-10-21）

## 修改及原因

新增 `visual_alignment/multiview_detection.py`，原模型、原始单视图接口和Pi运行配置均未替换。默认保持原图检测，补中心上方及右上方两个固定放大视图；每一视图仍用冻结模型和0.25置信阈值。

历史0.7 IoU合并对跨视图局部框去重不足，26图出现同色多框。新合并优先保留完整视野检测，补充候选仅在没有同色框覆盖其较小面积的50%时加入；较高裁剪置信度不会覆盖原图定位框。先在原图重新检查颜色，再合并，避免无色候选抑制有效候选。

原补充2倍视图x=80—240对右侧目标覆盖不足。新增失败测试后换成x=160—320，模型在双块组第6/15张恢复红候选，分数分别约0.870/0.358。所有裁剪框先映射回320×240原图坐标，绘图及颜色检查均使用原图；不把局部坐标交给控制链。

## 新鲜验证

- 首轮8项功能测试全部因模块缺失失败；增加右侧覆盖测试后该测试先失败。实现后对应9项测试通过。
- Windows新增及原ONNX/颜色过滤相关测试26 passed / exit0；Pi原生新增9 passed / exit0。
- 实际208图全部回放：红组40/40、额外红图6/6、蓝组40/40、双块40/40检出所期望颜色；空景/手40张及2张旧空景均无框。
- 208图同色多框计数0，原单视图检出的颜色无退化。这里“同色多框”是本次每色最多一个目标场景的诊断，不是通用多目标精度指标。
- 遮挡40张输出：无8、红14、双色13、蓝5。可见性未逐图人工标框，不把这些输出计作成功或漏检真值。
- 本机候选推理P50 32.74ms/P95 36.09ms；Pi独立进程30张录制图片基准P50 179.52ms/P95 207.60ms；对照单视图P50 53.79ms/P95 65.75ms。
- 同时30次读取既有在线服务均fresh，其接收帧龄P95 0.201秒。此帧龄属于旧单视图在线服务，不是候选完整相机链路；候选曝光到显示延迟未测。
- Pi基准进程最大RSS128576KiB（包含pytest和模型）；非稳态内存验收。基准前后服务PID不变：observer53082、backend32915，没有重启服务。

模型SHA仍为`aa5793d39be2c5b68eaeee71ca02ea8c35627593f462491299ab18c7d252c36d`。Pi候选源码SHA`016ec099fe8bcc80be9288ef3a7bf5a5f71214191827f6980cf2b6db3aef4222`。

## 证据及复现

- Windows证据：`.validation/capture-200-review-20261021/multiview-r2/` 下 `summary.json`、`records.json`、联系表、`pi-native-benchmark.json`。
- 早期失败保留于 `multiview-r1/`，未覆盖原诊断。
- Pi隔离候选目录：`/home/zh3/c26_deploy/multiview-candidate-r2-20261021`，含源码、9项测试及`native-benchmark.json`。
- 单元验收：`python -B -m pytest -q visual_alignment/tests/test_multiview_detection.py visual_alignment/tests/test_onnx_detection.py visual_alignment/tests/test_detection_filter.py`。
- 208图回放：`.validation/replay_multiview_r1.py`（当前输出r2目录，不覆盖旧结果）；原生基准：`.validation/benchmark_pi_multiview_r2.py`（独立进程，不改在线服务）。这些证据脚本使用独占新目录，不能重复运行覆盖产物。

## 尚未完成

本候选没有人工框IoU误差验收、独立新会话精度、候选完整HTTP相机链路及长时间运行验证；固定区域来自本批开发数据，有场地偏差。同色物体严重重叠时合并可能混淆实例，需要多目标数据另验。候选保持 `grasp_ready=null`、`hardware_io=false`，不是可自动夹取资格。

下一步先接入独立只观察候选入口与端到端同帧测试，再进行新摆放验证。切换服务需按实际涉及的服务范围确认；先前许可仅限一次observer重启，不能延用为重启backend。独立审查仍待补。按用户既有授权由主会话实现，新Luna/Sol调用0，主会话usage unknown。无训练、烧录、运动、推送、合并或删除。
