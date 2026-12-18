# 连续采集实现与实测

入口 http://100.97.4.90:8097/ 。沿用转正画面与视觉提示，新增会话条件、新建会话、每段时长、采集频率、开始与停止、已存张数和错误提示。旧8096保留。当前无串口、运动禁用。

## 操作

1. 填写真实光照、背景、安装状态，点“新建采集会话”；不要沿用“功能验证-非训练数据”的测试会话。
2. 选红/蓝和人工场景标签；移动过程选“过渡”，空场景/只有手选择对应标签。
3. 默认10秒、每秒2张，点“开始一段采集”。可以提前停止，结束后可在同一条件/会话下录下一段。
4. 换光照、背景或重新布置后，新建会话。同一段相邻帧用于训练/测试时必须保持同组。新的会话ID不自动证明条件独立。

这是JPEG连续序列，不是已编码的视频。保存频率为目标值，网络慢时不会补写重复请求以追赶；实际时间写入每帧。相同JPEG哈希会标记并累计，不宣称每张内容都有变化。网页关闭后服务器继续至时长上限，提前结束需点击停止。

每段上限60秒，间隔0.1–5秒；页面提供1/2/5张每秒和10/20/60秒。采集期间禁止改会话或重复开始，页面固定颜色与标签。标签是整段场景说明，`annotation_verified=false`，不能作逐帧标准答案。运动启用时拒绝开始连续视觉采集。

## 数据

Pi：`/home/zh3/c26_calibration/continuous_capture_20261011/sessions/<session_id>/<clip_id>/`。

- 会话目录session.json：条件说明、UTC时间、图像尺寸、旋转方向、独立性未确认。
- 每段clip.json：目标频率/时长、实际计数、开始/结束、完成或停止原因、错误。
- 每帧JPEG+JSON、manifest.jsonl：原始图像哈希、序号、UTC/经过时间、帧龄、会话/片段ID、标签、重复标记、命令/反馈来源。

JPEG均直接保存8092已转正源，不保存网页绘制的框，不再旋转。陈旧/非法JPEG拒绝保存，源错误结束当前段，保留先前已存数据；恢复相机后人工重新开始。正常停止等待采集线程结束；若源响应很慢，最多等待8秒，active仍为true时不可开始下一段。异常进程退出/断电可能留下active=true的clip.json，不能把这种片段当正常完成；后续数据审计需核对manifest与文件。

## 验证证据

8项新测试先失败（连续采集模块缺失），实现后通过。覆盖自动结束、停止后计数不再增长、源失败保留前帧、过期帧拒绝、会话/片段互斥和参数边界。原有功能与新功能相关33项通过；完整选定回归259 passed，18.08秒，exit0：

```text
python -B -m pytest -q visual_alignment/tests deployment/test_doctor.py stm32_flash/test_firmware_safety.py stm32_flash/test_motor_watchdog.py
```

Pi实际HTTP验证：2秒/每秒5张保存10张并自动结束；第二段10秒设置、提前手动停止保存5张，之后计数不变。15张JPEG哈希、序号、会话、待审核、尺寸320×240、旋转标记均核对，抽看首末图像。源为实际相机；未移动机械臂。测试数据条件和标签均明确非训练。

故障路径在Pi另做隔离验证：先取实际相机1帧，再把下一次源请求故意指向拒绝连接的本机HTTP端口；结果capture_error、保留1帧。没有拔线、关闭相机或终止实际服务；这不是物理掉线试验。本地另有过期帧注入测试。

证据在 `D:/c26_isaac/arm_runs/visual_alignment/20261011_continuous_capture_verification/`：report.json、fault-check.json、各段图像/元数据、contact-sheet.jpg。部署页面脚本node --check exit0；浏览器按钮视觉交互未自动化验收。API开始/停止已实测，当前服务未在采集。

## 部署

目录 `/home/zh3/c26_deploy/continuous_capture_20261011/`，含visual_alignment namespace包中的manual_capture_server.py、color_baseline.py、continuous_capture.py，及index.html。从该目录执行：

```sh
/home/zh3/c26_deploy/.venv/bin/python -B -m visual_alignment.manual_capture_server --camera-source http://127.0.0.1:8092 --output-dir /home/zh3/c26_calibration/continuous_capture_20261011 --html /home/zh3/c26_deploy/continuous_capture_20261011/index.html --port 8097
```

已nohup运行，日志server.log；未启用运动参数，未停止旧服务。主会话沿用用户隔离实现授权，路由Luna0/Sol0、usage token unknown。尚未训练模型；下一步是用户的正式多条件采集与标注审核。
