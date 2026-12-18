# C26 离线检测、回放与候选打包交接

用户明确暂不使用Pi，授权先完成所有能做的离线整合。本轮没有重新连接Pi或操作硬件。

## 实现

- detection_filter.py：根据预测类别检查框内最大连通颜色区域，至少50像素、宽高各8像素、占框2%；无证据预测拒绝，输出未知而不是无条件采用网络预测。前批记录诊断四个多余框支持为0或≤0.5%，真实目标最小约8.7%。颜色检查是补充证据，不是可靠抓取判定。
- onnx_detection.py：CPUExecutionProvider、2线程；SHA确认、固定形状验证、RGB/255和上下各40像素114填充；1×6×2100输出解码、同类NMS与原图坐标还原；预测再送颜色支持过滤。没有Torch/Ultralytics、相机、HTTP、串口或动作依赖。支持frame与replay CLI。
- detection_package.py：只复制必要模块、模型、配置、启动脚本、依赖说明和6旧样例，生成相对路径manifest及zip；SHA完整性验证，路径越界和重复条目拒绝，既有输出不覆盖。manifest不是可信签名或动作授权。

## 新鲜验证

颜色过滤9项测试先失败后通过（上次中断前已执行），本轮新增ONNX8项、打包4项同样先失败后通过。相关21项通过；完整套件290 passed，18.91秒，exit0：

```text
python -B -m pytest -q visual_alignment/tests deployment/test_doctor.py stm32_flash/test_firmware_safety.py stm32_flash/test_motor_watchdog.py
```

实际运行全部100张原始图，不是合成推理演示：已确认训练来源27目标/4无目标，草稿验证来源27目标/20手，目标54/54同颜色且IoU≥.5，负例24/24无接受预测；22不明确帧只展示，不计入精度。全部来自旧开发数据，不是独立泛化验收。

本机CPU热态预处理+推理+NMS+颜色门中位10.5ms/P95 12.1ms；加载64.9ms。排除读图、网络、显示时间。包独立解压后验18文件，6样例回放结果与主流程逐项相同，确认从解压目录加载模块，Pi sh启动包装器bash -n exit0。6真实样例与同样320方形输入的PyTorch对照原始框数/类别一致、IoU>.999、分数差<1e-4。

固定320方形输入与旧Ultralytics矩形输入可能产生不同原始误报；本轮重新回放有ID3/11/14手部原始误报，颜色门均拒绝，未把两种预处理混作同一预测。

## 产物与运行

结果目录：`D:/c26_isaac/arm_runs/visual_alignment/20261013_offline_detection/`。REPORT.md、portable.zip、portable/README.md、replay/report.json/evaluation.json/preview-*.jpg、verification.json、torch-onnx-pipeline-parity.json、completion.json。best.onnx权重未变化，SHA aa5793d39be2c5b68eaeee71ca02ea8c35627593f462491299ab18c7d252c36d。

源码回放命令：

```text
python -B -m visual_alignment.onnx_detection replay --config D:/c26_isaac/arm_runs/visual_alignment/20261011_detection_trial/offline-runtime.json --dataset D:/c26_isaac/arm_runs/visual_alignment/20261011_dataset_v1/reviewed-annotations.json --output D:/c26_isaac/arm_runs/visual_alignment/20261013_offline_detection/replay
```

上述输出已存在，复跑需改新输出路径。打包命令：

```text
python -B -m visual_alignment.detection_package build --model D:/c26_isaac/arm_runs/visual_alignment/20261011_detection_trial/runs/trial_40epochs/weights/best.onnx --output D:/c26_isaac/arm_runs/visual_alignment/20261013_offline_detection/portable --dataset D:/c26_isaac/arm_runs/visual_alignment/20261011_dataset_v1/reviewed-annotations.json
```

Pi恢复后从复制/解压的包目录先verify，再执行run_on_pi.sh的样例replay或frame；详见包README。依赖兼容范围列于runtime-requirements.txt，本机测试NumPy1.26.4/Pillow12.2.0/OpenCV4.11.0/ONNX Runtime1.20.1。Linux/ARM64环境和实时源尚未运行，包不自动安装依赖或替换网页。

## 待实机条件恢复

1. Pi运行与端到端延迟，新的目标/手/空景连续观测和独立测试。
2. 同色干扰、反光、低照度、遮挡场景验证；若不能稳定识别则未知/停止位置判断。
3. 再决定旁路实时网页，保持运动禁用；关节身份/安全范围/停止与响应未验收前不进入自动动作。

用户暂不需任何动作。主会话隔离实现授权继续适用；Luna0/Sol0、usage输入/输出unknown，未上传到第三方、未合并主目录。
