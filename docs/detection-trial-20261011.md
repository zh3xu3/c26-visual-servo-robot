# 红蓝木块首轮检测训练

已执行，不是计划。数据及完整结果：`D:/c26_isaac/arm_runs/visual_alignment/20261011_detection_trial/REPORT.md`。

新增 `visual_alignment/detection_training.py` 将人工确认的框标签导出为 YOLO 数据：校验哈希、图像尺寸/方向、框范围、来源路径、同会话/条件分组与跨组相同图像；训练只接受已确认标签，暗光草稿验证需显式选项。22张不确定排除，不编造角点或位姿。原图不覆盖。

实际导出命令：

```text
python -B -m visual_alignment.detection_training --dataset D:/c26_isaac/arm_runs/visual_alignment/20261011_dataset_v1 --output D:/c26_isaac/arm_runs/visual_alignment/20261011_detection_trial/yolo_dataset --allow-draft-validation
```

目标检测库是本机已安装 Ultralytics 8.4.46，PyTorch2.11.0+cu128，单卡4070SUPER。公开YOLO11n预训练权重下载到试验assets目录，SHA记录在initial-weight-sha256.txt。该次隔离YOLO_CONFIG_DIR关闭hub/sync及第三方训练回调；未上传图片或私有源码。

实际训练参数保存在training-config.json：40 epochs、batch4、imgsz320、device0、seed26、workers0、AdamW lr0=.001、amp=false、mosaic/mixup=0，轻量几何与颜色增强。31张已确认亮光图训练，47张暗光AI草稿验证并选best，训练56.38秒、exit0。best.pt/last.pt、results.csv、train.log完整保留。

固定conf0.25、匹配IoU0.5逐帧评价：27/27对应目标定位匹配，20手部负例有2张误报，4个多余预测；误报见false-positive-preview.jpg，主要是手影和夹爪暗区。颜色基线对应候选25/27，手部无前景误报（不等价于完整框IoU）。mAP50≈.9917、mAP50–95≈.8105只能作同场地草稿上的探索结果；不是新独立测试。不能据此称100%准确或部署完成。

ONNX导出opset17、固定batch1/input320，输出1×6×2100，onnx.checker通过；零输入+3张实际记录图与PyTorch allclose(rtol=.001,atol=.001)通过。真实帧框输出最大差<.001、分数约1.2e-6以内。还需letterbox/NMS/反变换，未验证Pi模型延迟，也未更换8097网页或启用运动。

适配器10项测试先失败后通过。完整新鲜验证269 passed，21.66秒，exit0：

```text
python -B -m pytest -q visual_alignment/tests deployment/test_doctor.py stm32_flash/test_firmware_safety.py stm32_flash/test_motor_watchdog.py
```

后续优先处理困难负例。现有手部在验证组，加入训练将使这一组失去验证资格，必须明确重划且用新未调参来源作最终测试。无需立刻换场景/支架/接STM32。本轮止于有真实训练和误报证据的候选；未追求多轮堆训练掩盖数据问题。

依据用户先前主会话隔离实现/测试授权执行；Luna0/Sol0，路由usage输入/输出unknown。参考官方接口：https://docs.ultralytics.com/models/yolo11/ 、 https://docs.ultralytics.com/modes/train/ 。
