# C26 v16-r2 树莓派原生验证与现场接续

日期2026-10-27。用户已开机并授权继续；本轮实际SSH登录zh3-desktop，aarch64 / Python3.12.3。没有打开真实串口、发送ARM/舵机/底盘指令、重启服务或启用运动。

## 已完成

- 在独立目录部署候选，保留旧v12服务、v16-r1及全部失败产物。
- v16-r1实际ARM64 CPU验收38命令通过；新增功能46测试通过。追加区域观察测试6失败，根因为包内缺少已有deployment/pi_zone_observer.py，并非已证明OpenCV不兼容。
- 本机先新增“包必须含区域观察器且清单不能漏项”测试，观察RED，再将既有模块加入交付器EXTRA；没有修改检测算法或阈值。
- v16-r2定向本机回归55通过；Windows、WSL Linux、真实Pi三平台使用同一ZIP，各38条实际CPU命令通过，81个声明文件完整性一致。包含ONNX预检、6张历史开发图推理、红蓝内存任务及故障；不算独立视觉精度。
- Pi原生定向测试52通过，包含当前接口/配置/模拟页及红蓝区域标记、错误/重复标记、过期帧拒绝；区域图像为合成测试，不等于现场区域或放置验收。
- Pi全局OpenCV5.0超出候选声明的<5范围；在新目录创建system-site-packages虚拟环境，单独安装opencv-python-headless4.14.0.94。实际cv2加载4.14.0，文件位于该venv；系统Python仍是5.0.0，未全局降级。numpy2.5.3、ONNXRuntime1.29.0、Pillow10.2.0符合当前包声明范围。该venv仍共享系统其他依赖，不称完全冻结环境。

## 位置与使用

Pi根目录：`/home/zh3/c26_deploy/validation/v16-20261027-r2`。

- 候选目录：`arm64/package`。
- Python：`venv/bin/python`，实际运行应使用此解释器，不能误用系统Python。
- 包内任务页面仍是模拟设备模式；旧8100/8101/8102观察服务保持inactive，MainPID均0，未自动启动。
- 新ZIP：`.validation/pi-field-20261027-r1/c26-offline-v16-r2.zip`。
- SHA256：`deec893215f05873bd616e9d5194c29c94ae0b109c1f73c2db45a8c3c7ac7055`。

新鲜资格边界见`.validation/pi-field-20261027-r1/arm64-cpu-qualification-r2.json`。包内构建时readiness及通用验收器的ARM64固定false字段保留，不能偷偷改旧快照；新sidecar仅授予实际运行过的ARM64 CPU流程验证，不授予实时相机、设备或运动资格。

## 当前现场缺口

最后只读枚举仍只看到`usb-1a86_USB_Serial-if00-port0`，未发现原OpenMV USB身份。通用USB串口名称不够证明当前设备身份，不盲开。

等待用户确认是否在小车旁边，以及电机/舵机动力是否关闭；等待接入相机。之后才继续当前画面、安装标定、设备身份与停止、固定底盘抓放和导航携物。此前无动力协议通过不代替本次连接和动力状态确认。

此轮没有恢复已暂停的画面消失排查；只有相机接通后才验证实时观察。没有烧录、上传第三方、推送、合并、删除或kill进程。

## 证据与限制

证据目录`.validation/pi-field-20261027-r1/`：inventory.json、environment.json、stage-validation.json、native-tests.json保留初版和缺项失败；venv-*.json、arm64-cli-r2.json、native-tests-r2.json/xml、arm64-acceptance-r2.json、windows-r2/acceptance.json、linux-r2/acceptance.json、final-inventory.json及资格sidecar保存新版实际命令、退出码、依赖及服务状态。

完整1099回归属于上一提交0e9c083，不将其冒充本次新完整回归；本次打包最小修改通过上述55定向及三平台实际检查。物理源码未改，不启动GPU仿真。独立审查此前超时且未恢复，本次仍待审。路由doctor配置CLI不存在，沿用主会话授权，Luna/Sol编码0次，token unknown。
