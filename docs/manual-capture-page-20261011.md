# 新手动控制与配对采集页

用户要求找不到旧控制页时新建，随后确认STM32未接树莓派。当前入口 `http://100.97.4.90:8093/`；源图来自8092已旋转180度画面。既有采集服务均保留，没有打开额外相机串口。页面沿用深色中文现场控制台样式。

当前可以显示实时图像、选择场景标签并保存JPEG+JSON+manifest。保存位置 `/home/zh3/c26_calibration/manual_pairs_20261011`。运动默认禁用，通道/限位/当前位置为未知。实测HTTP保存成功，未连接时move请求被拒绝，照片为320x240。标签、指令与照片配对尚需人工等待停稳确认，`command_frame_pair_verified=false`；无编码器反馈，绝不把PWM命令当实际角度。

单步后端按现有固件的 `#IndexPpwmTtime!` 格式，只允许已确认的五个运动通道，排除夹爪/广播；每步最多10微秒、300ms、步间隔至少350ms；保存等待至少500ms；超范围、旧帧、串口写失败拒绝。停止使用STM32主机侧 `$DST!` 并禁用后续运动/清除估计位置。不能将发出停止等同于真实停车验收。网页心跳缺失2秒时尝试停止；网页停止不是唯一保护。尚未启用或验证真实硬件动作。

运动启用需要明确STM32端口（不能把当前雷达的1a86串口当控制板），由操作者确认的五路通道、各安全PWM、已知当前命令，以及停止流程。不得使用缺省1500、500–2500全范围、广播复位或自动夹爪。用户新提供资料前不创建占位可执行配置。

Pi新增文件 `/home/zh3/c26_deploy/manual_capture_server_20261011.py` 与 `manual_capture_page_20261011.html`，文件传输后SHA核对。当前启动参数没有 `--enable-motion`、`--profile`、`--arm-port`。

```bash
/home/zh3/c26_deploy/.venv/bin/python -u /home/zh3/c26_deploy/manual_capture_server_20261011.py --html /home/zh3/c26_deploy/manual_capture_page_20261011.html --output-dir /home/zh3/c26_calibration/manual_pairs_20261011 --port 8093
```

九项专用测试验证默认未知、单通道格式、禁用/夹爪/越界/过大步长/旧帧拒绝、停止后锁定、保存字段与串口失败清除估计。视觉展示由真实HTTP页面/帧接口提供；未进行浏览器自动点击或实机验收。没有上传固件、烧录、关节移动或旧进程终止。
