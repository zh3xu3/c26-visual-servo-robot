# C26 当前无动力通信准备结果

2026-10-27。用户本轮确认在小车旁边，电机及舵机动力均关闭，暂时没有相机，要求先做软件与通信准备。

## 当前实测

- USB路径与历史主控记录一致：`/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0`，解析为`/dev/ttyUSB0`，VID/PID 1a86:7523；无USB唯一序列号，不能把转换器身份当成芯片唯一身份。
- 打开前使用有权限的fuser核查占用，无持有进程；使用独占串口、115200波特率，打开前设置DTR/RTS请求值为false。请求值不是对物理电平无毛刺的测量。
- 实际只发送`$C26STATUS!`、`$DST!`、`$SMART_STOP!`、`$TZ!`。共8次交互，全部返回`@C26:LOCKED:1!`，初始及最终均LOCKED，启动接收为空，串口已关闭。
- 未发送`$C26ARM!`、轮速、舵机定位、DJR或全舵机居中；没有烧录、启动旧控制程序、重启观察服务或启用动力。
- Pi原生11项共享链路测试通过，使用内存串口及AST提取的旧入口类，不执行模块启动代码；启用设备打开审计拦截。覆盖速度单位、超时锁存、重连清空、舵机命令目标与反馈边界、两个底盘入口及隐式居中回归。

## 已准备的现场资料

Pi目录：`/home/zh3/c26_deploy/validation/v16-20261027-r2/field-preparation-20261027`。

- `connection-status.json`：当前连接观察记录，运动禁用；几何、安装标识、标定及通道等未测项保留未知。
- `installation.json`：空安装模板，经检查无法授权动作；未擅自填入旧实验参数或默认舵机中位。
- `communication-proof.json`：实际8次交互及11项内存测试命令、退出码和来源。
- `NEXT-STEPS.md`：补相机、监督通道/限位与动力停止、当前安装标定、固定底盘抓放，再导航携物的顺序。

本机证据位于`.validation/pi-field-20261027-r1/`：`serial-identity-guard.json`、`status-only-result.json`、`status-only-command.json`、`communication-memory-tests.json`、`comm-tests.xml`、`communication-handover/`与`communication-completion.json`。准备文件均上传到用户自己的Pi独立目录并读回SHA验证。

## 尚不能算通过的部分

当前响应证明所接设备提供预期安全状态协议，不证明整片固件哈希与已构建HEX完全相同；本轮没有ARM握手，也未重新授予真实看门狗时序资格。三种停止命令的锁存回执不证明动力下的实际停止、关节到位或抓稳。

暂不需要重新烧录。缺相机时不能完成视觉/毫米标定、真实抓稳与放置复检。当前关节通道、方向、限位及真实底盘轮向仍需要之后明确范围的监督动作验证，不能直接启动整机自动抓放。
