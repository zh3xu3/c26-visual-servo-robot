# C26 第一版发布范围与当前执行状态

更新日期：2026-10-09。第一版：指定纹理物品、人工近距离启动、五运动关节自动对准、夹爪手动。导航独立验收后再组合；旧自动抓放不纳入第一版发布。

## 当前源码入口

- 候选工作树：`D:/c26_isaac/.worktrees/codex/feat-visual-recovery-20261008`，起点提交`187ae93`。
- `visual_alignment/`：图像与帧契约、角点/PnP、标注/回放、训练、响应拟合、安全预览、故障注入和无动作CLI。
- `calibration/`：现有相机采集与离线标定。已有六路发送功能不能直接接入五路自动对准。
- `deployment/`：旧模型部署doctor；尚不是新的visual_alignment发布检查入口。
- `stm32_flash/`：覆盖源码与宿主C测试；完整目标固件构建与现场测试尚缺。
- `c26_isaac/scripts/`：导航/雷达/旧任务管线。第一版不运行旧自动抓放状态机。

主目录有用户修改，本轮不覆盖或恢复。当前隔离分支可作为工作基础，不能把主目录未提交内容当作相同候选。

## 本次重新核对

- 默认router doctor exit1：固定CLI目录`c6fe824d725f02d7`不存在。
- 仅在本次外部配置中选定实际`9691020b546a15b2/codex.exe`，版本`0.162.0-alpha.2`；doctor exit0。
- 该CLI的只读子沙箱实际探测exit1：`default_permissions requires a [permissions] table`。doctor不等于执行器通过。
- 本轮Luna/Sol实际调用均0；无新增模型token计量。没有重放旧失败任务、没有更改全局权限/ACL/PATH。
- 正等待用户确认本任务是否允许主会话在隔离工作树实现测试；确认前代码调度停止，只进行只读核对和文档整理。
- 隔离分支固件测试：`Python311 -B -m pytest -q -p no:cacheprovider stm32_flash/test_firmware_safety.py stm32_flash/test_motor_watchdog.py --tb=short`，6 passed，exit0。
- 主目录此前同套测试5 passed/1 failed，UART测试桩编译遇到`__enable_irq`未定义。隔离源码使用不同的中断处理。必须明确生产源码差异，不应只添加桩把两个版本混为一个已验收候选。
- 本轮隔离候选复测：视觉对准＋deployment doctor＋STM32宿主测试共177 passed/13.39s/exit0；校准套件独立16 passed/1.07s/exit0。两者分开运行，因为既有校准测试使用`from test_core import CoreTests`，与其他目录同名test_cli合并收集会冲突；用importlib模式也会使此裸导入失败，不将错误的合并运行报告为生产模块回归。
- 该隔离分支没有主目录新增的`c26_isaac/scripts/test_n10_lidar_protocol.py`等部分传感器测试。下一步需要逐项核对/迁移源码与测试，不能用隔离193项通过替代主目录64项全部覆盖。

## 固件工程核对

只读检查根目录两份ZIP，未展开、编译或烧录：

- `C26 V5.zip`：293条目，展开内容约37.42MB，含CMSIS启动文件、Keil uvprojx和`User/main.c`。
- `stm32_complete_project.zip`：269条目，展开内容约37.48MB，含Keil uvprojx和CMSIS启动文件。
- 第二份ZIP的Keil目标：`beep`，设备`STM32F103RC`，Cortex-M3，Flash 256KiB/RAM 48KiB；不等于现场板型已确认。
- 旧README写F103C8T6且接线说明冲突，必须核对实物。当前常用路径未发现Keil或ARM交叉编译器；MinGW GCC存在，只能用于现有宿主C测试。

## 待发布门

| 门 | 当前状态 | 所缺输入/实现 |
|---|---|---|
| 第一版硬件配置 | 未通过 | 实际五路/夹爪编号、方向、限位、初始指令来源、实物板型 |
| 目标与参考 | 未通过 | 长宽高/纹理/夹爪间隙、相机安装一致性、五次独立参考 |
| 实拍感知 | 未通过 | 三会话真实标注、独立像素/毫米误差与冻结拒识集 |
| 物理响应 | 未通过 | 真正的逐轴前后图像/PWM样本和整会话留出验证 |
| RGB物理仿真 | 未通过 | 使用实际模型与硬件匹配参数的100回合 |
| ONNX/Pi | 部分工程检查 | 正式候选导出、边界输入一致性、Pi真实回放与端到端时延 |
| 安全传输/UI | 未完成 | 配置门、替身集成、停止/接管界面；默认无动作 |
| 完整固件/现场停止 | 未通过 | 实物匹配工程、目标构建、台架与现场停止验收 |
| 现场对准 | 未通过 | 有界受监督20次独立起点验收 |

## 下一软件单元

依次实现：真实/模拟配置校验与空白现场表单；无动作调试UI；新对准部署输入/哈希/回放入口；发布清单与可复现验证脚本。每单元先失败测试，再最小实现及新鲜验收。真实发送与全局权限修改不包含在这些单元内。

最新研发进度仍见`visual-alignment-ten-hour-progress-20261009.md`；本文件只描述本次发布准备。真实缺项不得用模拟参数补齐，软件通过不得改写为实机合格。
