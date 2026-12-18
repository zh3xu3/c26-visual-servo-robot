# Pi只观察增量 r2（2026-10-21）

## 已实现和验证

- 修复实际 `live.html` 省略 `</body>` 导致现场采集控件未注入的问题。HTTP测试改为读取真实页面，先复现失败再修复。
- `/latest` 新增 `zone_observation`，使用该响应中同一份JPEG识别 `DICT_4X4_50`：红区ID1、蓝区ID2；返回帧号、图像SHA和像素角点。
- 无标记、错误ID、重复ID、过期帧、坏图像均有明确原因。所有结果 `placement_ready=false`，位姿及占用保持 `unknown`；未使用未核实的物理尺寸，也没有放置动作。
- 新增模块先运行6项缺失功能失败；真实页面测试先运行1项失败。修复后Windows相关回归48 passed / exit0，Pi原生13 passed / exit0。
- 用户明确允许仅重启 `c26-pi-observer.service` 后切换。原单元配置已完整备份；只观察进程变为53082，后端PID32915保持不变。没有打开新的串口或启用动作。
- 实际HTTP根页面包含采集控件；当前真实帧无标记，返回 `no_zone_marker`。同帧图像SHA核对通过。真实连续采集2张，帧号不同，manifest哈希通过且仍为unreviewed；`/move` 和 `/frame` 返回405。

## 当前运行位置

- 页面：http://100.97.4.90:8100/ （刷新后显示采集控件）
- r2源码：`/home/zh3/c26_deploy/pi-zone-observer-r2-20261021`
- 旧单元备份：上述目录 `observer-before-r2-complete.service`
- 原源码及原采集目录保留；新会话目录：`/home/zh3/c26_calibration/pi-readiness-20261021/sessions/e2f02efae9bd4d608a539abeee591114`
- Pi结果：r2目录 `native-zone-proof.json`、`live-zone-proof.json`。
- 本机结果：`.validation/pi-live-20261021/native-zone-r2-proof.json`、`switch-zone-r2.json`、`live-zone-r2-proof.json`。

部署辅助脚本首次用Paramiko `x` 模式写备份失败，未修改单元或重启；保留该空文件，改用新名称和 `wx` 完成备份后才切换。没有删除文件。

## 未完成与下一步

目前区域识别结果通过JSON接口提供，尚未叠加到网页画布；浏览器渲染未作自动截图验收。打印标记真实识别、尺寸、内参、区域边界和占用仍未验。合成图测试不替代实际区域验收。

采集会话仍按进程InvocationID分目录；命名批次、条件分组和人工审核界面尚未补齐，不能把本次2张计入独立精度验收。之后先补分组与审核，再采集3个独立物理会话不少于200帧。

主控板未连接，T08及依赖其的运动、标定、抓稳与放置验收仍待现场条件；本轮没有完成T02/T04/T05整机执行。独立审查待额度恢复，Luna/Sol新增调用0，主会话token unknown。未推送、合并、烧录或启用运动。
