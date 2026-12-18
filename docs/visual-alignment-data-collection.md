# 视觉对准数据采集与标注规程

本规程只说明未来如何建立目标专属数据，不授权机械臂动作、串口写入、自动夹爪或控制服务启用。当前真实采集数量为 0；阶段 A/B 仍未通过。合成颜色标记夹具只能测试代码连通，不能替代真实长方体、相机或手指遮挡。

## 1. 采集前档案

先由操作者填写并复核下表。未知项保持未知，不从 PWM 指令推算实际关节角度，也不以 `500–2500 µs` 格式范围冒充关节安全限位。

| 类别 | 每会话必须记录 |
|---|---|
| 目标物 | 唯一物品 ID、长宽高 mm、固定纹理照片、八个角点编号图、允许夹取方向 |
| 机械臂通道 | 五个运动关节实际通道号/方向/人工确认的 PWM 限值、独立夹爪通道号；最后人工指令的来源 |
| 夹爪几何 | 人工打开间距、指长、夹取方向上的物品宽度、单侧间隙；间隙不足则不建任务 |
| 相机 | 型号、原始分辨率、焦距/裁剪、内参文件 SHA、内参与现安装一致性照片/复核者 |
| 会话 | session ID、操作者、日期、初始近距离姿态说明、记录帧率/时间戳、数据目录 |
| 标注审计 | 标注者、复核者、角点编号版本、冻结日期、split 文件 SHA、provenance SHA |

只有 Stage A 真实通道、尺寸/间隙、相机安装和五次独立“可手动闭爪”参考全部实测确认后，才考虑目标实拍采集。参考应是五次重新人工对准的独立观测，不能复制同一静态帧五次。实机动作仍需单独授权。

## 2. 会话与图像采集

- 目标限于同一件已知尺寸、有纹理的长方体；相机固定为校核过的 320×240 RGB 原图，不再裁切/缩放后冒充该内参。
- 至少三个独立采集会话；按整个 session 分 train/validation/test，禁止相邻帧跨 split。需至少 300 张人工检查过的有效实拍标注，以及另行冻结的 200 个无效/歧义拒识样本。
- 记录 `session_id`、单调递增 `frame_id`、采集时间和 RGB 相对路径。每次变化照明、背景、近距离起点或安装状态都显式写入会话记录；不要把连拍帧当独立样本数量。
- 图像只保存 RGB 与采集元信息。PWM 是发送指令日志，不是实测姿态/角度；该六轴开环系统没有位置反馈。
- 每会话完成后只读校验帧序、尺寸、解码、丢帧和 SHA。未通过的会话隔离保存，不能静默补帧或改写原始文件。

## 3. 角点定义与标注

角点编号需先依据物品纹理建立可复现示意图，例如以有标记的“正面左下角”为起点，沿固定方向编号底面四角后再编号顶面四角。必须让不同标注者能从纹理区分方向；若旋转/对称导致编号不唯一，标 `ambiguous`，不能猜一个编号硬拟合。

每帧的 annotation JSONL 严格使用以下字段；路径相对 annotation 文件目录且使用 `/`：

```json
{"session_id":"capture-001","frame_id":1,"captured_at":1.0,"image":"frames/000001.png","status":"present","keypoints_xy":[[110.0,80.0],[180.0,82.0],[178.0,142.0],[108.0,140.0],[120.0,58.0],[190.0,60.0],[188.0,120.0],[118.0,118.0]],"visible":[true,true,true,true,true,true,true,true]}
```

规则：

- `present`：目标身份/朝向可辨认。每个可见角点必须有图像像素 `(x,y)`；被遮挡角点写 `visible:false` 且坐标写 `null`，严禁依几何外推隐藏点作为监督。
- `absent`：无目标；八点坐标均为 `null`、可见性均为 `false`。
- `ambiguous`：目标存在但身份、角点编号、遮挡或成像不足以安全判断；同样不提供坐标，作为应拒识样本，不等价于“空夹爪”。
- 复核者独立检查边界、运动模糊、遮挡、反光、角点顺序和帧身份。争议帧保持 ambiguous，不由模型预测覆盖人工标签。

## 4. 冻结清单与训练来源声明

`session-splits.json` 只能含 `session_splits` 一个顶层字段。每个 session 恰好属于 train、validation、test 之一；测试会话不参与优化。划分完成后冻结文件并计算 SHA。

另存 provenance JSON。真实来源声明需精确列出所有会话和帧数，并有人工作业责任：

```json
{"data_kind":"real_target_capture","record_count":300,"session_ids":["capture-001","capture-002","capture-003"],"capture_date":"2026-10-09","operator_id":"<operator>","camera_config_sha256":"<64-hex>","target_profile_sha256":"<64-hex>","manual_reviewed":true}
```

这里的 provenance 是操作者声明，训练工具会记录 SHA 和声明状态，但不会独立证明内容真实。不要把合成夹具改标为 `real_target_capture`。加载审计输入会核对 annotation、图像、split 和 provenance 的数量/会话一致性；输出目录必须唯一。

隔离训练命令形式：

```powershell
python -B -m visual_alignment.train_keypoints `
  --manifest <annotations.jsonl> `
  --session-splits <session-splits.json> `
  --provenance <provenance.json> `
  --output <new-unique-run-directory> `
  --seed 20261009 --epochs 10 --batch-size 8 --max-seconds 2700
```

报告应保留 manifest/split/provenance/image/config/init/checkpoint SHA、每会话分割、数量、梯度有限性、权重可加载性和恢复输出一致性。模型 loss 不代表关键点精度，关键点精度也不代表毫米级对准或安全资格。

## 5. 评估集与停止条件

- 只在冻结 test 会话报告可见关键点像素误差 P95、可接受率和错误接受数；200 个冻结 absent/ambiguous 样本单独报告拒识误报，拒绝全部样本不能算成功。
- 若物品尺寸/相机参数无实测，则横向 mm、距离 mm、朝向度指标写“未测”。
- 相机视野被夹爪遮挡、目标角点编号不唯一或观测无法区分时，停在感知/数据阶段。不得接通对准动作、放宽门槛或以仿真标记图代替实物照片。
- 本规程没有设备连接、串口、五路写命令或自动夹爪接口。实机逐关节试动、烧录和控制服务启用仍需单独授权。
