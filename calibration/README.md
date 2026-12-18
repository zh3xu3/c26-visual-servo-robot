# 机械臂离线半自动标定（首版）

适用：末端相机、5×5 对称圆点板、PWM 舵机。自动识别圆点和计算参数；人工摆放标定板、记录示教与量测误差。

**本工具没有串口、ROS 动作发布或电机控制，不能让机械臂自主运动。**
现有 STM32 急停、看门狗等安全整改未经完整验证，暂不接自动运动。500–2500 仅是 PWM 数据格式范围，不代表每个关节能安全到达。

## 准备

1. A4 板按 100% 打印，不选“适合页面”。用尺测量相邻圆点中心距；若使用项目提供的板，设计值是 30 mm，但以实测为准。粘在平整硬板上。
2. 相机固定分辨率、对焦、镜头和裁剪方式。照片使用原始 JPG/PNG，不能缩放、旋转或截图。
3. 首阶段保持电机/舵机动力关闭。固定相机，用手移动板拍 18–25 张：有不同倾角、距离和画面位置，全部 25 点清晰可见。不要用同一张照片复制凑数。
4. 本程序只收本地照片，不会自动从尚未连接的 OpenMV 抓图。

依赖 Python、numpy、opencv-python（无桌面机器可用 opencv-python-headless，二者选一个）。在项目根目录运行命令。Windows 用 `python`；树莓派可用部署虚拟环境的 Python。

## 1. 建立会话

```powershell
python -m calibration.cli init session01.json --spacing-mm 30 --measured
```

`--measured` 表示确实量过中心距。所有输出必须用新文件名，程序拒绝覆盖。

## 2. 识别每张照片

```powershell
python -m calibration.cli detect photo01.png view01.json
```

同时生成 `view01.numbered.png`，逐张检查 0–24 编号确实位于圆点中心。其余照片依次生成 view02.json 等。

Windows 批量示例（先准备 photos 文件夹）：

```powershell
Get-ChildItem photos -Filter *.png | ForEach-Object {
    python -m calibration.cli detect $_.FullName ($_.FullName + '.json')
}
```

## 3. 相机内参

PowerShell 会展开数组，将所有检测文件传入：

```powershell
$views = Get-ChildItem photos -Filter *.png.json | Select-Object -ExpandProperty FullName
python -m calibration.cli camera session01.json camera01.json $views
```

Linux 可用 `python -m calibration.cli camera session01.json camera01.json photos/*.png.json`。
至少 15 个不同视图；约每 5 张保留 1 张不参与内参拟合，再估计其位姿计算重投影误差。结果含训练 RMS 与保留照片 RMS；这不是机械臂实际落点精度。
程序还拒绝估计板法线变化不足约 4.6° 的数据，以及焦距不在图像长边 0.2–5 倍范围内的结果。这是面向普通镜头的保守筛查，不是精度认证；特殊镜头可能需要单独适配。采集时应包含绕两个方向倾斜的照片，而不只是正面平移。

## 4. 固定观察姿态的桌面映射

将板固定在工作平面，机械臂、相机处于以后识别桌面目标时使用的**固定观察姿态**。该姿态必须由已验证安全的外部流程建立，不能依靠本工具驱动。

```powershell
python -m calibration.cli detect observation.png observation.json
```

打开 observation.numbered.png，记录实际板上哪个角对应 0，并在板边缘标注 +X、+Y：

- 中心点 12 是 (0,0)。
- 0→4 是 +X，0→20 是 +Y；30 mm 板的 0 是 (-60,-60)，24 是 (60,60)。
- 对称板无法自动确定物理方向；不要把屏幕左上角永远当成物理原点。

确认后运行：

```powershell
python -m calibration.cli plane camera01.json plane01.json observation.json --orientation-confirmed --fixed-setup
python -m calibration.cli map plane01.json target01.json --pixel 320 240 --size 640 480 --fixed-setup
```

替换像素和实际照片尺寸。仅允许圆点围成区域内部的点。相机移动后**不能再用旧映射**；更换板/底座位置、焦距或图像设置需重新建立相应标定。
这里仅标定同一平面，不是完整手眼变换，也不能测量不同高度的物体。

## 5. 人工示教记录

先完成控制器安全整改，再通过人工监督的独立安全流程进行示教；不要强扳通电舵机。固定底座、板、工具、接触高度与末端方向，在板内记录至少 9 个分散点。六路 PWM 顺序由你的控制器定义，记录时必须保持一致。

```powershell
python -m calibration.cli teach plane01.json teach01.json --xy 0 0 --pwm 1500 1500 1500 1500 1500 1500 --fixed-setup
```

数值只是命令格式示例，**不要发送给硬件**。下一点以 teach01.json 为输入、teach02.json 为输出。坐标来自板上实测，PWM 来自外部控制器记录；程序不会读取真实关节角。
核心库仅提供单个三角形（恰好 3 点）的数值插值预览，拒绝多点输入；它不是对全部示教点训练的控制策略。未向命令行暴露运动或轨迹功能，插值不能证明可达性、碰撞安全或姿态正确。

## 6. 独立量测验证

选取至少 5 个未用来示教的测试点。安全整改完成后由人工监督外部控制，以尺量出工具实际落点，再录入目标与实际坐标：

```powershell
python -m calibration.cli validate teach09.json checked01.json --target 0 0 --measured 3 4
```

上述例子误差为 5 mm。累计记录后 JSON 给出次数、平均误差、最大误差。是否达标由抓取尺寸、容差及重复性决定；工具不自动判定机械臂安全可用。
末端相机已随运动改变位置，不能用旧桌面映射把其新画面当成落点实测。

## 验证程序

```powershell
python -m unittest discover -s calibration/tests -v
python -m calibration.cli --help
```

本次软件验证使用合成圆点图与投影数据，尚无你的相机实拍或真机精度数据。输出 schema 为 c26-offline-calibration-v1，不能直接覆盖旧控制管线的 calibration.json；接入动作控制须单独验证。
