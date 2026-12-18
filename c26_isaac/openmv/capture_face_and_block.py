"""
OpenMV H7 数据采集脚本
- 拍照保存到 SD 卡，用于后续标注 + YOLO 训练
- 分别采集人脸和方块数据

使用方法：
1. 将本文件通过 OpenMV IDE 烧录到 OpenMV
2. 运行后按 板载按键 切换模式
3. USB 连接电脑，拍完后从 SD 卡取图
"""

import sensor, image, time, pyb

# 颜色模式用 RGB565（OpenMV 彩色）
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)   # 320x240
sensor.skip_frames(time=2000)

# LED 指示状态
red_led = pyb.LED(1)
green_led = pyb.LED(2)
blue_led = pyb.LED(3)

# 按键初始化（OpenMV H7 板载按键）
key = pyb.Pin("P0", pyb.Pin.IN, pyb.Pin.PULL_UP)

# 模式：0=拍人脸, 1=拍方块
mode = 0
count_face = 0
count_block = 0
capturing = False

# 在 LCD 上显示信息（如有 LCD 模块）
try:
    lcd = pyb.LCD("LCD")
    lcd.power(1)
    has_lcd = True
except:
    has_lcd = False

print("=== OpenMV 数据采集器 ===")
print("按键切换模式：LED蓝=拍人脸, LED绿=拍方块")
print("长按拍照，松手保存")

while True:
    img = sensor.snapshot()

    # 按键检测（按下 = 拍照模式，松手才保存）
    key_pressed = (key.value() == 0)

    if not key_pressed and capturing:
        # 松手 → 保存图片
        capturing = False
        red_led.off()

        if mode == 0:
            path = f"/face_{count_face:04d}.jpg"
            img.save(path)
            count_face += 1
            print(f"[人脸] 已保存: {path} (总计: {count_face})")
            if has_lcd:
                lcd.write(f"Face: {count_face}")
        else:
            path = f"/block_{count_block:04d}.jpg"
            img.save(path)
            count_block += 1
            print(f"[方块] 已保存: {path} (总计: {count_block})")
            if has_lcd:
                lcd.write(f"Block: {count_block}")

        green_led.on()
        time.sleep(50)
        green_led.off()

    elif key_pressed and not capturing:
        # 刚按下 → 准备拍照
        capturing = True
        red_led.on()

    # 按键短按切换模式
    if key.value() == 0:
        time.sleep(10)
        if key.value() == 0:
            # 长按不管，上面逻辑处理
            pass
        else:
            # 短按切换模式
            mode = 1 - mode
            if mode == 0:
                blue_led.on()
                green_led.off()
                print(">>> 切换: 采集人脸 (蓝色LED)")
            else:
                blue_led.off()
                green_led.on()
                print(">>> 切换: 采集方块 (绿色LED)")
            time.sleep(200)

    # 在画面上叠加文字
    mode_str = "FACE" if mode == 0 else "BLOCK"
    img.draw_string(2, 2, f"MODE:{mode_str} F:{count_face} B:{count_block}",
                    color=(0, 255, 0) if mode == 0 else (0, 255, 255),
                    scale=1)
    if capturing:
        img.draw_string(2, 20, "CAPTURING...", color=(255, 0, 0), scale=1)

    # 画中心十字（辅助构图）
    img.draw_line(160, 0, 160, 240, color=(100, 100, 100))
    img.draw_line(0, 120, 320, 120, color=(100, 100, 100))
