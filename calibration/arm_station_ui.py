"""Self-contained HTML/CSS/JS template for the C26 supervised arm station (8095).

The page is a plain / raw string template -- there is no Python f-string
interpolation, so the embedded JavaScript keeps its natural ``{ ... }`` braces
instead of the old ``{{ ... }}`` escape soup.  ``render_page()`` performs one
explicit token substitution for the two CSS blocks and the JSON joint tables,
which keeps the rendered page byte-identical to the old f-string output.

This module intentionally imports nothing from ``c26_test_hub``: the station UI
owns its complete stylesheet, so the 8100 hub and the 8095 station never form a
calibration <-> hub import cycle.
"""
from __future__ import annotations

import json

#: Shared C26 dark theme (this station keeps its own copy on purpose: the UI is
#: a dependency leaf and must not import ``c26_test_hub.pages``).
SHARED_CSS = """
:root{color-scheme:dark;font-family:system-ui,"Microsoft YaHei",sans-serif;
background:#0e1319;color:#e8eef4;--muted:#93a4b4;--line:#26333f;
--accent:#7fe3c0;--warn:#ffb4a2;--bad:#ff8e80}
*{box-sizing:border-box}body{margin:auto;max-width:1180px;padding:22px}
h1{font-size:1.5rem;margin:.2em 0}h2{font-size:1.05rem;margin:.2em 0 .6em}
p{color:var(--muted);line-height:1.6}a{color:var(--accent)}
.badge{border:1px solid var(--line);border-radius:999px;padding:4px 10px;
font-size:.8rem;color:var(--muted);white-space:nowrap}
.badge.ok{border-color:var(--accent);color:var(--accent)}
.badge.bad{border-color:var(--bad);color:var(--bad)}
.badge.warn{border-color:var(--warn);color:var(--warn)}
.card{background:#161f28;border:1px solid var(--line);border-radius:12px;
padding:16px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:14px}
table{border-collapse:collapse;width:100%;font-size:.87rem}
th,td{text-align:left;border-bottom:1px solid var(--line);padding:7px 6px}
th{color:var(--muted);font-weight:500}
code,pre{font-family:ui-monospace,monospace;font-size:.82rem}
pre{background:#0b1117;border:1px solid var(--line);border-radius:8px;
padding:10px;overflow:auto;max-height:340px;white-space:pre-wrap}
button,select,input{font:inherit;color:inherit;background:#101821;
border:1px solid var(--line);border-radius:8px;padding:8px 10px}
button{cursor:pointer}button:hover{border-color:var(--accent)}
button.primary,a.btn.primary{background:var(--accent);color:#0c231c;font-weight:650;border-color:var(--accent)}
a.btn{display:inline-block;text-decoration:none;border:1px solid var(--line);border-radius:8px;padding:8px 14px;background:#101821;color:inherit}
a.btn:hover{border-color:var(--accent)}
button:disabled{opacity:.4;cursor:not-allowed}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
img.frame{width:100%;border-radius:10px;background:#0b1117;display:block}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:6px 14px;font-size:.87rem}
.kv dt{color:var(--muted)}.kv dd{margin:0}
.err{color:var(--bad);min-height:1.4em}
.mono{font-variant-numeric:tabular-nums}
"""

EXTRA_CSS = """
.estop-bar{position:sticky;top:0;z-index:20;background:#381214;border:2px solid #ff5c5c;border-radius:12px;padding:12px 16px;margin-bottom:14px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;box-shadow:0 6px 20px rgba(0,0,0,.45)}
.btn-estop{background:#ff4242;color:#fff;font-weight:800;font-size:1.05rem;padding:10px 20px;border:none;border-radius:8px;cursor:pointer}
.btn-estop:hover{background:#ff2626}
.tabs{display:flex;gap:10px;margin-bottom:14px;flex-wrap:wrap}
.tabs button{padding:10px 16px;font-weight:600}
.tabs button.active{background:var(--accent);color:#0c231c;border-color:var(--accent)}
.two-col{display:grid;grid-template-columns:minmax(360px,1.15fr) minmax(360px,1fr);gap:16px;align-items:start}
@media(max-width:980px){.two-col{grid-template-columns:1fr}}
.slider-row{display:grid;grid-template-columns:155px 1fr 72px 66px 56px;gap:6px;align-items:center;margin:7px 0}
.small-btn{padding:4px 8px;font-size:.8rem}
.gate-pass{border-color:var(--accent);background:#10251e}
.gate-fail{border-color:var(--bad);background:#281414}
.gate-wait{border-color:var(--warn);background:#261f14}
.mat{font-family:ui-monospace,monospace;font-size:.8rem;white-space:pre;overflow-x:auto}
"""

#: Raw page template. ``__...__`` tokens are replaced once by render_page().
_PAGE_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>C26 · 五轴机械臂调姿与眼在手上手眼标定台</title>
<style>__SHARED_CSS____EXTRA_CSS__</style></head>
<body>
<header class="row" style="justify-content:space-between;margin-bottom:10px">
  <div>
    <h1>C26 五轴机械臂调姿 + 眼在手上手眼标定台（HC070-3.75）</h1>
    <p>独立受监督端口（<code>127.0.0.1:8095</code>，不触碰 8100 无动力总控）：支持 0–5 号舵机零位/方向辨识、五轴实时滑块调姿 + 自动 FK 正运动学、<code>HC070-3.75</code> 实拍采姿与 Tsai-Lenz 求解。</p>
  </div>
  <div class="row">
    <span class="badge ok" id="intr-badge">640 内参加载中…</span>
    <span class="badge warn" id="hw-badge">模式检测中…</span>
  </div>
</header>

<div class="estop-bar">
  <div class="row">
    <button class="btn-estop" id="btn-estop">🛑 急停锁停 ($DST! · Esc 键)</button>
    <label style="display:flex;align-items:center;gap:6px;cursor:pointer;font-size:.9rem">
      <input type="checkbox" id="chk-onsite"> 我已确认底盘固定、机械臂周围无碰撞且本人在现场监护
    </label>
    <button class="primary" id="btn-unlock">解锁舵机控制</button>
    <button class="small-btn" id="btn-diag">🔍 诊断 STM32</button>
  </div>
  <div id="arm-status" class="mono" style="font-size:.88rem;color:#ffd0c9">已锁定</div>
  <div id="err" class="err" style="width:100%;margin:0;font-weight:700"></div>
</div>

<section class="card" style="border-color:var(--accent)">
  <details open>
    <summary style="cursor:pointer;font-weight:700;color:var(--accent)">📋 眼在手上（腕部相机 + HC070-3.75）完整现场操作步骤（点击可折叠）</summary>
    <ol style="margin:8px 0 0;padding-left:20px;line-height:1.68;font-size:.88rem;color:#d6e2ec">
      <li><strong>第 1 步（先做 Tab① 辨识 0–5 号舵机）</strong>：勾选上方安全确认并解锁 → 在 Tab① 用 <strong>±10 / ±30 μs 小步点动</strong> 逐个确认 ID 0~5 分别动哪一根轴、把机械臂摆到竖直朝上（0° 机械零位）后点「设为零位」、确认正转方向（<code>+1 / -1</code>）与舵机量程（180°=11.11 μs/° 或 270°=7.41 μs/°），点击 <strong>「保存五轴标定配置」</strong>。</li>
      <li><strong>第 2 步（固定标定板）</strong>：将 <code>HC070-3.75</code> 平放并<strong>固定粘在桌面不动</strong>（确保机械臂工作区正前方 15–35 cm 可看全 49 个圆点）。</li>
      <li><strong>第 3 步（Tab② 滑块调姿 + 采 8–12 组姿态）</strong>：切到 Tab②，开启「连续识别」，拖动已启用的关节角滑块 → 点 <strong>「慢速移动机械臂到滑块姿态」</strong> → 确认画面识别到 49 点且 <code>RMS &lt; 0.8 px</code> → 点 <strong>「识别并记录当前姿态」</strong>。<strong>关键</strong>：如果 <code>ID 4</code> 损坏已禁用，用其余 4 轴（<code>base_yaw</code> + <code>shoulder/elbow/wrist_pitch</code>）同样可精确求解——8–12 组姿态需<strong>同时覆盖不同底座偏航（<code>±20°~35°</code>）和不同俯仰角</strong>（两个正交旋转轴即满足 Tsai-Lenz 求解条件）。</li>
      <li><strong>第 4 步（一键求解与 2–3 mm 自检）</strong>：点 <strong>「一键求解 Tsai-Lenz」</strong>，程序自动计算 <code>T_cam2gripper</code>，并用 8–12 个不同姿态反推静止标定板在基座系下的位置——只有当所有姿态预测的标定板重合误差达到 <strong>中位 ≤ 2.0 mm、最大 ≤ 3.0 mm</strong> 才显示绿色 <strong>PASS</strong>！</li>
    </ol>
  </details>
</section>

<div class="tabs">
  <button id="tab-btn-1" class="active">① 五轴舵机零位 / 方向 / 软限位标定</button>
  <button id="tab-btn-2">② 滑块调姿 + HC070-3.75 眼在手上采姿与求解</button>
</div>

<!-- TAB 1: 5-axis Servo Calibration -->
<section class="card" id="tab-1">
  <div class="row" style="justify-content:space-between;margin-bottom:8px">
    <h2 style="margin:0">0–5 号总线舵机通道映射、零位与软限位</h2>
    <div class="row">
      <button id="btn-scale-180" class="small-btn">全设为 180° 舵机 (11.11 μs/°)</button>
      <button id="btn-scale-270" class="small-btn">全设为 270° 舵机 (7.41 μs/°)</button>
      <button class="primary" id="btn-save-cfg">保存五轴标定配置</button>
    </div>
  </div>
  <p style="margin-top:0;font-size:.84rem">提示：点击 ±10 / ±30 μs 微调会立即让对应单个舵机慢速转动（保持解锁，可连续点动）；确认机械零位（大臂/小臂/腕竖直朝上、底座朝正前）后点「设为零位」。</p>
  <div style="overflow-x:auto">
    <table>
      <thead><tr><th>ID</th><th>启用</th><th>对应关节</th><th>当前 PWM & 小步点动</th><th>零位 PWM (0°)</th><th>方向</th><th>μs/度</th><th>安全限位 [min, max]</th></tr></thead>
      <tbody id="servo-tbody"></tbody>
    </table>
  </div>
  <details style="margin-top:10px" open>
    <summary style="cursor:pointer;font-size:.82rem;color:var(--muted)">最近串口指令日志</summary>
    <pre id="cmd-log-1" style="max-height:130px;margin:6px 0 0;font-size:.78rem">—</pre>
  </details>
</section>

<!-- TAB 2: Eye-in-Hand Pose Control & Calibration -->
<div id="tab-2" hidden>
  <div class="two-col">
    <div>
      <section class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:8px">
          <h2 style="margin:0">实时 640×480 画面（HC070-3.75 · 7.5 mm）</h2>
          <div class="row">
            <button class="primary" id="btn-detect">识别当前帧</button>
            <button id="btn-live">开启连续识别</button>
          </div>
        </div>
        <img id="preview" class="frame" alt="640x480 HC070-3.75 预览" style="aspect-ratio:4/3;object-fit:contain;cursor:crosshair" title="点击画面任意位置即可只读反算桌面基座 3D 坐标 (X, Y, Z) mm">
        <dl class="kv" style="margin-top:10px">
          <dt>识别状态</dt><dd id="det-status" class="mono">尚未识别</dd>
          <dt>点数 / RMS</dt><dd id="det-qual" class="mono">—</dd>
          <dt>相机系板心 (mm)</dt><dd id="det-cam" class="mono">—</dd>
          <dt>点击点基座 3D (mm)</dt><dd id="click-base" class="mono">点击画面任意点只读验算（不驱动电机）</dd>
        </dl>
        <div style="background:#0f171f;border:1px solid #26384a;border-radius:8px;padding:8px 10px;margin-top:10px">
          <div class="row" style="gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:6px">
            <span style="font-size:.82rem;font-weight:700;color:var(--accent)">目标高度预设（相对桌面）:</span>
            <button type="button" class="small-btn primary" id="btn-h-cube-top" data-h-preset="30,15">30mm方块·点顶面 (+30 / 抓心+15)</button>
            <button type="button" class="small-btn" id="btn-h-cube-mid" data-h-preset="15,15">30mm方块·点中心 (+15 / 抓心+15)</button>
            <button type="button" class="small-btn" id="btn-h-desk" data-h-preset="0,0">桌面平面 (0 / 0)</button>
          </div>
          <div class="row" style="gap:10px;align-items:center;flex-wrap:wrap">
            <label style="font-size:.82rem;color:var(--muted)">点击面高出桌面 (mm):
              <input id="click-z-offset" class="mono" type="number" min="-50" max="300" step="1" value="30" style="width:78px">
            </label>
            <label style="font-size:.82rem;color:var(--muted)">抓心高出桌面 (mm):
              <input id="grasp-z-offset" class="mono" type="number" min="-50" max="300" step="1" value="15" style="width:78px">
            </label>
            <span id="plane-z-hint" class="mono" style="font-size:.78rem;color:#9cc4e4">反投影 Z = -49.4 mm · 抓心 Z = -64.4 mm</span>
          </div>
          <div style="font-size:.76rem;color:var(--muted);margin-top:4px">有垫高台时直接累加台高（例：40 mm 垫台 + 30 mm 方块点顶面 → 点击面填 70、抓心填 55）。</div>
        </div>
        <div class="row" style="gap:8px;align-items:center;margin-top:10px;flex-wrap:wrap">
          <label style="font-size:.84rem;color:var(--muted)">悬停安全余量 (mm, ≥ 30):
            <input id="hover-clearance" type="number" min="30" max="300" step="5" value="50" style="width:76px">
          </label>
          <label style="font-size:.84rem;color:var(--muted)">夹爪倾角偏好:
            <select id="approach-pitch">
              <option value="180" selected>180°（垂直地面 90° 优先）</option>
              <option value="175">175°（地面 85° 微倾）</option>
              <option value="170">170°（地面 80° · 与 ONNX 同角）</option>
            </select>
          </label>
          <button class="primary" id="btn-hover" disabled>🎯 移到点击点正上方 +50 mm 悬停</button>
        </div>
        <div id="hover-info" class="mono" style="font-size:.82rem;color:var(--muted);margin-top:6px">先选好目标高度再点击画面取点；X=150–185 mm 可严格 90° 垂直地面，更远处自动微倾。悬停与分步抓取同步应用下方「指尖轴向长度偏置」。</div>
      </section>

      <section class="card" id="cube-pose-card">
        <div class="row" style="justify-content:space-between;margin-bottom:8px">
          <h2 style="margin:0">方案三：8098 方块自动识别与偏角 θ / 麦轮绕角预览（只读）</h2>
          <span class="badge warn">只读 · 不驱动电机 · 无需解锁</span>
        </div>
        <p style="font-size:.8rem;color:var(--muted);margin-top:0">
          无腕转时「角正对」难抓（对角线 42.4 mm），故用麦轮绕方块中心对正边面。偏角 θ 不是在斜视像素里读的：
          轮廓点先经眼在手上外参反投影到机械臂基座水平面，再在毫米平面上拟合矩形，避开透视畸变。
        </p>
        <div class="row" style="gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:8px">
          <label style="font-size:.84rem;color:var(--muted)">颜色:
            <select id="cube-color">
              <option value="any" selected>红 + 蓝</option>
              <option value="red">红</option>
              <option value="blue">蓝</option>
            </select>
          </label>
          <label style="font-size:.84rem;color:var(--muted)">模型:
            <select id="cube-model">
              <option value="grasp320" selected>grasp320（近距高帧率）</option>
              <option value="search640">search640（远距 640）</option>
            </select>
          </label>
          <label style="font-size:.84rem;color:var(--muted)">
            <input type="checkbox" id="cube-hsv-fallback" style="width:auto"> 8098 不可用时用 HSV 演示回退
          </label>
          <button class="primary" id="btn-cube-pose">🎯 识别方块并算偏角 θ</button>
          <button id="btn-cube-fill" disabled>填入上方点击点（仅只读预演）</button>
        </div>
        <img id="cube-preview" class="frame" alt="方案三偏角标注预览" style="aspect-ratio:4/3;object-fit:contain">
        <dl class="kv" style="margin-top:10px">
          <dt>8098 状态</dt><dd id="cube-det" class="mono">尚未识别</dd>
          <dt>基座 (X, Y) mm</dt><dd id="cube-xy" class="mono">—</dd>
          <dt>偏角 θ</dt><dd id="cube-theta" class="mono">—</dd>
          <dt>方案三建议</dt><dd id="cube-plan" class="mono">—</dd>
        </dl>
        <pre id="cube-out" style="max-height:190px;margin:6px 0 0;font-size:.78rem;white-space:pre-wrap">尚未识别。</pre>
        <div style="font-size:.76rem;color:var(--muted);margin-top:6px">
          叠加图标签用 ASCII（OpenCV 字体无法渲染中文）；θ ∈ (-45°, +45°]，0° 为边正对小车，±45° 为尖角正对。逆时针为正。
          「填入点击点」只是把像素坐标交给上方点击验算，仍遵守帧新鲜度与人工逐步确认，绝不会自动运动。
        </div>
      </section>

      <section class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:8px">
          <h2 style="margin:0">Tsai-Lenz 求解与 2–3 mm 静止板重合检验</h2>
          <div class="row">
            <button class="primary" id="btn-solve">一键求解 Tsai-Lenz</button>
            <button id="btn-download" disabled>下载结果 JSON</button>
          </div>
        </div>
        <div id="gate-banner" class="card gate-wait" style="padding:10px 12px;margin-bottom:10px">
          尚未求解。请至少采集 4 组（建议 8–12 组）带不同旋转角度的姿态样本。
        </div>
        <dl class="kv" id="result-kv"></dl>
        <pre class="mat" id="result-mat" hidden></pre>
      </section>

      <section class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:8px">
          <h2 style="margin:0">夹爪开合 PWM 与指尖轴向长度偏置标定</h2>
          <button class="primary" id="btn-save-gripper">保存夹爪标定</button>
        </div>
        <div class="row" style="gap:10px;flex-wrap:wrap">
          <label style="font-size:.84rem">张开 PWM:
            <input id="grip-open" class="mono" type="number" min="500" max="2500" step="10" value="1250" style="width:90px"></label>
          <label style="font-size:.84rem">闭合 PWM:
            <input id="grip-close" class="mono" type="number" min="500" max="2500" step="10" value="1750" style="width:90px"></label>
          <label style="font-size:.84rem">指尖轴向偏置 (mm):
            <input id="grip-tipz" class="mono" type="number" min="-200" max="200" step="0.5" value="0" style="width:90px"></label>
        </div>
        <p style="font-size:.8rem;color:var(--muted);margin-bottom:0">持久化到 <code>servo_calibration.json</code>，悬停验点与分步试抓同步生效。<strong>符号说明</strong>：<strong>负值（如 -20）</strong>= 夹爪张开变短、实际指尖离物块远/高了 20 mm，规划时沿夹爪轴向自动多下探 20 mm（含 80° 斜角径向补偿）；正值 = 指尖更长、抬高对应量。抓 30 mm 方块建议把张开 PWM 调到约 45–50 mm 开口（无需张到最大）。</p>
      </section>

      <section class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:8px">
          <h2 style="margin:0">解析 IK vs 4 轴 ONNX 对比预览（只读 · v1 + v2）</h2>
          <button id="btn-compare-solvers">🔍 对比三种求解器</button>
        </div>
        <p style="font-size:.8rem;color:var(--muted);margin-top:0">先用上方画面点击一个目标点，再点对比：显示解析 IK、已验收 <code>s2_ff_target_4dof.onnx</code>（v1）与 <code>s2_ff_target_4dof_v2.onnx</code>（v2，180° 垂直优先 + 指尖轴向偏置）各自算出的 4 轴 PWM、末端 FK 误差与逐轴差值。仅当存在模型文件时启用 ONNX 对比（缺失时优雅提示，绝不回退成静默假数据）。</p>
        <pre id="compare-out" style="max-height:220px;margin:6px 0 0;font-size:.78rem;white-space:pre-wrap">尚未对比。</pre>
      </section>

      <section class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:8px">
          <h2 style="margin:0">受监督分步试抓（单步执行，绝不连续盲抓）</h2>
          <label style="font-size:.84rem;color:var(--muted)">求解器:
            <select id="grasp-solver">
              <option value="analytic_ik" selected>analytic_ik（解析 4 轴 IK）</option>
              <option value="onnx_4dof">onnx_4dof（4 轴 ONNX 策略 v1）</option>
              <option value="onnx_4dof_v2">onnx_4dof_v2（180° 垂直优先 + 指尖轴向补偿）</option>
            </select>
          </label>
        </div>
        <div class="row" style="gap:8px;flex-wrap:wrap;margin-bottom:8px">
          <button class="primary" id="btn-grasp-plan" disabled>① 生成分步计划（只读）</button>
          <button id="btn-grasp-step-pre_grasp" data-grasp-stage="pre_grasp" disabled>② 预抓取悬停 pre_grasp</button>
          <button id="btn-grasp-step-descend" data-grasp-stage="descend" disabled>③ 下降 descend</button>
          <button id="btn-grasp-step-close_gripper" data-grasp-stage="close_gripper" disabled>④ 闭合夹爪 close_gripper</button>
          <button id="btn-grasp-step-lift" data-grasp-stage="lift" disabled>⑤ 抬起 lift</button>
          <button id="btn-grasp-step-open_gripper" data-grasp-stage="open_gripper" disabled>⑥ 张开夹爪 open_gripper</button>
        </div>
        <p style="font-size:.8rem;color:var(--muted);margin:0 0 6px">每一步都是单次受解锁 + 帧新鲜度 + 软限位保护的动作（duration ≥ 900 ms）；顺序必须 pre_grasp → descend → close_gripper → lift → open_gripper，同一帧每阶段只能执行一次。ID 4 (wrist_roll) 永久禁用，绝不发送 #004。</p>
        <pre id="grasp-step-log" style="max-height:200px;margin:6px 0 0;font-size:.78rem;white-space:pre-wrap">尚未生成抓取计划。</pre>
      </section>
    </div>

    <div>
      <section class="card">
        <h2>五轴关节角滑块调姿（自动算 FK + 安全限位）</h2>
        <div id="angle-sliders"></div>
        <div class="row" style="margin:10px 0">
          <label style="font-size:.84rem;color:var(--muted)">平滑移动耗时 (ms):
            <input id="move-dur" type="number" min="300" max="3000" step="100" value="1000" style="width:90px">
          </label>
          <button class="primary" id="btn-move-pose">慢速移动机械臂到滑块姿态</button>
        </div>
        <dl class="kv" style="background:#0f171f;padding:8px 10px;border-radius:8px;margin-bottom:10px">
          <dt>FK 末端位置 (mm)</dt><dd id="fk-xyz" class="mono">—</dd>
          <dt>FK 末端姿态 RPY (°)</dt><dd id="fk-rpy" class="mono">—</dd>
        </dl>
        <div class="row">
          <input id="sample-note" type="text" placeholder="备注（例如：姿态1 左倾俯视）" style="flex:1">
          <button class="primary" id="btn-record">📸 识别并记录当前姿态样本</button>
        </div>
        <details style="margin-top:10px" open>
          <summary style="cursor:pointer;font-size:.82rem;color:var(--muted)">最近串口指令日志</summary>
          <pre id="cmd-log" style="max-height:130px;margin:6px 0 0;font-size:.78rem">—</pre>
        </details>
      </section>

      <section class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:8px">
          <h2 style="margin:0">已采姿态样本 <span id="sample-cnt" class="badge">0 组</span></h2>
          <button id="btn-reset" class="small-btn">新建空会话</button>
        </div>
        <div style="overflow-x:auto">
          <table>
            <thead><tr><th>#</th><th>5 轴角度 (°)</th><th>FK 末端 (mm)</th><th>板心 (mm)</th><th>RMS</th><th>重合误差</th><th>操作</th></tr></thead>
            <tbody id="sample-tbody"></tbody>
          </table>
        </div>
      </section>
    </div>
  </div>
</div>

<script>
(()=>{'use strict';
const JOINTS=__JOINT_ORDER_JSON__;
const JLABELS=__JOINT_LABELS_JSON__;
const err=document.getElementById('err');
const armStatus=document.getElementById('arm-status');
const intrBadge=document.getElementById('intr-badge');
const hwBadge=document.getElementById('hw-badge');
const preview=document.getElementById('preview');
const detStatus=document.getElementById('det-status');
const detQual=document.getElementById('det-qual');
const detCam=document.getElementById('det-cam');
const fkXyz=document.getElementById('fk-xyz');
const fkRpy=document.getElementById('fk-rpy');
const gateBanner=document.getElementById('gate-banner');
const resultKv=document.getElementById('result-kv');
const resultMat=document.getElementById('result-mat');
const btnDownload=document.getElementById('btn-download');
const btnHover=document.getElementById('btn-hover');
const hoverClearance=document.getElementById('hover-clearance');
const hoverInfo=document.getElementById('hover-info');
const clickBase=document.getElementById('click-base');
const clickZOffsetEl=document.getElementById('click-z-offset');
const graspZOffsetEl=document.getElementById('grasp-z-offset');
const planeZHint=document.getElementById('plane-z-hint');
const approachPitchEl=document.getElementById('approach-pitch');

let unlockToken=sessionStorage.getItem('c26_arm_unlock')||null;
let stateCache=null;
let liveTimer=null;
let busyDet=false;
let busyState=false;
let lastBlobUrl=null;
let latestResult=null;
// Fresh-frame guard: any arm move invalidates the current preview + click point so
// an old frame can never be used to compute a hover/motion target.
let previewStale=true;
let clickPoint=null;
let lastDetFrameId=null;

const tab1=document.getElementById('tab-1'), tab2=document.getElementById('tab-2');
const tb1=document.getElementById('tab-btn-1'), tb2=document.getElementById('tab-btn-2');
function setTab(n){
  tab1.hidden=(n!==1); tab2.hidden=(n!==2);
  tb1.classList.toggle('active',n===1); tb2.classList.toggle('active',n===2);
  if(n===2)runDetect();
}
tb1.onclick=()=>setTab(1);
tb2.onclick=()=>setTab(2);

async function api(path,body,timeoutMs=12000){
  const ac=new AbortController();
  const tid=setTimeout(()=>ac.abort(),timeoutMs);
  try{
    const r=await fetch(path,{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify(Object.assign({unlock_token:unlockToken},body||{})),
      signal:ac.signal,
    });
    const d=await r.json().catch(()=>({error:'bad response'}));
    if(!r.ok)throw Error(d.error||('HTTP '+r.status));
    return d;
  }catch(e){
    if(e&&e.name==='AbortError')throw Error('请求超时（已自动中断，可直接重试）');
    throw e;
  }finally{clearTimeout(tid);}
}

async function triggerEstop(){
  err.textContent='';
  try{
    const s=await api('/api/estop',{});
    unlockToken=null;
    sessionStorage.removeItem('c26_arm_unlock');
    clearClickPoint('已急停锁停，点击点已清除');
    renderState(s);
  }catch(e){err.textContent='急停异常：'+e.message;}
}
document.getElementById('btn-estop').onclick=triggerEstop;
window.addEventListener('keydown',ev=>{
  if(ev.code==='Escape'){
    ev.preventDefault();
    triggerEstop();
  }
});

document.getElementById('btn-unlock').onclick=async()=>{
  err.textContent='';
  try{
    const res=await api('/api/unlock',{onsite_confirmed:document.getElementById('chk-onsite').checked});
    unlockToken=res.unlock_token;
    sessionStorage.setItem('c26_arm_unlock',unlockToken);
    await loadState();
  }catch(e){err.textContent=e.message;}
};

document.getElementById('btn-diag').onclick=async()=>{
  err.textContent='';
  try{
    const res=await api('/api/diag',{});
    renderState(res.state);
  }catch(e){err.textContent='诊断失败：'+e.message;}
};

function buildServoTable(cfg){
  const tb=document.getElementById('servo-tbody');
  tb.replaceChildren();
  for(let i=0;i<6;i++){
    const c=cfg.channels[String(i)];
    const en=(c.enabled!==false);
    const tr=document.createElement('tr');
    if(!en)tr.style.opacity='0.52';
    const opts=JOINTS.map(j=>'<option value="'+j+'"'+(c.joint===j?' selected':'')+'>'+JLABELS[j]+'</option>').join('');
    tr.innerHTML=
      '<td class="mono"><strong>ID '+i+'</strong></td>'+
      '<td><input type="checkbox" data-ch="'+i+'" data-k="enabled"'+(en?' checked':'')+'></td>'+
      '<td><select data-ch="'+i+'" data-k="joint">'+opts+'</select></td>'+
      '<td><div class="row" style="gap:4px">'+
        '<button class="small-btn" data-nudge="'+i+'" data-d="-30"'+(en?'':' disabled')+'>-30</button>'+
        '<button class="small-btn" data-nudge="'+i+'" data-d="-10"'+(en?'':' disabled')+'>-10</button>'+
        '<input class="mono" style="width:74px" type="number" data-ch="'+i+'" data-k="current_pwm" value="'+c.current_pwm+'">'+
        '<button class="small-btn" data-nudge="'+i+'" data-d="10"'+(en?'':' disabled')+'>+10</button>'+
        '<button class="small-btn" data-nudge="'+i+'" data-d="30"'+(en?'':' disabled')+'>+30</button>'+
        '<button class="small-btn primary" data-go="'+i+'"'+(en?'':' disabled')+'>移到</button>'+
      '</div></td>'+
      '<td><div class="row" style="gap:4px">'+
        '<input class="mono" style="width:72px" type="number" data-ch="'+i+'" data-k="zero_pwm" value="'+c.zero_pwm+'">'+
        '<button class="small-btn" data-setzero="'+i+'">设为零位</button>'+
      '</div></td>'+
      '<td><select data-ch="'+i+'" data-k="sign"><option value="1"'+(c.sign===1?' selected':'')+'>+1</option><option value="-1"'+(c.sign===-1?' selected':'')+'>-1</option></select></td>'+
      '<td><input class="mono" style="width:68px" type="number" step="0.01" data-ch="'+i+'" data-k="us_per_deg" value="'+c.us_per_deg+'"></td>'+
      '<td><div class="row" style="gap:4px">'+
        '<input class="mono" style="width:66px" type="number" data-ch="'+i+'" data-k="min_pwm" value="'+c.min_pwm+'">'+
        '<input class="mono" style="width:66px" type="number" data-ch="'+i+'" data-k="max_pwm" value="'+c.max_pwm+'">'+
      '</div></td>';
    tb.append(tr);
  }
  tb.querySelectorAll('[data-nudge]').forEach(b=>b.onclick=async()=>{
    err.textContent='';
    const ch=b.dataset.nudge, delta=Number(b.dataset.d);
    const inp=tb.querySelector('input[data-ch="'+ch+'"][data-k="current_pwm"]');
    const target=Number(inp.value)+delta;
    try{
      const r=await api('/api/move-pwm',{targets:{[ch]:target},duration_ms:350});
      renderState(r.state);
      markPreviewStale('Tab① 单动完成：画面刷新中，刷新完成前禁止取点…');
      if(tab2.hidden===false)runDetect();
    }catch(e){err.textContent=e.message;}
  });
  tb.querySelectorAll('[data-go]').forEach(b=>b.onclick=async()=>{
    err.textContent='';
    const ch=b.dataset.go;
    const inp=tb.querySelector('input[data-ch="'+ch+'"][data-k="current_pwm"]');
    try{
      const r=await api('/api/move-pwm',{targets:{[ch]:Number(inp.value)},duration_ms:700});
      renderState(r.state);
      markPreviewStale('Tab① 单动完成：画面刷新中，刷新完成前禁止取点…');
      if(tab2.hidden===false)runDetect();
    }catch(e){err.textContent=e.message;}
  });
  tb.querySelectorAll('[data-setzero]').forEach(b=>b.onclick=()=>{
    const ch=b.dataset.setzero;
    const cur=tb.querySelector('input[data-ch="'+ch+'"][data-k="current_pwm"]').value;
    tb.querySelector('input[data-ch="'+ch+'"][data-k="zero_pwm"]').value=cur;
  });
}

function collectServoCfg(){
  const tb=document.getElementById('servo-tbody');
  const out={};
  for(let i=0;i<6;i++){
    const g=(k)=>tb.querySelector('[data-ch="'+i+'"][data-k="'+k+'"]').value;
    const enEl=tb.querySelector('[data-ch="'+i+'"][data-k="enabled"]');
    out[String(i)]={
      joint:g('joint'), enabled:enEl?Boolean(enEl.checked):true, current_pwm:Number(g('current_pwm')),
      zero_pwm:Number(g('zero_pwm')), sign:Number(g('sign')),
      us_per_deg:Number(g('us_per_deg')), min_pwm:Number(g('min_pwm')), max_pwm:Number(g('max_pwm')),
    };
  }
  return out;
}

document.getElementById('btn-scale-180').onclick=()=>{
  document.querySelectorAll('#servo-tbody [data-k="us_per_deg"]').forEach(el=>el.value='11.111');
};
document.getElementById('btn-scale-270').onclick=()=>{
  document.querySelectorAll('#servo-tbody [data-k="us_per_deg"]').forEach(el=>el.value='7.407');
};
document.getElementById('btn-save-cfg').onclick=async()=>{
  err.textContent='';
  try{
    const s=await api('/api/servo-cfg',{channels:collectServoCfg(),verified_by_operator:true});
    renderState(s);
  }catch(e){err.textContent=e.message;}
};

function buildSliders(s){
  const box=document.getElementById('angle-sliders');
  box.replaceChildren();
  const ang=s.fk.angles_deg;
  for(const j of JOINTS.slice(0,5)){
    const spec=Object.values(s.servo_cfg.channels).find(c=>c.joint===j);
    const en=(spec.enabled!==false);
    const val=ang[j]||0;
    const d1=(spec.min_pwm-spec.zero_pwm)/(spec.sign*spec.us_per_deg);
    const d2=(spec.max_pwm-spec.zero_pwm)/(spec.sign*spec.us_per_deg);
    const loDeg=Math.ceil(Math.min(d1,d2));
    const hiDeg=Math.floor(Math.max(d1,d2));
    const row=document.createElement('div');
    row.className='slider-row';
    if(!en)row.style.opacity='0.52';
    row.innerHTML=
      '<label style="font-size:.84rem">'+JLABELS[j]+(en?'':' (已禁用)')+'</label>'+
      '<input type="range" min="'+loDeg+'" max="'+hiDeg+'" step="1" value="'+val+'" data-ang-range="'+j+'"'+(en?'':' disabled')+'>'+
      '<input class="mono" type="number" min="'+loDeg+'" max="'+hiDeg+'" step="0.5" value="'+val+'" data-ang-num="'+j+'"'+(en?'':' disabled')+'>'+
      '<span class="mono" style="font-size:.78rem;color:var(--muted)" data-ang-pwm="'+j+'">'+(en?('P'+spec.current_pwm):'固定')+'</span>'+
      '<button class="small-btn" data-move-one="'+j+'"'+(en?'':' disabled')+'>'+(en?'单动':'禁用')+'</button>';
    const rng=row.querySelector('[data-ang-range]');
    const num=row.querySelector('[data-ang-num]');
    const pwmLbl=row.querySelector('[data-ang-pwm]');
    const sync=(v)=>{
      rng.value=v; num.value=v;
      const p=Math.round(spec.zero_pwm+spec.sign*Number(v)*spec.us_per_deg);
      pwmLbl.textContent='P'+p;
      updateLiveFkPreview();
    };
    rng.oninput=()=>sync(rng.value);
    num.oninput=()=>sync(num.value);
    row.querySelector('[data-move-one]').onclick=async()=>{
      err.textContent='';
      try{
        const dur=Number(document.getElementById('move-dur').value||800);
        const r=await api('/api/move-angles',{angles_deg:{[j]:Number(num.value||0)},duration_ms:dur});
        renderState(r.state);
        // 单动后自动刷新预览：杜绝旧帧错点（先作废旧画面/点击点，再取新帧）
        markPreviewStale('单动完成：正在自动刷新预览，刷新完成前禁止取点…');
        await runDetect();
      }catch(e){err.textContent=e.message;}
    };
    box.append(row);
  }
}

function currentSliderAngles(){
  const out={};
  for(const j of JOINTS.slice(0,5)){
    const el=document.querySelector('[data-ang-num="'+j+'"]');
    out[j]=el?Number(el.value||0):0;
  }
  return out;
}

function localFkMm(ang){
  const rad=d=>Number(d||0)*Math.PI/180;
  const yaw=rad(ang.base_yaw), sh=rad(ang.shoulder_pitch), el=rad(ang.elbow_pitch), wr=rad(ang.wrist_pitch), rl=rad(ang.wrist_roll);
  const mm=(A,B)=>{
    const C=[[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]];
    for(let i=0;i<4;i++)for(let j=0;j<4;j++)for(let k=0;k<4;k++)C[i][j]+=A[i][k]*B[k][j];
    return C;
  };
  const rz=a=>{const c=Math.cos(a),s=Math.sin(a);return [[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]];};
  const ry=a=>{const c=Math.cos(a),s=Math.sin(a);return [[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]];};
  const tz=d=>[[1,0,0,0],[0,1,0,0],[0,0,1,d],[0,0,0,1]];
  let T=mm(rz(yaw),tz(100));
  T=mm(T,mm(ry(sh),tz(105)));
  T=mm(T,mm(ry(el),tz(88)));
  T=mm(T,mm(ry(wr),tz(155)));
  T=mm(T,rz(rl));
  const sy=Math.hypot(T[0][0],T[1][0]);
  const r2d=180/Math.PI;
  let rx,rya,rza;
  if(sy>1e-6){rx=Math.atan2(T[2][1],T[2][2])*r2d;rya=Math.atan2(-T[2][0],sy)*r2d;rza=Math.atan2(T[1][0],T[0][0])*r2d;}
  else{rx=Math.atan2(-T[1][2],T[1][1])*r2d;rya=Math.atan2(-T[2][0],sy)*r2d;rza=0;}
  return {xyz_mm:[T[0][3],T[1][3],T[2][3]].map(v=>Number(v.toFixed(2))),rpy_deg:[rx,rya,rza].map(v=>Number(v.toFixed(2)))};
}

function updateLiveFkPreview(){
  const r=localFkMm(currentSliderAngles());
  fkXyz.textContent='['+r.xyz_mm.join(', ')+'] mm';
  fkRpy.textContent='['+r.rpy_deg.join(', ')+'] °';
}

document.getElementById('btn-move-pose').onclick=async()=>{
  err.textContent='';
  try{
    const dur=Number(document.getElementById('move-dur').value||1000);
    const r=await api('/api/move-angles',{angles_deg:currentSliderAngles(),duration_ms:dur});
    renderState(r.state);
    markPreviewStale('机械臂已移动到滑块姿态：正在自动刷新预览…');
    await runDetect();
  }catch(e){err.textContent=e.message;}
};

function markPreviewStale(msg){
  previewStale=true;
  clickPoint=null;
  if(btnHover)btnHover.disabled=true;
  resetGraspChain(msg||'画面刷新中…请稍候再点击取点');
  if(hoverInfo)hoverInfo.textContent=msg||'画面刷新中…请稍候再点击取点';
}

function clearClickPoint(msg){
  clickPoint=null;
  if(btnHover)btnHover.disabled=true;
  resetGraspChain(msg||'');
  if(clickBase)clickBase.textContent='点击画面任意点只读验算（不驱动电机）';
  if(hoverInfo&&msg)hoverInfo.textContent=msg;
}

function resetGraspChain(msg){
  graspPlan=null;
  setGraspStepButtons(false);
  if(graspStepLog&&msg)graspStepLog.textContent=msg;
}

function stopLive(){
  if(liveTimer){clearInterval(liveTimer);liveTimer=null;}
  const b=document.getElementById('btn-live');
  if(b){b.textContent='开启连续识别';b.classList.remove('primary');}
}

function hoverClearanceValue(){
  let v=hoverClearance?Number(hoverClearance.value):50;
  if(!isFinite(v)||v<30){v=30;if(hoverClearance)hoverClearance.value='30';}
  if(v>300){v=300;if(hoverClearance)hoverClearance.value='300';}
  return v;
}

function clampOffset(el,fallback){
  let v=el?Number(el.value):fallback;
  if(!isFinite(v))v=fallback;
  if(v<-50)v=-50;
  if(v>300)v=300;
  if(el)el.value=String(v);
  return v;
}

function clickZOffsetValue(){return clampOffset(clickZOffsetEl,30);}
function graspZOffsetValue(){return clampOffset(graspZOffsetEl,15);}
function preferredPitchValue(){
  const v=approachPitchEl?Number(approachPitchEl.value):180;
  return (isFinite(v)&&v>=115&&v<=185)?v:180;
}

function updatePlaneZHint(){
  const desk=(stateCache&&isFinite(Number(stateCache.desk_z_mm)))?Number(stateCache.desk_z_mm):-79.4;
  const co=clickZOffsetValue();
  const go=graspZOffsetValue();
  const pz=(desk+co).toFixed(1);
  const gz=(desk+go).toFixed(1);
  if(planeZHint){
    planeZHint.textContent='反投影 Z = '+pz+' mm · 抓心 Z = '+gz+' mm (桌面 '+desk.toFixed(1)+' mm)';
  }
  document.querySelectorAll('[data-h-preset]').forEach(b=>{
    const parts=(b.dataset.hPreset||'').split(',').map(Number);
    const active=(parts.length===2&&parts[0]===co&&parts[1]===go);
    b.classList.toggle('primary',active);
  });
  if(btnHover){
    btnHover.textContent='🎯 移到点击点正上方 +'+hoverClearanceValue()+' mm 悬停';
  }
}

document.querySelectorAll('[data-h-preset]').forEach(b=>b.onclick=()=>{
  const parts=(b.dataset.hPreset||'30,15').split(',').map(Number);
  if(clickZOffsetEl)clickZOffsetEl.value=String(parts[0]);
  if(graspZOffsetEl)graspZOffsetEl.value=String(parts[1]);
  updatePlaneZHint();
  clearClickPoint('目标高度已切换，请重新点击画面取点');
});
if(clickZOffsetEl)clickZOffsetEl.onchange=()=>{updatePlaneZHint();clearClickPoint('点击面高度已变更，请重新点击画面取点');};
if(graspZOffsetEl)graspZOffsetEl.onchange=()=>{updatePlaneZHint();resetGraspChain('抓心高度已变更，请重新生成分步计划');if(clickPoint)clickPoint.graspZOffsetMm=graspZOffsetValue();};
if(hoverClearance)hoverClearance.onchange=()=>{updatePlaneZHint();if(clickPoint)clearClickPoint('悬停余量已变更，请重新点击画面刷新悬停验算');};
if(approachPitchEl)approachPitchEl.onchange=()=>{if(clickPoint)clearClickPoint('夹爪倾角偏好已切换为 '+preferredPitchValue()+'°，请重新点击画面验算');};
updatePlaneZHint();

function renderHoverPlan(r){
  if(!r||!r.hover_target_xyz_mm){
    if(btnHover)btnHover.disabled=true;
    if(hoverInfo)hoverInfo.textContent='无法生成悬停目标';
    return;
  }
  const ok=Boolean(r.hover_ik&&r.hover_ik.reachable);
  const gAng=(r.hover_ik&&r.hover_ik.ground_angle_deg!=null)?r.hover_ik.ground_angle_deg:null;
  const tipOff=(r.tip_z_offset_mm!=null)?r.tip_z_offset_mm:0;
  if(hoverInfo){
    hoverInfo.textContent='悬停目标 ['+r.hover_target_xyz_mm.join(', ')+'] mm（余量 '+r.clearance_mm+
      ' mm · 指尖轴向偏置 '+tipOff+' mm'+(gAng!==null?(' · 夹爪与地面夹角 '+gAng+'°'):'')+
      '）· 4 轴 IK:'+(ok?'可达（可执行）':'超限，已拒绝执行');
  }
  if(btnHover)btnHover.disabled=!ok;
}

async function ensureFreshFrame(){
  // Wait for any in-flight detection, then take one brand-new frame so the clicked
  // pixel and the frame_id validated by the backend describe the same observation.
  while(busyDet)await new Promise(r=>setTimeout(r,60));
  await runDetect();
}

async function refreshPreview(){
  const ac=new AbortController();
  const tid=setTimeout(()=>ac.abort(),4000);
  try{
    const r=await fetch('/api/preview?t='+Date.now(),{cache:'no-store',signal:ac.signal});
    if(!r.ok)return;
    const blob=await r.blob();
    const url=URL.createObjectURL(blob);
    preview.onload=()=>{if(lastBlobUrl)URL.revokeObjectURL(lastBlobUrl);lastBlobUrl=url;};
    preview.src=url;
    previewStale=false;
  }catch(_){}
  finally{clearTimeout(tid);}
}

function renderDet(d){
  if(!d)return;
  lastDetFrameId=(d.frame_id===undefined||d.frame_id===null)?null:d.frame_id;
  if(d.detected){
    detStatus.textContent='已识别 HC070-3.75 (49 点) · frame_id='+(d.frame_id??'?');
    detQual.textContent=d.corners+' 点 · RMS '+d.rms_px.toFixed(3)+' px';
    detCam.textContent='['+d.tvec_mm.map(v=>v.toFixed(2)).join(', ')+'] mm';
  }else{
    detStatus.textContent='未检测到完整 7×7=49 圆点 · frame_id='+(d.frame_id??'?');
    detQual.textContent='0 点';
    detCam.textContent='—';
  }
}

async function runDetect(){
  if(busyDet)return;
  busyDet=true; err.textContent='';
  try{
    const d=await api('/api/detect',{board_type:'circles_7x7',pitch_mm:7.5});
    renderDet(d);
    await refreshPreview();
  }catch(e){err.textContent='相机识别失败：'+e.message;}
  finally{busyDet=false;}
}

document.getElementById('btn-detect').onclick=runDetect;
async function applyClickAt(u,v){
  if(previewStale){
    err.textContent='当前画面尚未刷新（机械臂刚移动过）。请等待自动刷新完成或点击“识别当前帧”后再取点。';
    return;
  }
  err.textContent='';
  // Freeze continuous recognition first: the clicked frame_id must stay valid for
  // the unlock-protected hover move, and a background refresh must not swap frames.
  stopLive();
  try{
    await ensureFreshFrame();
    const clr=hoverClearanceValue();
    const clickOff=clickZOffsetValue();
    const graspOff=graspZOffsetValue();
    const pitchDeg=preferredPitchValue();
    const r=await api('/api/pixel-to-base',{
      u_px:u,v_px:v,image_size:[640,480],clearance_mm:clr,
      click_z_offset_mm:clickOff,grasp_z_offset_mm:graspOff,
      preferred_pitch_deg:pitchDeg,
    });
    const b=r.projection.base_xyz_mm;
    const ok=r.ik_preview&&r.ik_preview.reachable?'可达':'超限';
    const gAng=(r.ik_preview&&r.ik_preview.ground_angle_deg!=null)?(' · 地面夹角 '+r.ik_preview.ground_angle_deg+'°'):'';
    clickBase.textContent='['+b.join(', ')+'] mm (点击面 +'+clickOff+' / 抓心 +'+graspOff+' mm) · 4轴IK:'+ok+gAng+' · frame_id='+(lastDetFrameId??'?');
    if(lastDetFrameId===null){
      clearClickPoint('当前帧没有 frame_id，无法安全悬停');
      return;
    }
    clickPoint={u:u,v:v,frameId:lastDetFrameId,clearanceMm:clr,clickZOffsetMm:clickOff,graspZOffsetMm:graspOff,pitchDeg:pitchDeg};
    renderHoverPlan(r);
    // A fresh click opens a new supervised grasp chain on this exact frame.
    resetGraspChain('已取点（frame_id='+lastDetFrameId+'，点击面 +'+clickOff+' / 抓心 +'+graspOff+' mm）。可点“生成分步计划”做受监督试抓。');
    if(btnGraspPlan)btnGraspPlan.disabled=false;
  }catch(e){clickBase.textContent='反算失败：'+e.message;clearClickPoint('取点失败，请重试');}
}
preview.onclick=async(ev)=>{
  const rect=preview.getBoundingClientRect();
  if(!rect.width||!rect.height)return;
  const u=(ev.clientX-rect.left)*(640/rect.width);
  const v=(ev.clientY-rect.top)*(480/rect.height);
  await applyClickAt(u,v);
};
document.getElementById('btn-live').onclick=(ev)=>{
  const b=ev.target;
  if(liveTimer){stopLive();}
  else{b.textContent='停止连续识别';b.classList.add('primary');previewStale=true;runDetect();liveTimer=setInterval(runDetect,650);}
};

// --- Plan 3: 8098 cube recognition + base-plane theta + mecanum orbit preview ---
const cubeColorEl=document.getElementById('cube-color');
const cubeModelEl=document.getElementById('cube-model');
const cubeHsvEl=document.getElementById('cube-hsv-fallback');
const btnCubePose=document.getElementById('btn-cube-pose');
const btnCubeFill=document.getElementById('btn-cube-fill');
const cubeImg=document.getElementById('cube-preview');
const cubeDet=document.getElementById('cube-det');
const cubeXy=document.getElementById('cube-xy');
const cubeTheta=document.getElementById('cube-theta');
const cubePlan=document.getElementById('cube-plan');
const cubeOut=document.getElementById('cube-out');
let lastCubePose=null, lastCubeBlobUrl=null;

function cubeOffsetValue(){
  const el=document.getElementById('click-z-offset');
  const v=el?Number(el.value):30;
  return Number.isFinite(v)?v:30;
}
async function refreshCubePreview(){
  try{
    const r=await fetch('/api/cube-pose-preview?t='+Date.now(),{cache:'no-store'});
    if(!r.ok)return;
    const blob=await r.blob();
    const url=URL.createObjectURL(blob);
    cubeImg.onload=()=>{if(lastCubeBlobUrl)URL.revokeObjectURL(lastCubeBlobUrl);lastCubeBlobUrl=url;};
    cubeImg.src=url;
  }catch(_){}
}
function renderCubePose(d){
  const det=d.detector||{};
  const src=det.source||'n/a';
  cubeDet.textContent=(det.ok?'✅ ':'⚠️ ')+'来源='+src+' · '+(det.reason||'—')+' · frame_id='+(d.frame_id??'?');
  const best=d.best;
  if(!best){
    cubeXy.textContent='—';cubeTheta.textContent='—';cubePlan.textContent='未识别到方块';
    btnCubeFill.disabled=true;cubeOut.textContent=JSON.stringify(det,null,2);return;
  }
  const xy=best.center_xy_mm||[];
  const th=best.theta_deg;
  const plan=best.plan||{};
  const xyz=best.center_xyz_mm||[];
  cubeXy.textContent=(xy.length===2)?('['+xy[0].toFixed(1)+', '+xy[1].toFixed(1)+'] mm · Z='+(xyz[2]??'—')+' mm'):'—';
  cubeTheta.textContent=(th==null)?('不可信（'+best.reason+'）'):(th.toFixed(2)+'° · 置信='+(best.yaw_confident?'是':'否')+' · 尺寸 '+JSON.stringify(best.box_size_mm||[])+' mm · 长宽比 '+(best.aspect_ratio??'—'));
  cubePlan.textContent=plan.summary_text||'—';
  btnCubeFill.disabled=!(xy.length===2);
  const lines=[];
  lines.push('检测来源: '+src+' · 模型 '+(det.model||'?')+' · 颜色 '+(det.color||'?')+' · 原始检测 '+((det.raw_count)??0)+' 个');
  (d.cubes||[]).forEach((c,i)=>{
    const p=c.plan||{};
    lines.push('#'+(i+1)+' '+(c.color||'?')+' θ='+(c.theta_deg==null?'n/a':c.theta_deg.toFixed(2)+'°')
      +' XY='+JSON.stringify(c.center_xy_mm)+' 置信='+(c.yaw_confident?'是':'否')
      +' 绕角='+(p.needs_orbit?'是':'否')+' 方向='+(p.orbit_direction||'-')
      +' 角度='+((p.orbit_angle_deg||0)).toFixed(1)+'° 半径='+((p.orbit_radius_mm||0)).toFixed(0)+' mm');
  });
  cubeOut.textContent=lines.join(String.fromCharCode(10));
}
async function runCubePose(){
  err.textContent='';
  btnCubePose.disabled=true;
  cubeOut.textContent='识别中，请稍候…';
  try{
    const d=await api('/api/cube-pose',{
      color:(cubeColorEl&&cubeColorEl.value)||'any',
      model:(cubeModelEl&&cubeModelEl.value)||'grasp320',
      allow_hsv_fallback:!!(cubeHsvEl&&cubeHsvEl.checked),
      click_z_offset_mm:cubeOffsetValue(),
    },25000);
    lastCubePose=d;
    renderCubePose(d);
    await refreshCubePreview();
  }catch(e){cubeOut.textContent='识别失败：'+e.message;}
  finally{btnCubePose.disabled=false;}
}
if(btnCubePose)btnCubePose.onclick=runCubePose;
if(btnCubeFill)btnCubeFill.onclick=async()=>{
  if(!lastCubePose||!lastCubePose.best)return;
  const det=lastCubePose.best.detection||{};
  const box=det.box_xywh;
  if(!box||box.length!==4){err.textContent='本帧没有可用的检测框，无法填入点击点。';return;}
  const cu=box[0]+box[2]/2;
  const cvp=box[1]+box[3]/2;
  await applyClickAt(cu,cvp);
  err.textContent='已把识别到的方块中心 ('+cu.toFixed(1)+', '+cvp.toFixed(1)+') 填入点击点（只读预演；悬停与分步仍需手动确认并解锁）。';
};

btnHover.onclick=async()=>{
  err.textContent='';
  if(!clickPoint){err.textContent='请先在画面中点击目标点，等待悬停预览显示“可达”。';return;}
  if(!document.getElementById('chk-onsite').checked){
    err.textContent='请先勾选上方“我已确认底盘固定、机械臂周围无碰撞且本人在现场监护”再悬停。';
    return;
  }
  if(!unlockToken){err.textContent='舵机未解锁：请先勾选安全确认并点击“解锁舵机控制”。';return;}
  const clr=hoverClearanceValue();
  const dur=Math.max(1000,Number(document.getElementById('move-dur').value||1000));
  btnHover.disabled=true;
  if(hoverInfo)hoverInfo.textContent='正在执行受监督 +'+clr+' mm 悬停验点（Esc 可急停）…';
  try{
    const r=await api('/api/hover-above-click',{
      u_px:clickPoint.u,v_px:clickPoint.v,image_size:[640,480],
      det_frame_id:clickPoint.frameId,clearance_mm:clr,duration_ms:dur,
      click_z_offset_mm:clickPoint.clickZOffsetMm,
      preferred_pitch_deg:clickPoint.pitchDeg,
    },20000);
    renderState(r.state);
    const hz=r.hover_target_xyz_mm||[];
    if(hoverInfo)hoverInfo.textContent='✅ 已悬停于 ['+hz.join(', ')+'] mm（余量 '+clr+
      ' mm，仅驱动 ID 0–3，未发送 #004）；正在刷新画面…';
    clearClickPoint(null);
    markPreviewStale('悬停完成：正在自动刷新预览，刷新完成前禁止取点…');
    await runDetect();
  }catch(e){err.textContent='悬停执行失败：'+e.message;btnHover.disabled=false;}
};

document.getElementById('btn-save-gripper').onclick=async()=>{
  err.textContent='';
  try{
    const s=await api('/api/gripper-cfg',{
      open_pwm:Number(document.getElementById('grip-open').value),
      close_pwm:Number(document.getElementById('grip-close').value),
      tip_z_offset_mm:Number(document.getElementById('grip-tipz').value),
    });
    renderState(s);
    if(hoverInfo)hoverInfo.textContent='夹爪标定已保存到 servo_calibration.json（HandEyeGraspBridge 同步读取）';
  }catch(e){err.textContent='夹爪标定保存失败：'+e.message;}
};

// --- 求解器对比预览 + 受监督分步试抓 -------------------------------------
const compareOut=document.getElementById('compare-out');
const graspStepLog=document.getElementById('grasp-step-log');
const graspSolverSel=document.getElementById('grasp-solver');
const btnGraspPlan=document.getElementById('btn-grasp-plan');
let graspPlan=null;
let graspStepEnabled=false;

function setGraspStepButtons(enabled){
  graspStepEnabled=Boolean(enabled);
  document.querySelectorAll('[data-grasp-stage]').forEach(b=>{b.disabled=!graspStepEnabled;});
  if(btnGraspPlan)btnGraspPlan.disabled=!clickPoint;
}

function fmtPwms(p){
  if(!p)return '—';
  return Object.keys(p).sort().map(k=>'#'+String(k).padStart(3,'0')+'→'+p[k]).join(' ');
}

document.getElementById('btn-compare-solvers').onclick=async()=>{
  err.textContent='';
  if(!clickPoint){compareOut.textContent='请先在画面中点击一个目标点，再对比三种求解器。';return;}
  try{
    const r=await api('/api/pixel-to-base',{
      u_px:clickPoint.u,v_px:clickPoint.v,image_size:[640,480],
      click_z_offset_mm:clickPoint.clickZOffsetMm,
      grasp_z_offset_mm:clickPoint.graspZOffsetMm,
      preferred_pitch_deg:clickPoint.pitchDeg,
      compare_solvers:true});
    const cmp=r.solver_comparison||{};
    const a=cmp.analytic||{};
    const o=cmp.onnx||{};
    const px=r.clicked_pixel||[Number(clickPoint.u.toFixed(1)),Number(clickPoint.v.toFixed(1))];
    const locB=r.localized_base_xyz_mm||(cmp.localization&&cmp.localization.base_xyz_mm)||(r.projection&&r.projection.base_xyz_mm)||[];
    const lines=[];
    lines.push('点击像素 ['+px.join(', ')+'] · 点击定位 '+
      JSON.stringify(locB)+' mm · 抓心 Z='+r.grasp_z_mm+' mm · desk_z='+r.desk_z_mm+' mm');
    lines.push('解析 IK: 可达='+a.reachable+' · 末端误差='+a.end_effector_error_mm+' mm · '+
      fmtPwms((a.grasp||{}).pwms));
    if(o.available){
      lines.push('ONNX 4 轴: 可达='+o.reachable+' · 末端误差='+o.end_effector_error_mm+' mm · '+
        fmtPwms((o.grasp||{}).pwms));
      const agr=cmp.agreement||{};
      lines.push('逐轴 PWM 差: '+(agr.pwm_by_channel?
        Object.keys(agr.pwm_by_channel).sort().map(k=>'ID'+k+':'+
          (agr.pwm_by_channel[k].delta===null?'—':agr.pwm_by_channel[k].delta)).join(' · '):'—'));
      lines.push('PWM 最大差 '+agr.pwm_delta_max+' tick · FK 误差差 '+agr.fk_err_delta_mm+
        ' mm · ID4 出现='+agr.id4_present);
    }else{
      lines.push('ONNX 4 轴不可用（已优雅降级为仅解析 IK）: '+(o.reason||'未找到模型文件'));
    }
    const o2=cmp.onnx_v2||{};
    if(o2.available){
      lines.push('onnx_v2 180°垂直优先: 可达='+o2.reachable+' · 末端误差='+o2.end_effector_error_mm+
        ' mm · 指尖轴向偏置='+o2.tip_axial_offset_mm+' mm · '+fmtPwms((o2.grasp||{}).pwms));
      const agr2=cmp.agreement||{};
      lines.push('onnx_v2 vs 解析 IK · PWM 最大差 '+agr2.v2_pwm_delta_max+
        ' tick · FK 误差差 '+agr2.v2_fk_err_delta_mm+' mm');
    }else{
      lines.push('onnx_v2 不可用: '+(o2.reason||'未找到模型文件'));
    }
    compareOut.textContent=lines.join('\n');
  }catch(e){compareOut.textContent='对比失败：'+e.message;}
};

async function generateGraspPlan(){
  err.textContent='';
  if(!clickPoint){graspStepLog.textContent='请先在画面中点击目标方块，再生成分步计划。';return;}
  if(previewStale){graspStepLog.textContent='画面尚未刷新，请等待自动刷新或先点“识别当前帧”。';return;}
  stopLive();
  try{
    await ensureFreshFrame();
    const clickOff=clickPoint.clickZOffsetMm;
    const graspOff=graspZOffsetValue();
    const pitchDeg=preferredPitchValue();
    clickPoint.graspZOffsetMm=graspOff;
    clickPoint.pitchDeg=pitchDeg;
    const r=await api('/api/grasp-plan',{
      u_px:clickPoint.u,v_px:clickPoint.v,image_size:[640,480],
      click_z_offset_mm:clickOff,grasp_z_offset_mm:graspOff,
      preferred_pitch_deg:pitchDeg,
      solver:graspSolverSel.value},20000);
    clickPoint.frameId=lastDetFrameId;
    graspPlan=r;
    const lines=[];
    lines.push('求解器='+r.solver+(r.fallback_used?(' （已回退，原因：'+r.fallback_reason+'）'):'')+
      ' · 可达='+r.reachable+(r.ground_angle_deg!=null?(' · 地面夹角='+r.ground_angle_deg+'°'):'')+
      ' · 点击帧 frame_id='+(lastDetFrameId??'?'));
    lines.push('点击投影 '+JSON.stringify(r.localization.base_xyz_mm)+' mm (面 +'+clickOff+' mm) · 抓心 Z='+
      r.grasp_z_mm+' mm (指尖轴向偏置 '+r.tip_z_offset_mm+' mm'+
      (r.fingertip_compensated?('，模型内补偿 '+r.tip_axial_offset_mm+' mm'):'')+')');
    lines.push('夹爪 张开 '+r.gripper_open_pwm+' / 闭合 '+r.gripper_close_pwm);
    for(const s of r.steps){
      lines.push('  ['+s.stage+'] '+s.duration_ms+' ms · '+fmtPwms(s.pwms));
    }
    lines.push('顺序：'+r.allowed_stages.join(' → ')+'（每步单独执行，单次 ≥ '+r.min_duration_ms+' ms）');
    graspStepLog.textContent=lines.join('\n');
    setGraspStepButtons(true);
  }catch(e){graspStepLog.textContent='生成抓取计划失败：'+e.message;setGraspStepButtons(false);}
}

btnGraspPlan.onclick=generateGraspPlan;

document.querySelectorAll('[data-grasp-stage]').forEach(b=>b.onclick=async()=>{
  err.textContent='';
  const stage=b.dataset.graspStage;
  if(!graspPlan||!clickPoint){err.textContent='请先生成受监督分步计划。';return;}
  if(!document.getElementById('chk-onsite').checked){
    err.textContent='请先勾选上方“我已确认底盘固定、机械臂周围无碰撞且本人在现场监护”。';return;}
  const dur=Math.max(900,Number(document.getElementById('move-dur').value||1000));
  const lines=[(graspStepLog.textContent||'').split('\n').slice(-30).join('\n')];
  try{
    const r=await api('/api/grasp-step',{
      u_px:clickPoint.u,v_px:clickPoint.v,stage:stage,duration_ms:dur,
      det_frame_id:clickPoint.frameId,solver:graspPlan.solver,image_size:[640,480],
      click_z_offset_mm:clickPoint.clickZOffsetMm,
      grasp_z_offset_mm:clickPoint.graspZOffsetMm,
      preferred_pitch_deg:clickPoint.pitchDeg,
    },20000);
    renderState(r.state);
    lines.push('✅ '+stage+' 完成 · '+r.command+' · 已执行 '+
      (r.grasp_chain.executed||[]).join(' → '));
    graspStepLog.textContent=lines.join('\n');
    if(stage==='open_gripper'){setGraspStepButtons(false);graspPlan=null;}
  }catch(e){
    lines.push('❌ '+stage+' 失败：'+e.message);
    graspStepLog.textContent=lines.join('\n');
    err.textContent=e.message;
  }
});

graspSolverSel.onchange=()=>{graspPlan=null;setGraspStepButtons(false);
  graspStepLog.textContent='求解器已切换为 '+graspSolverSel.value+'，请重新生成计划。';};

document.getElementById('btn-record').onclick=async()=>{
  err.textContent='';
  try{
    const r=await api('/api/record',{note:document.getElementById('sample-note').value||'',redetect:true});
    renderState(r.state);
    await refreshPreview();
  }catch(e){err.textContent=e.message;}
};

document.getElementById('btn-solve').onclick=async()=>{
  err.textContent='';
  try{
    await api('/api/solve',{});
    await loadState();
  }catch(e){err.textContent=e.message;}
};

document.getElementById('btn-reset').onclick=async()=>{
  err.textContent='';
  try{renderState(await api('/api/reset',{}));}catch(e){err.textContent=e.message;}
};

btnDownload.onclick=()=>{
  if(!latestResult)return;
  const blob=new Blob([JSON.stringify(latestResult,null,2)],{type:'application/json;charset=utf-8'});
  const url=URL.createObjectURL(blob);
  const a=document.createElement('a');
  a.href=url;a.download='eye_in_hand_result_'+(latestResult.session_id||'c26')+'.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};

function renderResult(res){
  latestResult=res;
  btnDownload.disabled=!res;
  resultKv.replaceChildren();
  if(!res){
    gateBanner.className='card gate-wait';
    gateBanner.textContent='尚未求解。请至少采集 4 组（建议 8–12 组）带不同旋转角度的姿态样本。';
    resultMat.hidden=true;
    return;
  }
  const g=res.stationary_board_gate;
  const c=res.ax_xb_consistency;
  if(g&&g.passed){
    gateBanner.className='card gate-pass';
    gateBanner.textContent='2–3 mm 静止板重合验收通过（PASS）· 中位 '+g.median_err_mm+' mm (≤2.0) · 最大 '+g.max_err_mm+' mm (≤3.0)';
  }else{
    gateBanner.className='card gate-fail';
    gateBanner.textContent='未达 2–3 mm 门禁（FAIL）· 中位 '+g.median_err_mm+' mm · 最大 '+g.max_err_mm+' mm（请检查五轴零位/方向、删掉异常点或补充大转角姿态）';
  }
  const add=(k,v)=>{
    const dt=document.createElement('dt');dt.textContent=k;
    const dd=document.createElement('dd');dd.className='mono';dd.textContent=v;
    resultKv.append(dt,dd);
  };
  add('T_cam2gripper 平移','['+res.translation_mm.join(', ')+'] mm');
  add('欧拉角 XYZ (deg)','['+res.euler_xyz_deg.join(', ')+']');
  add('AX=XB 残差','平移 '+c.median_trans_err_mm+'/'+c.max_trans_err_mm+' mm · 旋转 '+c.median_rot_err_deg+'/'+c.max_rot_err_deg+'°');
  add('静止标定板预测均值','['+g.mean_board_base_mm.join(', ')+'] mm');
  resultMat.textContent='T_cam2gripper (mm):\n'+res.T_cam2gripper_mm.map(r=>r.map(v=>v.toFixed(5).padStart(11)).join(' ')).join('\n');
  resultMat.hidden=false;
}

function renderState(s){
  stateCache=s;
  armStatus.textContent=(s.unlocked?'🟢 已解锁 · ':'🔒 已锁定 · ')+s.status_msg;
  hwBadge.className=s.hardware_mode?'badge warn':'badge';
  hwBadge.textContent=s.hardware_mode?'实机 STM32 串口模式':'模拟测试模式 (DemoWire)';
  const gc=s.gripper_cfg||{};
  const setGrip=(id,v)=>{const el=document.getElementById(id);if(el&&v!==undefined&&v!==null)el.value=v;};
  setGrip('grip-open',gc.open_pwm);setGrip('grip-close',gc.close_pwm);setGrip('grip-tipz',gc.tip_z_offset_mm);
  if(gc.tip_z_offset_mm!==undefined){
    const hc=document.getElementById('hover-clearance');
    if(hc&&!hc.value)hc.value='50';
  }
  if(s.intrinsics&&s.intrinsics.loaded){
    intrBadge.className='badge ok';
    intrBadge.textContent='640 内参就绪 · RMS '+s.intrinsics.rms_px+' px';
  }else{
    intrBadge.className='badge bad';
    intrBadge.textContent='内参缺失';
  }
  buildServoTable(s.servo_cfg);
  buildSliders(s);
  fkXyz.textContent='['+s.fk.xyz_mm.join(', ')+'] mm';
  fkRpy.textContent='['+s.fk.rpy_deg.join(', ')+'] °';

  document.getElementById('sample-cnt').textContent=(s.samples||[]).length+' 组';
  const errMap={};
  if(s.latest_result&&s.latest_result.stationary_board_gate){
    for(const p of s.latest_result.stationary_board_gate.per_sample)errMap[p.id]=p.err_mm;
  }
  const tb=document.getElementById('sample-tbody');
  tb.replaceChildren();
  for(const r of (s.samples||[])){
    const a5=JOINTS.slice(0,5).map(j=>Number(r.angles_deg[j]||0).toFixed(0)).join(',');
    const em=errMap[r.id]!=null?(errMap[r.id].toFixed(2)+' mm'):'—';
    const tr=document.createElement('tr');
    tr.innerHTML=
      '<td class="mono">'+r.id+'</td>'+
      '<td class="mono">'+a5+'</td>'+
      '<td class="mono">'+r.gripper_xyz_mm.map(v=>v.toFixed(1)).join(',')+'</td>'+
      '<td class="mono">'+r.cam_tvec_mm.map(v=>v.toFixed(1)).join(',')+'</td>'+
      '<td class="mono">'+r.rms_px.toFixed(2)+'</td>'+
      '<td class="mono">'+em+'</td>'+
      '<td><button class="small-btn" data-del="'+r.id+'">删</button></td>';
    tb.append(tr);
  }
  tb.querySelectorAll('[data-del]').forEach(b=>b.onclick=async()=>{
    err.textContent='';
    try{renderState(await api('/api/delete',{id:Number(b.dataset.del)}));}catch(e){err.textContent=e.message;}
  });
  const logTxt=(s.last_cmd_log&&s.last_cmd_log.length)?s.last_cmd_log.join('\n'):'—';
  for(const id of ['cmd-log','cmd-log-1']){
    const el=document.getElementById(id);
    if(el)el.textContent=logTxt;
  }
  if(s.latest_detection)renderDet(s.latest_detection);
  renderResult(s.latest_result);
  updatePlaneZHint();
}

async function loadState(){
  const r=await fetch('/api/state',{cache:'no-store'});
  renderState(await r.json());
}
loadState().catch(e=>{err.textContent=e.message;});
setInterval(async()=>{
  if(busyState)return;
  busyState=true;
  const ac=new AbortController();
  const tid=setTimeout(()=>ac.abort(),4000);
  try{
    const r=await fetch('/api/state',{cache:'no-store',signal:ac.signal});
    const s=await r.json();
    armStatus.textContent=(s.unlocked?'🟢 已解锁 · ':'🔒 已锁定 · ')+s.status_msg;
    const logTxt=(s.last_cmd_log&&s.last_cmd_log.length)?s.last_cmd_log.join('\n'):'—';
    for(const id of ['cmd-log','cmd-log-1']){
      const el=document.getElementById(id);
      if(el)el.textContent=logTxt;
    }
  }catch(_){}
  finally{clearTimeout(tid);busyState=false;}
},3000);
})();
</script></body></html>"""


def _js_constants():
    """JSON literals for the joint order/labels owned by the controller.

    Imported lazily so this presentation module stays a dependency leaf: the
    controller never imports the UI, and importing the UI alone cannot create a
    cycle (the constants are only needed when a page is actually rendered).
    """
    from calibration.arm_station_controller import JOINT_LABELS, JOINT_ORDER

    return (
        json.dumps(list(JOINT_ORDER)),
        json.dumps(JOINT_LABELS, ensure_ascii=False),
    )


def render_page():
    """Render the supervised arm station page with zero f-string escaping."""
    joints_json, labels_json = _js_constants()
    page = _PAGE_TEMPLATE
    page = page.replace('__SHARED_CSS__', SHARED_CSS)
    page = page.replace('__EXTRA_CSS__', EXTRA_CSS)
    page = page.replace('__JOINT_ORDER_JSON__', joints_json)
    page = page.replace('__JOINT_LABELS_JSON__', labels_json)
    return page
