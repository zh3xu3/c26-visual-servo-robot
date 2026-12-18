"""Standalone HTML/JS page for 640x480 Hand-Eye Calibration (HC070-3.75 Circle Grid + ChArUco)."""
from .pages import SHARED_CSS

HAND_EYE_EXTRA_CSS = """
.he-grid{display:grid;grid-template-columns:minmax(360px,1.22fr) minmax(340px,1fr);gap:16px;align-items:start}
@media(max-width:960px){.he-grid{grid-template-columns:1fr}}
.field-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:8px 0}
.field{display:flex;flex-direction:column;gap:4px}
.field label{font-size:.78rem;color:var(--muted)}
.field input,.field select{width:100%}
.pill-tabs{display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap}
.pill-tabs button.active{background:var(--accent);color:#0c231c;font-weight:650;border-color:var(--accent)}
.gate-pass{border-color:var(--accent);background:#10251e}
.gate-fail{border-color:var(--bad);background:#281414}
.gate-wait{border-color:var(--warn);background:#261f14}
.small-btn{padding:4px 8px;font-size:.78rem}
.mat{font-family:ui-monospace,monospace;font-size:.8rem;line-height:1.5;white-space:pre;overflow-x:auto}
.sop-list{margin:6px 0 0;padding-left:20px;color:#d6e2ec;line-height:1.68;font-size:.88rem}
.sop-list li{margin-bottom:5px}
.sop-tip{background:#101b24;border-left:3px solid var(--accent);padding:8px 12px;border-radius:6px;margin-top:8px;font-size:.84rem;color:#c7d8e5}
details summary{cursor:pointer;font-weight:650;color:var(--accent);list-style:none}
details summary::-webkit-details-marker{display:none}
"""


def hand_eye_page():
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>C26 · 640×480 手眼标定台（HC070-3.75）</title>
<style>{SHARED_CSS}{HAND_EYE_EXTRA_CSS}</style></head>
<body>
<header class="row" style="justify-content:space-between;margin-bottom:12px">
  <div>
    <a href="/">← 返回统一测试台总控</a>
    <h1>640×480 手眼标定台（支持 HC070-3.75 圆点板 / ChArUco）</h1>
    <p>复用 8092 原生 640×480 实时流与已验证 640 内参；默认已配置 <strong>HC070-3.75（7×7 圆点，圆心距 7.5 mm，中心圆点为原点）</strong>。</p>
  </div>
  <div class="row">
    <span class="badge ok" id="intr-badge">内参加载中…</span>
    <span class="badge warn">motion_enabled = false</span>
  </div>
</header>
<p id="err" class="err"></p>

<section class="card" style="border-color:var(--accent)">
  <details open>
    <summary>📋 现场手眼标定操作方案（HC070-3.75 7×7 圆点板 · 点击可折叠/展开）</summary>
    <ol class="sop-list">
      <li><strong>准备与尺寸核对</strong>：确认底盘已锁定不移动、顶部绿色徽章显示 <code>640 内参就绪</code>。拿尺子量一下 <code>HC070-3.75</code> <strong>最左圆心到最右圆心 = 45.0 mm</strong>（6 格 × 7.5 mm），并在板子上方边缘贴一小块胶带做朝向记号。</li>
      <li><strong>对焦与检测验证</strong>：把标定板放到机械臂工作区（距镜头 <strong>15–35 cm</strong>），点右侧 <strong>「开启连续识别」</strong>，确认画面上出现 <strong>49 个圆点连线 + 中心黄色圆环（第 4 行第 4 列，即坐标原点）+ 红绿蓝 XYZ 三轴</strong>，且重投影 <strong>RMS &lt; 0.8 px</strong>（若反光可微调灯位）。</li>
      <li><strong>方式 A（固定支架相机 → 标相机到基座 <code>T_cam2base</code>，最推荐）</strong>：
        <ul>
          <li>保持板子朝向不变，在桌面分散放置 <strong>5–6 个位置</strong>，再用积木/盒子垫高 30–50 mm 放置 <strong>3–4 个位置</strong>（共 8–10 组，<strong>切忌全放在同一桌面高度</strong>）。</li>
          <li>每个位置用直尺或机械臂末端轻触<strong>中心黄圈圆点</strong>，把该点在基座坐标系下的实测 <code>(X, Y, Z) mm</code> 填入表单，点 <strong>「识别并存为标定样本 (train)」</strong>。</li>
          <li>再额外选 <strong>3–5 个未用过的新位置/新高度</strong>，点 <strong>「识别并存为独立验收 (holdout)」</strong>。</li>
          <li>点 <strong>「一键求解并验收」</strong>：确认绿色横幅显示 <strong>PASS（中位 ≤ 2.0 mm、最大 ≤ 3.0 mm）</strong>；若某点残差异常，可直接点表格末尾「删」后重求。</li>
          <li><strong>现场抽检</strong>：求解通过后把标定板放到任意新位置，点「识别当前帧」，核对页面 <strong>「基座系预测 (mm)」</strong> 与尺子实测是否一致（≤ 2–3 mm），最后点 <strong>「下载结果 JSON」</strong> 归档。</li>
        </ul>
      </li>
      <li><strong>方式 B（眼在手上相机装在腕部 → Tsai-Lenz <code>AX=XB</code>）</strong>：切换下方模式为「眼在手上」，把 <code>HC070-3.75</code> <strong>固定粘在桌面上不动</strong>；移动机械臂到 <strong>8–12 个不同位置且带明显俯仰/偏航/横滚转角</strong> 的姿态，填入每组末端相对基座的 <code>(X, Y, Z, Roll, Pitch, Yaw)</code> 并存为 <code>train</code>，求解检查 <code>AX=XB</code> 平移 ≤ 3 mm、旋转 ≤ 1.5°。</li>
    </ol>
    <div class="sop-tip">
      <strong>小技巧：</strong>HC070-3.75 的原点设在<strong>最中间那个圆点（第 4 行第 4 列，画面黄圈处）</strong>，这样即使板子稍微歪一点，中心点坐标也完全不会因为旋转偏移，最方便和尺子或夹爪中心对齐！
    </div>
  </details>
</section>

<div class="he-grid">
  <div>
    <section class="card">
      <div class="row" style="justify-content:space-between;margin-bottom:8px">
        <h2 style="margin:0">实时画面与标定板位姿叠加</h2>
        <div class="row">
          <button class="primary" id="btn-detect">识别当前帧</button>
          <button id="btn-live">开启连续识别</button>
        </div>
      </div>
      <img id="preview" class="frame" alt="640x480 标定板识别叠加预览" style="aspect-ratio:4/3;object-fit:contain">
      <dl class="kv" style="margin-top:10px">
        <dt>识别状态</dt><dd id="det-status" class="mono">尚未识别（请将 HC070-3.75 标定板放入 15–35 cm 视野内）</dd>
        <dt>点数 / RMS</dt><dd id="det-quality" class="mono">—</dd>
        <dt>相机系原点 (mm)</dt><dd id="det-cam" class="mono">—</dd>
        <dt>基座系预测 (mm)</dt><dd id="det-base-pred" class="mono">—（求解后实时换算，用于现场抽检）</dd>
      </dl>
    </section>

    <section class="card" id="result-card">
      <div class="row" style="justify-content:space-between;margin-bottom:8px">
        <h2 style="margin:0">标定求解与 2–3 mm 验收门禁</h2>
        <div class="row">
          <button class="primary" id="btn-solve">一键求解并验收</button>
          <button id="btn-download" disabled>下载结果 JSON</button>
        </div>
      </div>
      <div id="gate-banner" class="card gate-wait" style="margin-bottom:10px;padding:10px 12px">
        尚未求解。请先采集标定样本（<code>train</code>）与独立验收样本（<code>holdout</code>）。
      </div>
      <dl class="kv" id="result-kv"></dl>
      <pre class="mat" id="result-mat" hidden></pre>
    </section>
  </div>

  <div>
    <section class="card">
      <h2>1. 标定板型号与标定模式</h2>
      <div class="field-grid" style="grid-template-columns:1.5fr 1fr">
        <div class="field">
          <label for="board-preset">标定板预设</label>
          <select id="board-preset">
            <option value="circles_7x7:7.5" selected>HC070-3.75（7×7 圆点 · 圆心距 7.5 mm · 推荐）</option>
            <option value="circles_7x7:6.25">HC070-3.125（7×7 圆点 · 圆心距 6.25 mm）</option>
            <option value="circles_7x7:5.0">HC050-2.5（7×7 圆点 · 圆心距 5.0 mm）</option>
            <option value="charuco_7x5:25.624">ChArUco 7×5 · 11" iPad Pro (25.624 mm)</option>
            <option value="charuco_7x5:25.194">ChArUco 7×5 · 11" iPad Air (25.194 mm)</option>
            <option value="charuco_7x5:25.0">ChArUco 7×5 · A4 打印板 (25.0 mm)</option>
          </select>
        </div>
        <div class="field">
          <label for="spacing-mm" id="spacing-label">圆心距 Pitch (mm)</label>
          <input id="spacing-mm" type="number" step="0.001" min="1" max="200" value="7.5">
        </div>
      </div>
      <div class="pill-tabs" style="margin-top:10px">
        <button id="mode-eth" class="active" type="button">固定相机 → 基座点对（2–3 mm 验收）</button>
        <button id="mode-eih" type="button">眼在手上 Tsai-Lenz（多姿态 AX=XB）</button>
      </div>
      <p id="mode-hint" style="margin:.2em 0 0;font-size:.84rem"></p>
    </section>

    <section class="card">
      <h2>2. 录入当前位置并采样本</h2>
      <p id="origin-tip" style="margin-top:0;font-size:.84rem">
        将 <strong>HC070-3.75 中心圆点（画面黄圈处，第 4 行第 4 列）</strong>对准基座坐标系已知位置，填入实测坐标后保存。
      </p>
      <div class="field-grid">
        <div class="field"><label for="in-x">X (mm)</label><input id="in-x" type="number" step="0.1" value="0"></div>
        <div class="field"><label for="in-y">Y (mm)</label><input id="in-y" type="number" step="0.1" value="0"></div>
        <div class="field"><label for="in-z">Z (mm)</label><input id="in-z" type="number" step="0.1" value="0"></div>
      </div>
      <div class="field-grid" id="rpy-row" hidden>
        <div class="field"><label for="in-roll">Roll (deg)</label><input id="in-roll" type="number" step="0.1" value="0"></div>
        <div class="field"><label for="in-pitch">Pitch (deg)</label><input id="in-pitch" type="number" step="0.1" value="0"></div>
        <div class="field"><label for="in-yaw">Yaw (deg)</label><input id="in-yaw" type="number" step="0.1" value="0"></div>
      </div>
      <div class="field" style="margin-bottom:10px">
        <label for="in-note">备注 / 高度或舵机 PWM（可选）</label>
        <input id="in-note" type="text" placeholder="例如：桌面左前 / 垫高40mm / 姿态1 PWM=...">
      </div>
      <div class="row">
        <button class="primary" id="btn-save-train">识别并存为标定样本 (train)</button>
        <button id="btn-save-holdout">识别并存为独立验收 (holdout)</button>
      </div>
    </section>

    <section class="card">
      <div class="row" style="justify-content:space-between;margin-bottom:8px">
        <h2 style="margin:0">3. 已采样本 <span id="sample-counts" class="badge">0 条</span></h2>
        <button id="btn-reset" class="small-btn">新建空会话</button>
      </div>
      <p style="margin:0 0 8px;font-size:.8rem">会话：<code id="session-id">—</code>（所有原图与 JSON 自动保存在树莓派）</p>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>#</th><th>分组</th><th>点数/RMS</th><th>相机 (mm)</th><th>基座/末端 (mm)</th><th>残差</th><th>操作</th></tr></thead>
          <tbody id="sample-tbody"></tbody>
        </table>
      </div>
    </section>
  </div>
</div>

<script>
(()=>{{'use strict';
const err=document.getElementById('err');
const preview=document.getElementById('preview');
const detStatus=document.getElementById('det-status');
const detQuality=document.getElementById('det-quality');
const detCam=document.getElementById('det-cam');
const detBasePred=document.getElementById('det-base-pred');
const intrBadge=document.getElementById('intr-badge');
const spacingInput=document.getElementById('spacing-mm');
const spacingLabel=document.getElementById('spacing-label');
const originTip=document.getElementById('origin-tip');
const presetSel=document.getElementById('board-preset');
const modeEthBtn=document.getElementById('mode-eth');
const modeEihBtn=document.getElementById('mode-eih');
const modeHint=document.getElementById('mode-hint');
const rpyRow=document.getElementById('rpy-row');
const btnSaveHoldout=document.getElementById('btn-save-holdout');
const tbody=document.getElementById('sample-tbody');
const countsEl=document.getElementById('sample-counts');
const sessionEl=document.getElementById('session-id');
const gateBanner=document.getElementById('gate-banner');
const resultKv=document.getElementById('result-kv');
const resultMat=document.getElementById('result-mat');
const btnDownload=document.getElementById('btn-download');

let currentMode='eye_to_hand';
let currentBoardType='circles_7x7';
let liveTimer=null;
let busyDetect=false;
let latestResult=null;
let lastBlobUrl=null;

async function ensureSession(force=false){{
  if(!force){{
    const ex=sessionStorage.getItem('c26hub');
    if(ex)return ex;
  }}
  sessionStorage.removeItem('c26hub');
  const r=await fetch('/api/session',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:'{{}}'}});
  const d=await r.json();
  if(!r.ok||!d.session)throw Error(d.error||'无法获取会话');
  sessionStorage.setItem('c26hub',d.session);
  return d.session;
}}

async function apiPost(path,body,retry=true){{
  const session=await ensureSession(false);
  const r=await fetch(path,{{
    method:'POST',
    headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify(Object.assign({{session}},body||{{}})),
  }});
  const d=await r.json().catch(()=>({{error:'bad response'}}));
  if(r.status===403&&retry&&(d.error==='bad_session'||d.error==='missing_session')){{
    await ensureSession(true);
    return apiPost(path,body,false);
  }}
  if(!r.ok)throw Error(d.error||('HTTP '+r.status));
  return d;
}}

function syncBoardUi(boardType,val){{
  currentBoardType=boardType;
  if(val!=null)spacingInput.value=val;
  if(boardType==='circles_7x7'){{
    spacingLabel.textContent='圆心距 Pitch (mm)';
    originTip.innerHTML='将 <strong>HC070-3.75 中心圆点（画面黄圈处，第 4 行第 4 列）</strong>对准基座坐标系已知位置，填入实测坐标后保存。';
  }}else{{
    spacingLabel.textContent='ChArUco 方格边长 (mm)';
    originTip.innerHTML='将 <strong>ChArUco 标定板原点（坐标轴交点）</strong>对准基座坐标系已知位置，填入实测坐标后保存。';
  }}
}}

presetSel.onchange=()=>{{
  const [btype,val]=presetSel.value.split(':');
  syncBoardUi(btype,Number(val));
}};

function boardParams(){{
  const v=Number(spacingInput.value);
  return currentBoardType==='circles_7x7'
    ?{{board_type:'circles_7x7',pitch_mm:v}}
    :{{board_type:'charuco_7x5',square_mm:v}};
}}

function setMode(m){{
  currentMode=m;
  const isEih=(m==='eye_in_hand');
  modeEthBtn.classList.toggle('active',!isEih);
  modeEihBtn.classList.toggle('active',isEih);
  rpyRow.hidden=!isEih;
  btnSaveHoldout.hidden=isEih;
  modeHint.textContent=isEih
    ?'把标定板固定在桌上，移动机械臂末端到 8–12 个带不同转角（俯仰/偏航/横滚）的姿态，输入末端相对基座的 (X,Y,Z,R,P,Y) 后抓拍。'
    :'桌面分散采 5–6 个位置 + 垫高 30–50 mm 采 3–4 个位置作为 train，另采 3–5 组新点作为 holdout 独立验收（中位 ≤2.0 mm、最大 ≤3.0 mm）。';
}}
modeEthBtn.onclick=()=>setMode('eye_to_hand');
modeEihBtn.onclick=()=>setMode('eye_in_hand');
setMode('eye_to_hand');

async function refreshPreview(){{
  try{{
    const r=await fetch('/api/hand-eye/preview?t='+Date.now(),{{cache:'no-store'}});
    if(!r.ok)return;
    const blob=await r.blob();
    const url=URL.createObjectURL(blob);
    preview.onload=()=>{{if(lastBlobUrl)URL.revokeObjectURL(lastBlobUrl);lastBlobUrl=url;}};
    preview.src=url;
  }}catch(_){{}}
}}

function renderDetection(d){{
  if(!d)return;
  if(d.detected){{
    const tag=d.board_type==='circles_7x7'?'7×7 圆点板':'ChArUco';
    detStatus.textContent='已识别 ('+tag+') · frame_id='+(d.frame_id??'?')+' · 帧龄 '+((d.frame_age_s||0)*1000).toFixed(0)+' ms';
    detQuality.textContent=d.corners+' 个点 · 重投影 RMS '+d.rms_px.toFixed(3)+' px';
    detCam.textContent='['+d.tvec_mm.map(v=>v.toFixed(2)).join(', ')+'] mm';
    detBasePred.textContent=d.predicted_base_mm
      ?('['+d.predicted_base_mm.map(v=>v.toFixed(2)).join(', ')+'] mm')
      :'—（求解后实时显示）';
  }}else{{
    const need=currentBoardType==='circles_7x7'?'需完整露出 7×7=49 个圆点':'需 ≥6 个 ChArUco 角点';
    detStatus.textContent='未检测到标定板（'+need+'）· frame_id='+(d.frame_id??'?');
    detQuality.textContent='0 点';
    detCam.textContent='—';
    detBasePred.textContent='—';
  }}
}}

function renderResult(res){{
  latestResult=res;
  btnDownload.disabled=!res;
  resultKv.replaceChildren();
  if(!res){{
    gateBanner.className='card gate-wait';
    gateBanner.textContent='尚未求解。请先采集标定样本（train）与独立验收样本（holdout）。';
    resultMat.hidden=true;
    return;
  }}
  const addKv=(k,v)=>{{
    const dt=document.createElement('dt');dt.textContent=k;
    const dd=document.createElement('dd');dd.className='mono';dd.textContent=v;
    resultKv.append(dt,dd);
  }};
  if(res.mode==='eye_to_hand'){{
    const g=res.holdout_gate;
    if(g&&g.passed){{
      gateBanner.className='card gate-pass';
      gateBanner.textContent='2–3 mm 独立验收通过（PASS）· 中位误差 '+g.median_err_mm+' mm (≤2.0) · 最大误差 '+g.max_err_mm+' mm (≤3.0)';
    }}else if(g&&!g.passed){{
      gateBanner.className='card gate-fail';
      gateBanner.textContent='独立验收未达标（FAIL）· 中位 '+g.median_err_mm+' mm · 最大 '+g.max_err_mm+' mm（请检查圆心距、样本残差或补采不同高度点）';
    }}else{{
      gateBanner.className='card gate-wait';
      gateBanner.textContent='已完成标定拟合（训练中位 '+res.train_fit.median_err_mm+' mm / 最大 '+res.train_fit.max_err_mm+' mm）。'+(res.holdout_note||'');
    }}
    addKv('平移 (mm)','['+res.translation_mm.join(', ')+']');
    addKv('欧拉角 XYZ (deg)','['+res.euler_xyz_deg.join(', ')+']');
    addKv('训练集拟合 (mm)','中位 '+res.train_fit.median_err_mm+' · 最大 '+res.train_fit.max_err_mm+' ('+res.train_count+' 组)');
    if(g)addKv('独立验收 (mm)','中位 '+g.median_err_mm+' · p95 '+g.p95_err_mm+' · 最大 '+g.max_err_mm+' ('+g.samples+' 组)');
    resultMat.textContent='T_cam2base (mm):\\n'+res.T_cam2base_mm.map(r=>r.map(v=>v.toFixed(5).padStart(11)).join(' ')).join('\\n');
    resultMat.hidden=false;
  }}else{{
    const c=res.ax_xb_consistency;
    gateBanner.className=(c.max_trans_err_mm<=3.0)?'card gate-pass':'card gate-wait';
    gateBanner.textContent='Tsai-Lenz 求解完成（'+res.train_count+' 组姿态）· AX=XB 平移中位 '+c.median_trans_err_mm+' mm / 最大 '+c.max_trans_err_mm+' mm · 旋转中位 '+c.median_rot_err_deg+'°';
    addKv('T_cam2gripper 平移','['+res.translation_mm.join(', ')+'] mm');
    addKv('欧拉角 XYZ (deg)','['+res.euler_xyz_deg.join(', ')+']');
    addKv('AX=XB 一致性','平移 '+c.median_trans_err_mm+'/'+c.max_trans_err_mm+' mm · 旋转 '+c.median_rot_err_deg+'/'+c.max_rot_err_deg+'°');
    resultMat.textContent='T_cam2gripper (mm):\\n'+res.T_cam2gripper_mm.map(r=>r.map(v=>v.toFixed(5).padStart(11)).join(' ')).join('\\n');
    resultMat.hidden=false;
  }}
}}

function renderState(s){{
  sessionEl.textContent=s.session_id||'—';
  countsEl.textContent='总 '+s.counts.total+' · train '+s.counts.train+' · holdout '+s.counts.holdout;
  if(s.intrinsics&&s.intrinsics.loaded){{
    intrBadge.className='badge ok';
    intrBadge.textContent='640 内参就绪 · RMS '+s.intrinsics.rms_px+' px';
  }}else{{
    intrBadge.className='badge bad';
    intrBadge.textContent='内参缺失: '+((s.intrinsics&&s.intrinsics.error)||'');
  }}
  const errById={{}};
  if(s.latest_result){{
    for(const e of ((s.latest_result.train_fit&&s.latest_result.train_fit.per_sample)||[]))errById[e.id]=e.err_mm;
    for(const e of (s.latest_result.holdout_per_sample||[]))errById[e.id]=e.err_mm;
  }}
  tbody.replaceChildren();
  for(const row of (s.samples||[])){{
    const tr=document.createElement('tr');
    const em=errById[row.id]!=null?(errById[row.id].toFixed(2)+' mm'):'—';
    tr.innerHTML=
      '<td class="mono">'+row.id+'</td>'+
      '<td><button class="small-btn" data-toggle="'+row.id+'">'+row.split+'</button></td>'+
      '<td class="mono">'+row.corners+' / '+row.rms_px.toFixed(2)+'</td>'+
      '<td class="mono">'+row.cam_tvec_mm.map(v=>v.toFixed(1)).join(', ')+'</td>'+
      '<td class="mono">'+row.base_xyz_mm.map(v=>v.toFixed(1)).join(', ')+'</td>'+
      '<td class="mono">'+em+'</td>'+
      '<td><button class="small-btn" data-del="'+row.id+'">删</button></td>';
    tbody.append(tr);
  }}
  tbody.querySelectorAll('[data-toggle]').forEach(b=>b.onclick=async()=>{{
    err.textContent='';
    try{{renderState(await apiPost('/api/hand-eye/toggle-split',{{id:Number(b.dataset.toggle)}}));}}
    catch(e){{err.textContent=e.message;}}
  }});
  tbody.querySelectorAll('[data-del]').forEach(b=>b.onclick=async()=>{{
    err.textContent='';
    try{{renderState(await apiPost('/api/hand-eye/delete',{{id:Number(b.dataset.del)}}));}}
    catch(e){{err.textContent=e.message;}}
  }});
  if(s.latest_detection)renderDetection(s.latest_detection);
  renderResult(s.latest_result);
}}

async function runDetect(){{
  if(busyDetect)return;
  busyDetect=true;
  err.textContent='';
  try{{
    const d=await apiPost('/api/hand-eye/detect',boardParams());
    renderDetection(d);
    await refreshPreview();
  }}catch(e){{err.textContent='识别失败：'+e.message;}}
  finally{{busyDetect=false;}}
}}

document.getElementById('btn-detect').onclick=runDetect;
document.getElementById('btn-live').onclick=(ev)=>{{
  const b=ev.target;
  if(liveTimer){{
    clearInterval(liveTimer);liveTimer=null;b.textContent='开启连续识别';b.classList.remove('primary');
  }}else{{
    b.textContent='停止连续识别';b.classList.add('primary');
    runDetect();
    liveTimer=setInterval(runDetect,650);
  }}
}};

async function saveSample(split){{
  err.textContent='';
  try{{
    const payload=Object.assign({{
      mode:currentMode,
      split,
      redetect:true,
      x_mm:Number(document.getElementById('in-x').value||0),
      y_mm:Number(document.getElementById('in-y').value||0),
      z_mm:Number(document.getElementById('in-z').value||0),
      roll_deg:Number(document.getElementById('in-roll').value||0),
      pitch_deg:Number(document.getElementById('in-pitch').value||0),
      yaw_deg:Number(document.getElementById('in-yaw').value||0),
      note:document.getElementById('in-note').value||'',
    }},boardParams());
    const res=await apiPost('/api/hand-eye/sample',payload);
    renderState(res.state);
    await refreshPreview();
  }}catch(e){{err.textContent='保存样本失败：'+e.message;}}
}}

document.getElementById('btn-save-train').onclick=()=>saveSample('train');
document.getElementById('btn-save-holdout').onclick=()=>saveSample('holdout');

document.getElementById('btn-solve').onclick=async()=>{{
  err.textContent='';
  try{{
    await apiPost('/api/hand-eye/solve',{{mode:currentMode}});
    const st=await (await fetch('/api/hand-eye/state',{{cache:'no-store'}})).json();
    renderState(st);
  }}catch(e){{err.textContent='求解失败：'+e.message;}}
}};

btnDownload.onclick=()=>{{
  if(!latestResult)return;
  const blob=new Blob([JSON.stringify(latestResult,null,2)],{{type:'application/json;charset=utf-8'}});
  const url=URL.createObjectURL(blob);
  const a=document.createElement('a');
  a.href=url;a.download='hand_eye_result_'+(latestResult.session_id||'c26')+'.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}};

document.getElementById('btn-reset').onclick=async()=>{{
  err.textContent='';
  try{{renderState(await apiPost('/api/hand-eye/reset',{{mode:currentMode}}));}}
  catch(e){{err.textContent=e.message;}}
}};

(async()=>{{
  try{{
    const r=await fetch('/api/hand-eye/state',{{cache:'no-store'}});
    const s=await r.json();
    const bt=s.board_type||'circles_7x7';
    const sp=(bt==='circles_7x7')?(s.pitch_mm||7.5):(s.square_mm||25.624);
    syncBoardUi(bt,sp);
    const key=bt+':'+sp;
    for(const opt of presetSel.options){{if(opt.value===key)presetSel.value=key;}}
    if(s.mode)setMode(s.mode);
    renderState(s);
    await runDetect();
  }}catch(e){{err.textContent=e.message;}}
}})();
}})();
</script></body></html>"""
