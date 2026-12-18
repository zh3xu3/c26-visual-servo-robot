"""HTML for the hub home and the per-module panels.

Pages are generated from the catalogue, so a module's title, port and the exact
list of actions always match the manifest. Each page talks only to same-origin
routes under ``/tests/<module>/``; the hub proxies those to the module's own
loopback listener. The browser is never told a Pi port it could type.

The "门户联动" section is the one exception, and it is deliberately not a proxy:
two *separate* supervised consoles (8095 arm station, 8099 auto-grasp) are only
linked to and probed read-only through ``GET /api/portal`` -> ``GET /healthz``.
They keep their own ports and their own SSH forward; nothing is forwarded here.
"""
import html

from . import catalog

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

STATE_TEXT = {
    'external': '已部署（复用）', 'running': '运行中', 'stopped': '未启动',
    'fault': '异常', 'conflict': '端口冲突', 'embedded': '随总控提供',
    'unknown': '未知',
}
STATE_CSS = {'running': 'ok', 'external': 'ok', 'embedded': 'ok',
             'fault': 'bad', 'conflict': 'bad'}


def _badge(state):
    return (f'<span class="badge {STATE_CSS.get(state, "warn")}">'
            f'{STATE_TEXT.get(state, state)}</span>')


def _portal_card(console):
    """One separate supervised console: fixed port, read-only state, jump link.

    Every value here is server-owned: the port comes from the server constant,
    the state is filled in by ``/api/portal`` (a ``GET /healthz`` probe) and the
    link host is derived from the request ``Host`` header, never from the page.
    """
    console_id = html.escape(str(console['id']), quote=True)
    fields = ''.join(
        f'<dt>{html.escape(str(field))}</dt>'
        f'<dd class="mono" data-healthz="{console_id}:'
        f'{html.escape(str(field), quote=True)}">—</dd>'
        for field in (console.get('fields') or ()))
    url = str(console.get('url') or '')
    if url.startswith(('http://', 'https://')):
        jump = (f'<a class="btn primary" data-portal-link="{console_id}"'
                f' href="{html.escape(url, quote=True)}"'
                f' target="_blank" rel="noopener noreferrer">打开控制台</a>')
    else:                                 # never emit a non-http jump target
        jump = (f'<span class="badge bad" data-portal-link="{console_id}">'
                f'链接不可用</span>')
    return f"""
<article class="card" data-portal="{console_id}">
  <div class="row" style="justify-content:space-between">
    <h2>{html.escape(str(console['title']))}</h2>
    <span data-portal-state="{console_id}"><span class="badge warn">探测中…</span></span>
  </div>
  <p>{html.escape(str(console['summary']))}</p>
  <dl class="kv">
    <dt>控制台端口</dt><dd class="mono">{int(console['port'])}</dd>
    <dt>探针</dt><dd data-portal-detail="{console_id}">GET /healthz（只读）</dd>
    {fields}
  </dl>
  <div class="row" style="margin-top:12px">
    {jump}
  </div>
</article>"""


def _portal_section(consoles):
    if not consoles:
        return ''
    cards = ''.join(_portal_card(console) for console in consoles)
    return f"""
<section class="card" id="portal" style="margin-top:12px">
  <div class="row" style="justify-content:space-between">
    <h2 style="margin:0">门户联动 · 独立受监督控制台（只读探针）</h2>
    <span class="badge">仅 GET /healthz · 不代理写入/运动</span>
  </div>
  <p>下面两个控制台是各自独立运行、各自需要现场监督的台位，<strong>不属于 8100
  同源转发</strong>：总控只用 <code>GET /healthz</code> 显示它们是否在线，绝不转发任何
  写入或运动请求。跳转链接按当前访问主机拼成 <code>http://&lt;host&gt;:端口/</code>，
  直接打开需要为该端口单独建立 SSH 转发（与 8100 的转发互相独立）。</p>
  <div class="grid">{cards}</div>
</section>"""


def _actions(module):
    if module.kind == 'external':
        links = []
        if module.id == 'capture':
            links.append(f'<a class="btn primary" href="/tests/{module.id}/operator">打开操作页</a>')
        elif module.id == 'camera':
            links.append(f'<a class="btn" href="/tests/{module.id}/frame" target="_blank">查看最新帧</a>')
        links.append(f'<a class="btn" href="/tests/{module.id}/status" target="_blank">状态 JSON</a>')
        return ''.join(links)
    if module.kind == 'embedded':
        return '<span class="badge">随总控提供，无需单独启动</span>'
    extra = (f'<a class="btn primary" href="/tests/{module.id}/operator">打开操作页</a>'
             if module.id == 'chassis' else '')
    return (f'<button class="primary" data-action="start">启动服务</button>'
            f'<button data-action="stop">停止服务</button>'
            f'{extra}'
            f'<a class="btn" href="/api/logs?module={module.id}&amp;lines=200" target="_blank">查看日志</a>')


def home_page(modules, consoles=()):
    cards = []
    for module in modules:
        managed = module.get('kind') == 'managed' or bool(module.get('unit'))
        controls = []
        if managed:
            controls.append(f'<button class="primary" data-start="{module["id"]}">启动</button>')
            controls.append(f'<button data-stop="{module["id"]}">停止</button>')
        if module['id'] in ('chassis', 'capture'):
            controls.append(
                f'<a class="btn primary" href="/tests/{module["id"]}/operator">打开操作页</a>'
            )
            controls.append(f'<a class="btn" href="{module["url"]}">模块管理页</a>')
        else:
            controls.append(f'<a class="btn primary" href="{module["url"]}">打开测试页</a>')
        if managed:
            controls.append(f'<button data-logs="{module["id"]}">查看日志</button>')
        cards.append(f"""
<article class="card" data-module="{module['id']}">
  <div class="row" style="justify-content:space-between">
    <h2>{module['title']}</h2><span data-badge="{module['id']}">{_badge(module['state'])}</span>
  </div>
  <p>{module['summary']}</p>
  <dl class="kv">
    <dt>后端端口</dt><dd class="mono">{module['port']}</dd>
    <dt>服务</dt><dd><code>{module['unit'] or '—（复用/内嵌服务）'}</code></dd>
    <dt>监听</dt><dd data-listen="{module['id']}">{module['health']['detail']}</dd>
  </dl>
  <div class="row" style="margin-top:12px">
    {''.join(controls)}
  </div>
  <pre data-logbox="{module['id']}" hidden></pre>
</article>""")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>C26 树莓派统一测试台</title><style>{SHARED_CSS}</style></head>
<body>
<header class="row" style="justify-content:space-between">
  <div><h1>C26 树莓派统一测试台</h1>
  <p>无动力测试：轮组使用假串口、机械臂只做离线回放、板端诊断只读。
  入口 <code>http://127.0.0.1:8100/</code>，所有子页面走
  <code>/tests/&lt;模块&gt;/</code>，浏览器只访问 8100。</p></div>
  <span class="badge warn">motion_enabled = false</span>
</header>
<p id="err" class="err"></p>
<section class="card" style="margin-top:12px;border-color:var(--accent)">
  <div class="row" style="justify-content:space-between">
    <div>
      <h2 style="margin:0">640×480 手眼标定台（ChArUco 7×5）</h2>
      <p style="margin:.3em 0 0">复用 8092 实时 640×480 画面与已验证 640 内参，支持固定相机点对标定（2–3 mm 独立验收）与眼在手上 Tsai-Lenz 求解。</p>
    </div>
    <a class="btn primary" href="/calibration/hand-eye/">打开手眼标定台</a>
  </div>
</section>{_portal_section(consoles)}
<main class="grid" style="margin-top:16px">{''.join(cards)}</main>
<section class="card">
  <div class="row" style="justify-content:space-between">
    <h2>测试报告下载</h2>
    <button id="refresh-reports">刷新列表</button>
  </div>
  <p id="reports-empty" style="margin:.4em 0">正在读取报告列表…</p>
  <ul id="reports-list" style="margin:6px 0 0;padding-left:18px"></ul>
</section>
<section class="card">
  <h2>统一入口说明</h2>
  <p>首页只映射固定清单中的模块；服务通过 <code>systemctl --user</code> 启动。
  端口被占用时显示冲突并保留现有进程，重复启动返回当前状态。
  页面不接受任意命令、路径、地址或端口。总控只转发 8100，其它 Pi 端口不经浏览器直连。</p>
</section>
<script>
(()=>{{'use strict';
const err=document.getElementById('err');
const STATE_TEXT={STATE_TEXT!r};
const STATE_CSS={STATE_CSS!r};
async function ensure(force=false){{
  if(!force){{
    const existing=sessionStorage.getItem('c26hub');
    if(existing)return existing;
  }}
  sessionStorage.removeItem('c26hub');
  const r=await fetch('/api/session',{{method:'POST',
    headers:{{'Content-Type':'application/json'}},body:'{{}}'}});
  const d=await r.json();
  if(!r.ok||!d.session)throw Error(d.error||('会话获取失败 HTTP '+r.status));
  sessionStorage.setItem('c26hub',d.session);
  return d.session;
}}
async function control(path,id,retry=true){{
  const s=await ensure(false);
  const r=await fetch(path,{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify({{session:s,module:id}})}});
  const d=await r.json().catch(()=>({{error:'bad response'}}));
  if(r.status===403&&retry&&(d.error==='bad_session'||d.error==='missing_session')){{
    await ensure(true);
    return control(path,id,false);
  }}
  if(!r.ok)throw Error((d.detail?d.detail+': ':'')+(d.error||('HTTP '+r.status)));
  return d;
}}
async function refreshModules(){{
  try{{
    const d=await (await fetch('/api/modules',{{cache:'no-store'}})).json();
    document.title='C26 测试台 · '+d.modules.length+' 个模块';
    for(const m of d.modules){{
      const b=document.querySelector('[data-badge="'+m.id+'"]');
      if(b){{
        const cls=STATE_CSS[m.state]||'warn';
        const txt=STATE_TEXT[m.state]||m.state;
        b.innerHTML='<span class="badge '+cls+'">'+txt+'</span>';
      }}
      const l=document.querySelector('[data-listen="'+m.id+'"]');
      if(l&&m.health)l.textContent=m.health.detail||'—';
    }}
  }}catch(_){{}}
}}
const PORTAL_TEXT={{online:'在线',offline:'离线',error:'异常'}};
const PORTAL_CSS={{online:'ok',offline:'warn',error:'bad'}};
function portalValue(v){{
  if(v===true)return 'true';
  if(v===false)return 'false';
  if(v===null||v===undefined)return '—';
  if(typeof v==='object')return JSON.stringify(v);
  return String(v);
}}
async function refreshPortal(){{
  try{{
    const r=await fetch('/api/portal',{{cache:'no-store'}});
    const d=await r.json();
    for(const c of (d.consoles||[])){{
      const badge=document.querySelector('[data-portal-state="'+c.id+'"]');
      if(badge){{
        badge.innerHTML='<span class="badge '+(PORTAL_CSS[c.state]||'warn')+'">'+
          (PORTAL_TEXT[c.state]||c.state)+'</span>';
      }}
      const detail=document.querySelector('[data-portal-detail="'+c.id+'"]');
      if(detail){{
        detail.textContent=c.state==='online'
          ?('HTTP '+c.http_status+' · GET /healthz')
          :((c.error||'不可用')+(c.http_status?(' · HTTP '+c.http_status):''));
      }}
      const link=document.querySelector('[data-portal-link="'+c.id+'"]');
      if(link&&c.url)link.href=c.url;
      const card=document.querySelector('[data-portal="'+c.id+'"]');
      if(card){{
        card.querySelectorAll('[data-healthz]').forEach(el=>{{
          const key=el.getAttribute('data-healthz').split(':').slice(1).join(':');
          el.textContent=portalValue((c.healthz||{{}})[key]);
        }});
      }}
    }}
  }}catch(_){{}}
}}
async function refreshReports(){{
  const list=document.getElementById('reports-list');
  const empty=document.getElementById('reports-empty');
  list.replaceChildren();
  try{{
    const r=await fetch('/api/reports',{{cache:'no-store'}});
    const d=await r.json();
    const items=d.reports||[];
    if(!items.length){{empty.textContent='暂无可下载报告。';return;}}
    empty.textContent='共 '+items.length+' 份报告（按最新排序）：';
    for(const it of items){{
      const li=document.createElement('li');
      const a=document.createElement('a');
      a.href='/api/report?name='+encodeURIComponent(it.name);
      a.textContent=it.name;
      const meta=document.createElement('span');
      meta.style.color='var(--muted)';
      meta.textContent='  ('+(it.bytes||0)+' B · '+(it.mtime_utc||'')+')';
      li.append(a,meta);
      list.append(li);
    }}
  }}catch(e){{empty.textContent='读取报告列表失败: '+e.message;}}
}}
document.querySelectorAll('[data-start]').forEach(b=>b.onclick=async()=>{{
  const id=b.dataset.start;err.textContent='';b.disabled=true;
  try{{const r=await control('/api/start',id);
    err.textContent=id+': '+r.result+(r.detail?(' ('+r.detail+')'):'');}}
  catch(e){{err.textContent=id+': '+e.message}}
  finally{{b.disabled=false;await refreshModules();}}
}});
document.querySelectorAll('[data-stop]').forEach(b=>b.onclick=async()=>{{
  const id=b.dataset.stop;err.textContent='';b.disabled=true;
  try{{const r=await control('/api/stop',id);err.textContent=id+': '+r.result;}}
  catch(e){{err.textContent=id+': '+e.message}}
  finally{{b.disabled=false;await refreshModules();}}
}});
document.querySelectorAll('[data-logs]').forEach(b=>b.onclick=async()=>{{
  const id=b.dataset.logs,box=document.querySelector('[data-logbox="'+id+'"]');
  box.hidden=false;box.textContent='加载中…';
  try{{
    const r=await fetch('/api/logs?module='+encodeURIComponent(id)+'&lines=200');
    if(r.ok){{box.textContent=await r.text()||'(暂无日志)';}}
    else{{
      const d=await r.json().catch(()=>({{}}));
      box.textContent=d.error==='this module has no unit log'
        ?'该模块为复用/内嵌服务，无独立 systemd 日志。'
        :('日志不可用 ('+r.status+'): '+(d.error||'未知错误'));
    }}
  }}catch(e){{box.textContent='日志不可用: '+e.message}}
}});
document.getElementById('refresh-reports').onclick=refreshReports;
refreshModules();
refreshPortal();
refreshReports();
}})();
</script></body></html>"""


def module_page(module):
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{module.title} · C26 统一测试台</title><style>{SHARED_CSS}</style></head>
<body>
<header class="row" style="justify-content:space-between">
  <div><p style="margin:0"><a href="/">← 返回总控首页</a></p>
  <h1>{module.title}</h1><p>{module.summary}</p></div>
  <span class="badge warn">端口 {module.port} · 无动力</span>
</header>
<section class="card">
  <div class="row" style="justify-content:space-between">
    <h2>服务状态</h2><span class="badge">state: <span id="state">读取中…</span></span>
  </div>
  <div class="row" style="margin-top:10px">{_actions(module)}</div>
  <p id="err" class="err"></p>
  <pre id="out" hidden></pre>
</section>
{_body(module)}
<footer><p>本页由总控 8100 同源提供；所有模块请求经
<code>/tests/{module.id}/</code> 转发到回环服务，不允许任意路径或端口。</p></footer>
<script>
(()=>{{'use strict';
const MODULE={module.id!r};
const PREFIX='/tests/'+MODULE+'/';
const HEALTH_ASSET={(module.health.lstrip('/') if module.health else '')!r};
const err=document.getElementById('err');
async function ensure(force=false){{
  if(!force){{
    const existing=sessionStorage.getItem('c26hub');
    if(existing)return existing;
  }}
  sessionStorage.removeItem('c26hub');
  const r=await fetch('/api/session',{{method:'POST',
    headers:{{'Content-Type':'application/json'}},body:'{{}}'}});
  const d=await r.json();
  if(!r.ok||!d.session)throw Error(d.error||('会话获取失败 HTTP '+r.status));
  sessionStorage.setItem('c26hub',d.session);return d.session;
}}
async function hubAction(path,retry=true){{
  const s=await ensure(false);
  const r=await fetch(path,{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify({{session:s,module:MODULE}})}});
  const d=await r.json().catch(()=>({{error:'bad response'}}));
  if(r.status===403&&retry&&(d.error==='bad_session'||d.error==='missing_session')){{
    await ensure(true);
    return hubAction(path,false);
  }}
  if(!r.ok)throw Error(d.error||('HTTP '+r.status));
  return d;
}}
async function modulePost(asset,body){{
  const r=await fetch(PREFIX+asset,{{method:'POST',
    headers:{{'Content-Type':'application/json'}},body:JSON.stringify(body||{{}})}});
  const d=await r.json().catch(()=>({{error:'bad response'}}));
  if(!r.ok)throw Error(d.error||('HTTP '+r.status));
  return d;
}}
async function moduleGet(asset){{
  const r=await fetch(PREFIX+asset,{{cache:'no-store'}});
  const d=await r.json().catch(()=>({{error:'bad response'}}));
  if(!r.ok)throw Error(d.error||('HTTP '+r.status));
  return d;
}}
function downloadJson(name,data){{
  const blob=new Blob([JSON.stringify(data,null,2)],{{type:'application/json;charset=utf-8'}});
  const url=URL.createObjectURL(blob);
  const a=document.createElement('a');
  a.href=url;a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}}
const out=document.getElementById('out');
document.querySelectorAll('[data-action]').forEach(b=>b.onclick=async()=>{{
  err.textContent='';b.disabled=true;
  try{{
    const r=await hubAction(b.dataset.action==='start'?'/api/start':'/api/stop');
    out.hidden=false;
    out.textContent=JSON.stringify(r,null,2);
  }}catch(e){{err.textContent=e.message}}
  finally{{b.disabled=false;refreshStatus();}}
}});
async function refreshStatus(){{
  if(HEALTH_ASSET){{
    try{{
      const s=await moduleGet(HEALTH_ASSET);
      if(MODULE==='chassis'){{
        const mode=s.mode_label==='real_tethered'?'实机架空':'假串口';
        document.getElementById('state').textContent=
          'running · '+mode+(s.locked?' · 已锁定':' · 已解锁');
        return;
      }}
      const fault=s.error||s.last_error;
      document.getElementById('state').textContent=
        (s.state||(s.ready===true?'ready':s.ready===false?'not_ready':'ok'))+
        (s.reason?(' · '+s.reason):(fault?(' · '+fault):''));
      return;
    }}catch(_){{}}
  }}
  try{{
    const s=await (await fetch('/api/module-status?module='+MODULE,
      {{cache:'no-store'}})).json();
    document.getElementById('state').textContent=s.state+(s.detail?(' · '+s.detail):'');
  }}catch(_){{document.getElementById('state').textContent='未知'}}
}}
window.C26={{MODULE,PREFIX,err,out,moduleGet,modulePost,refreshStatus,downloadJson}};
refreshStatus();
{_script(module)}
}})();
</script></body></html>"""


def _body(module):
    if module.id in ('capture', 'chassis'):
        tip = ('保持单一操作标签页，避免多个窗口争抢控制会话。'
               if module.id == 'chassis'
               else '保留既有 640×480 采图落盘数据，所有接口仍经 8100 转发。')
        return f"""
<section class="card">
  <h2>模块操作页（同源转发）</h2>
  <p>出于防点击劫持保护（<code>X-Frame-Options: DENY</code>），操作页不再内嵌在框架中，
  请直接点击下方同源链接进入。页面和所有 API 请求均走 <code>http://127.0.0.1:8100/tests/{module.id}/</code>，
  操作页顶部提供返回本页与总控首页的入口。</p>
  <p>{tip}</p>
  <div class="row" style="margin-top:12px">
    <a class="btn primary" href="/tests/{module.id}/operator">打开操作页</a>
  </div>
</section>"""
    if module.id == 'camera':
        return """
<section class="card">
  <h2>实时画面（原生 640×480）</h2>
  <p>只读已部署的取流服务；显示实际尺寸、帧 ID、帧龄与真实故障状态。</p>
  <p id="cam_alert" class="err" style="margin:6px 0"></p>
  <img id="frame" class="frame" alt="640x480 实时画面">
  <dl class="kv" style="margin-top:10px">
    <dt>实际尺寸</dt><dd id="geo">—</dd>
    <dt>帧 ID</dt><dd id="fid">—</dd>
    <dt>帧龄</dt><dd id="age">—</dd>
    <dt>故障</dt><dd id="fault">—</dd>
  </dl>
</section>"""
    if module.id == 'detector':
        return """
<section class="card">
  <h2>检测一帧（含画框可视化）</h2>
  <p>支持在原生 640×480 帧上切换 <code>search640</code>（新 640 模型）或 <code>frozen320</code>（缩到 320×240 的旧冻结模型）；
  缺 ONNX 或 runtime 时标记待就绪。</p>
  <div class="row">
    <select id="det_model"></select>
    <button class="primary" id="detect">检测一帧</button>
  </div>
  <canvas id="det_canvas" width="640" height="480"
    style="width:100%;max-width:640px;margin-top:12px;border-radius:10px;background:#0b1117;border:1px solid var(--line);display:block"></canvas>
  <p id="meta"></p>
  <table style="margin-top:8px"><thead><tr><th>颜色</th><th>置信度</th>
  <th>框 (x,y,w,h) · 320×240</th></tr></thead><tbody id="dets"></tbody></table>
</section>"""
    if module.id == 'arm':
        return """
<section class="card">
  <h2>数值对齐与 15 Hz 回放</h2>
  <p>复用 Pi 上 <code>s2-ff-target-20261120-r1</code> 的 ONNX、样本与校验脚本；
  只做离线回放，不打开任何设备。</p>
  <div class="row">
    <button class="primary" id="replay300">运行 300 tick 回放</button>
    <button id="arm_download" disabled>下载本次报告 JSON</button>
  </div>
  <dl class="kv" id="arm_summary" style="margin-top:12px" hidden></dl>
  <pre id="replay">尚未运行。</pre>
</section>"""
    if module.id == 'stress':
        return """
<section class="card">
  <h2>单任务压测</h2>
  <p>固定回放输入，单次只运行一个任务；支持取消，超时自动回收。
  报告模型哈希、线程数、吞吐、P50/P95/P99、错误、内存、温度与并行负载。</p>
  <div class="row">
    <select id="model"></select>
    <button class="primary" id="run30">30 秒</button>
    <button id="run300">5 分钟</button>
    <button id="cancel">取消</button>
    <button id="stress_download" disabled>下载本次报告 JSON</button>
  </div>
  <dl class="kv" id="stress_summary" style="margin-top:12px" hidden></dl>
  <pre id="stress">尚未运行。</pre>
</section>"""
    if module.id == 'diagnostics':
        return """
<section class="card">
  <h2>板端诊断（只读）</h2>
  <p>磁盘、模型文件、OpenMV／STM32 设备状态与反馈接入；缺失项明示，
  设备枚举保持只读。</p>
  <div class="row"><button class="primary" id="refresh">刷新诊断</button></div>
  <pre id="diag">读取中…</pre>
</section>"""
    return ''


def _script(module):
    if module.id == 'camera':
        return """
let lastUrl=null;
async function tick(){
  const alertEl=document.getElementById('cam_alert');
  try{
    const s=await window.C26.moduleGet('status');
    const age=s.age_s??s.last_frame_age_s;
    const fault=s.error||s.last_error||'';
    document.getElementById('geo').textContent=(s.width||'?')+'×'+(s.height||'?');
    document.getElementById('fid').textContent=s.frame_id??'—';
    document.getElementById('age').textContent=
      age!=null?(age>=2?(age.toFixed(1)+' s（已停滞）'):(Math.round(age*1000)+' ms')):'—';
    document.getElementById('fault').textContent=fault||'无';
    if(fault){
      alertEl.textContent='相机取流故障：'+fault+'（请检查 OpenMV USB 或重启 8092 服务）';
    }else if(age!=null&&age>=2){
      alertEl.textContent='画面已停滞 '+age.toFixed(1)+' 秒，未收到新帧。';
    }else{
      alertEl.textContent='';
    }
    const r=await fetch(window.C26.PREFIX+'frame?t='+Date.now(),{cache:'no-store'});
    if(r.ok){
      const url=URL.createObjectURL(await r.blob());
      const prev=lastUrl;lastUrl=url;
      const img=document.getElementById('frame');
      img.onload=()=>{if(prev)URL.revokeObjectURL(prev);};
      img.src=url;
    }
  }catch(e){
    document.getElementById('fault').textContent=e.message;
    alertEl.textContent='连接相机接口失败：'+e.message;
  }
  setTimeout(tick,150);
}
tick();"""
    if module.id == 'detector':
        return """
const canvas=document.getElementById('det_canvas');
const ctx=canvas.getContext('2d');
async function drawResult(r){
  try{
    const fr=await fetch('/tests/camera/frame?t='+Date.now(),{cache:'no-store'});
    if(fr.ok){
      const url=URL.createObjectURL(await fr.blob());
      await new Promise((resolve)=>{
        const img=new Image();
        img.onload=()=>{
          canvas.width=img.naturalWidth||640;
          canvas.height=img.naturalHeight||480;
          ctx.drawImage(img,0,0,canvas.width,canvas.height);
          URL.revokeObjectURL(url);
          resolve();
        };
        img.onerror=()=>{URL.revokeObjectURL(url);resolve();};
        img.src=url;
      });
    }
  }catch(_){}
  const cw=(r.canonical_resolution&&r.canonical_resolution[0])||320;
  const ch=(r.canonical_resolution&&r.canonical_resolution[1])||240;
  const sw=(r.source_resolution&&r.source_resolution[0])||640;
  const sh=(r.source_resolution&&r.source_resolution[1])||480;
  for(const d of (r.detections||[])){
    const useRaw=Array.isArray(d.raw_box_xywh)&&d.raw_box_xywh.length===4;
    const [x,y,w,h]=useRaw?d.raw_box_xywh:(d.box_xywh||[0,0,0,0]);
    const sx=canvas.width/(useRaw?sw:cw),sy=canvas.height/(useRaw?sh:ch);
    const color=String(d.color||'').toLowerCase().includes('red')?'#ff5c5c':'#4da3ff';
    ctx.strokeStyle=color;ctx.lineWidth=3;
    ctx.strokeRect(x*sx,y*sy,w*sx,h*sy);
    const label=(d.color||'?')+' '+((d.confidence??0).toFixed(2));
    ctx.font='bold 16px system-ui,sans-serif';
    const tw=ctx.measureText(label).width+10;
    const ly=Math.max(22,y*sy-4);
    ctx.fillStyle=color;ctx.fillRect(x*sx,ly-20,tw,22);
    ctx.fillStyle='#0b1117';ctx.fillText(label,x*sx+5,ly-4);
  }
}
const detSel=document.getElementById('det_model');
document.getElementById('detect').onclick=async()=>{
  const body=document.getElementById('dets');
  window.C26.err.textContent='';body.replaceChildren();
  try{
    const r=await window.C26.modulePost('detect',{model:detSel.value||'frozen320'});
    await drawResult(r);
    const dets=r.detections||[];
    for(const d of dets){
      const tr=document.createElement('tr');
      tr.innerHTML='<td>'+d.color+'</td><td class="mono">'+
        (d.confidence??0).toFixed(3)+'</td><td class="mono">'+
        d.box_xywh.map(v=>v.toFixed(1)).join(', ')+'</td>';
      body.append(tr);
    }
    const zeroNote=dets.length===0?' · 推理正常，当前画面无过阈值目标（0 框）':' · 检出 '+dets.length+' 个目标';
    const ageText=r.frame_age_s!=null?(' · 帧龄 '+(r.frame_age_s*1000).toFixed(0)+' ms'):'';
    const repText=r.frame_repeated?' · 重复帧':'';
    document.getElementById('meta').textContent=
      '模型 '+(r.model||'frozen320')+' · 延迟 '+(r.latency_ms||0).toFixed(1)+' ms · frame_id '+r.frame_id+
      ageText+repText+
      ' · 源 '+r.source_resolution.join('×')+' → 规范 '+
      r.canonical_resolution.join('×')+' ('+r.resampling+')'+zeroNote;
  }catch(e){window.C26.err.textContent='推理/取帧失败：'+e.message}
};
window.C26.moduleGet('status').then(s=>{
  const o=s.options||{};
  detSel.replaceChildren();
  const choices=[
    ['grasp320','320 新模型 (grasp320 · 快推)',o.grasp320],
    ['search640','640 搜索模型 (search640 · 远距)',o.search640],
    ['frozen320','冻结 320 模型 (frozen320 · 旧基线)',o.frozen320],
  ];
  for(const [val,label,spec] of choices){
    const opt=document.createElement('option');
    opt.value=val;
    const ready=!!(spec&&spec.ready);
    opt.textContent=label+(ready?'（就绪）':('（待就绪: '+((spec&&spec.reason)||'')+'）'));
    opt.disabled=!ready;
    detSel.append(opt);
  }
  detSel.value=(o.grasp320&&o.grasp320.ready)?'grasp320':((o.search640&&o.search640.ready)?'search640':'frozen320');
  document.getElementById('meta').textContent=
    '新320 '+(o.grasp320&&o.grasp320.ready?'就绪':'待就绪')+
    ' · 640 '+(o.search640&&o.search640.ready?'就绪':'待就绪')+
    ' · 冻结320 '+(o.frozen320&&o.frozen320.ready?'就绪':'待就绪')+
    ' · 线程 '+(s.threads??'?');
}).catch(e=>{window.C26.err.textContent=e.message});"""
    if module.id == 'arm':
        return """
let lastArm=null;
function renderArmSummary(r){
  const dl=document.getElementById('arm_summary');
  if(!r||typeof r!=='object'){dl.hidden=true;return;}
  dl.hidden=false;dl.replaceChildren();
  const pairs=[
    ['结果',r.result+(r.passed===true?'（通过）':r.passed===false?'（未通过）':'')],
    ['回放频率',r.loop_hz!=null?(r.loop_hz.toFixed(2)+' Hz'):'—'],
    ['截止期错过',r.deadline_misses!=null?String(r.deadline_misses):'—'],
    ['报告路径',r.report||'—'],
  ];
  for(const [k,v] of pairs){
    const dt=document.createElement('dt');dt.textContent=k;
    const dd=document.createElement('dd');dd.className='mono';dd.textContent=v;
    dl.append(dt,dd);
  }
}
document.getElementById('arm_download').onclick=()=>{
  if(lastArm)window.C26.downloadJson('arm-replay-result.json',lastArm);
};
document.getElementById('replay300').onclick=async()=>{
  const box=document.getElementById('replay');window.C26.err.textContent='';
  box.textContent='回放进行中…';
  try{
    const r=await window.C26.modulePost('run',{ticks:300,threads:2});
    lastArm=r;
    document.getElementById('arm_download').disabled=false;
    renderArmSummary(r);
    box.textContent=JSON.stringify(r,null,2);
  }catch(e){box.textContent='失败: '+e.message}
};"""
    if module.id == 'stress':
        return """
const sel=document.getElementById('model');
const box=document.getElementById('stress');
let lastJob=null;
function renderStressSummary(job){
  const dl=document.getElementById('stress_summary');
  if(!job){dl.hidden=true;return;}
  dl.hidden=false;dl.replaceChildren();
  const m=job.metrics||{};
  const pairs=[
    ['状态',job.state+(job.busy?'（运行中）':'')],
    ['模型 / 档位',(job.model||'—')+' · '+(job.duration_s||'?')+' s'],
    ['吞吐 / 样本',m.throughput_per_s!=null?(m.throughput_per_s+'/s · '+m.count+' 次'):'运行中…'],
    ['延迟 P50 / P95 / P99',m.p50_ms!=null?(m.p50_ms.toFixed(1)+' / '+m.p95_ms.toFixed(1)+' / '+m.p99_ms.toFixed(1)+' ms'):'—'],
    ['错误 / 温度 / 内存',(m.errors??'—')+' / '+(m.temperature_c!=null?(m.temperature_c+' °C'):'—')+' / '+(m.memory_mb!=null?(m.memory_mb+' MB'):'—')],
  ];
  for(const [k,v] of pairs){
    const dt=document.createElement('dt');dt.textContent=k;
    const dd=document.createElement('dd');dd.className='mono';dd.textContent=v;
    dl.append(dt,dd);
  }
}
document.getElementById('stress_download').onclick=()=>{
  if(lastJob)window.C26.downloadJson('stress-job-'+(lastJob.id||'latest')+'.json',lastJob);
};
window.C26.moduleGet('status').then(s=>{
  sel.replaceChildren();
  for(const [name,spec] of Object.entries(s.models||{})){
    const o=document.createElement('option');
    o.value=name;
    o.textContent=name+(spec.ready?'':('（待就绪: '+spec.reason+'）'));
    o.disabled=!spec.ready;sel.append(o);
  }
  if(s.job){lastJob=s.job;document.getElementById('stress_download').disabled=false;renderStressSummary(s.job);box.textContent=JSON.stringify(s.job,null,2);}
}).catch(e=>{window.C26.err.textContent=e.message});
async function start(seconds){
  box.textContent='启动中…';window.C26.err.textContent='';
  try{
    const r=await window.C26.modulePost('start',{model:sel.value,duration_s:seconds});
    if(r.job){lastJob=r.job;document.getElementById('stress_download').disabled=false;renderStressSummary(r.job);}
    box.textContent=JSON.stringify(r,null,2);
  }catch(e){box.textContent='启动失败: '+e.message}
}
document.getElementById('run30').onclick=()=>start(30);
document.getElementById('run300').onclick=()=>start(300);
document.getElementById('cancel').onclick=async()=>{
  try{box.textContent=JSON.stringify(await window.C26.modulePost('cancel'),null,2);}
  catch(e){box.textContent='取消失败: '+e.message}
};
(async function pollStress(){
  try{
    const s=await window.C26.moduleGet('status');
    if(s.job){
      lastJob=s.job;
      document.getElementById('stress_download').disabled=false;
      renderStressSummary(s.job);
      box.textContent=JSON.stringify(s.job,null,2);
    }
  }catch(_){}
  setTimeout(pollStress,1500);
})();"""
    if module.id == 'diagnostics':
        return """
async function load(){
  const box=document.getElementById('diag');
  try{
    const r=await fetch('/api/diagnostics',{cache:'no-store'});
    const d=await r.json();
    box.textContent=JSON.stringify(d,null,2);
  }catch(e){box.textContent='读取失败: '+e.message}
}
document.getElementById('refresh').onclick=load;load();"""
    return ''
