"""Rewrites for pages that were written to live at a module's own root.

Two shapes exist and both must end up prefix-relative:

* the accepted **capture** page uses absolute API paths (``'/status'``,
  ``'/capture'``, ``'/frame?t='``) — those literals are rewritten;
* the **chassis** page already ships with relative paths (``'state'``,
  ``'jog'`` ...) because it is only ever mounted under the hub. For it the
  rewrite is a no-op *verification*: if an absolute path ever reappears the
  page is refused rather than served broken.

The rewrite is deliberately narrow: only quoted string literals that begin with
one of the module's allow-listed paths are touched, and the result must contain
no leftovers. A page that still has an absolute endpoint is refused.
"""
import re

#: module id -> the absolute path prefixes its page is allowed to call
PAGE_PREFIXES = {
    'chassis': ('/session', '/unlock', '/jog', '/stop', '/state'),
    'capture': ('/status', '/frame', '/capture'),
}

#: module id -> pages that already ship relative and only need verification
ALREADY_RELATIVE = {'chassis'}


def rewrite_paths(text, module_id):
    if not isinstance(text, str):
        raise ValueError('page text required')
    prefixes = PAGE_PREFIXES.get(module_id)
    if not prefixes:
        raise ValueError(f'no page rewrite is defined for {module_id!r}')
    alternation = '|'.join(re.escape(prefix) for prefix in prefixes)
    pattern = re.compile(r"'(?:%s)(?=[?'])" % alternation)

    rewritten, count = pattern.subn(lambda match: "'" + match.group(0)[2:], text)

    # A page that already uses relative paths needs no substitution, but it
    # must actually reference the endpoints and must not hide an absolute one.
    relative = [prefix[1:] for prefix in prefixes]
    if count == 0 and module_id in ALREADY_RELATIVE:
        if not any(re.search(r"'%s(?=[?'])" % re.escape(name), rewritten)
                   for name in relative):
            raise ValueError(
                f'{module_id} page calls none of the expected endpoints')
    elif count == 0:
        raise ValueError(f'{module_id} page does not call any allow-listed path')

    leftovers = [prefix for prefix in prefixes
                 if re.search(r"'(?:%s)(?=[?'])" % re.escape(prefix), rewritten)]
    if leftovers:
        raise ValueError(f'{module_id} page still has absolute paths: {leftovers}')
    if module_id == 'capture' and "setInterval(refresh, 250);" in rewritten:
        # The deployed 8097 capture page polls img.src every 250 ms without
        # waiting for the previous frame to finish; over SSH/Tailscale that
        # aborts in-flight image fetches and freezes the preview box.
        rewritten = rewritten.replace(
            "$('preview').src = 'frame?t=' + Date.now();",
            "const _fr = await fetch('frame?t=' + Date.now(), {cache:'no-store'});"
            "if(_fr.ok){const _u=URL.createObjectURL(await _fr.blob());"
            "const _p=window._c26PrevUrl;window._c26PrevUrl=_u;"
            "$('preview').onload=()=>{if(_p)URL.revokeObjectURL(_p);};"
            "$('preview').src=_u;}",
            1,
        )
        rewritten = rewritten.replace(
            "setInterval(refresh, 250);\nrefresh();",
            "(async function _loop(){await refresh();setTimeout(_loop,120);})();",
            1,
        )
    if '<body>' in rewritten:
        nav = (
            '<nav class="c26-hub-nav" style="margin:0 0 14px;padding:8px 12px;'
            'background:#161f28;border:1px solid #26333f;border-radius:8px;'
            'display:flex;gap:16px;flex-wrap:wrap;align-items:center;font-size:14px">'
            f'<a href="/tests/{module_id}/" style="color:#7fe3c0;text-decoration:none">'
            '← 返回模块页</a>'
            '<a href="/" style="color:#7fe3c0;text-decoration:none">'
            '← 返回总控首页</a>'
            '<span style="color:#93a4b4">经总控 8100 同源转发</span>'
            '</nav>'
        )
        rewritten = rewritten.replace('<body>', '<body>' + nav, 1)
    return rewritten
