"""v2 Composable UI templates supporting multi-window desktop composites & targeted hard negatives.

Every app builder returns a self-contained HTML subtree scoped via CSS custom properties,
so multiple apps with independent dark/light themes can be layered on one desktop canvas
with realistic overlap, shadows, titlebars, and occlusion-aware YOLO ground truth.
"""

from __future__ import annotations

import html
import random
from dataclasses import dataclass

from .content_pool import (
    APP_NAV_MENUS,
    BOOKMARK_ITEMS,
    BROWSER_TAB_TITLES,
    CODE_SNIPPETS,
    DOCS_NAV_SECTIONS,
    GROUP_MEMBERS,
    IDE_FILES,
    IM_CONTACTS,
    PROJECT_NAMES,
    REL_TIMESTAMPS,
    sample_conversation_titles,
)

# Monochrome inline SVG icons matching real apps
ICO_FOLDER = '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3"><path d="M1.8 4.2A1.2 1.2 0 0 1 3 3h3l1.4 1.5H13a1.2 1.2 0 0 1 1.2 1.2v6.1A1.2 1.2 0 0 1 13 13H3a1.2 1.2 0 0 1-1.2-1.2V4.2Z"/></svg>'
ICO_FILE = '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3"><path d="M4 2h5.2L12.5 5.3V13a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V3a1 1 0 0 1 1-1Z"/><path d="M9 2v3.5h3.5"/></svg>'
ICO_GEAR = '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3"><circle cx="8" cy="8" r="2.3"/><path d="M8 1.8v1.6M8 12.6v1.6M1.8 8h1.6M12.6 8h1.6M3.6 3.6l1.1 1.1M11.3 11.3l1.1 1.1"/></svg>'
ICO_SEARCH = '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="7" cy="7" r="4.3"/><path d="m10.4 10.4 3.2 3.2"/></svg>'
ICO_CHAT = '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3"><path d="M2.5 3.5h11a1 1 0 0 1 1 1v6.2a1 1 0 0 1-1 1H6.2L3 14v-2.3h-.5a1 1 0 0 1-1-1V4.5a1 1 0 0 1 1-1Z"/></svg>'
ICO_HOME = '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3"><path d="M2.5 7.5 8 2.8l5.5 4.7V13a1 1 0 0 1-1 1h-3V9.8h-3V14h-3a1 1 0 0 1-1-1V7.5Z"/></svg>'
ICO_GLOBE = '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3"><circle cx="8" cy="8" r="5.8"/><path d="M2.2 8h11.6M8 2.2a8 8 0 0 1 0 11.6M8 2.2a8 8 0 0 0 0 11.6"/></svg>'
ICO_CODE = '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><path d="m5.5 4.5-3.2 3.5 3.2 3.5M10.5 4.5l3.2 3.5-3.2 3.5"/></svg>'
ICO_KEY = '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3"><circle cx="5.5" cy="8" r="2.7"/><path d="M8.2 8h5.6M11.8 8v2.2"/></svg>'
ICO_LIST = '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><path d="M3 4h10M3 8h10M3 12h7"/></svg>'
ICO_PLUS = '<svg class="ic" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M8 3.2v9.6M3.2 8h9.6"/></svg>'


@dataclass(frozen=True)
class Theme:
    name: str
    bg_main: str
    bg_side: str
    bg_rail: str
    bg_act: str
    bg_in: str
    border: str
    tx1: str
    tx2: str
    muted: str
    accent: str
    badge: str


THEMES: tuple[Theme, ...] = (
    Theme("ag_dark", "#2a2f35", "#24292e", "#1c2025", "#353c45", "#1e2228", "#383f47", "#d4dae2", "#9aa3ae", "#737c87", "#5b8def", "#e5534b"),
    Theme("slate_dark", "#2d3136", "#2b2f34", "#23272b", "#3b4048", "#22262a", "#3e444d", "#cfd6de", "#9ba3ad", "#77808a", "#60a5fa", "#ef4444"),
    Theme("gpt_dark", "#212121", "#171717", "#121212", "#2f2f2f", "#2f2f2f", "#303030", "#ececec", "#b4b4b4", "#8e8e8e", "#10a37f", "#ef4444"),
    Theme("claude_dark", "#262624", "#1f1e1d", "#191817", "#383633", "#30302e", "#3a3834", "#eeeae2", "#b6b0a6", "#878178", "#d97757", "#d9534f"),
    Theme("qq_dark", "#1a1a1a", "#1e1e1e", "#141414", "#2d2d30", "#262626", "#2e2e2e", "#e6e6e6", "#a8a8a8", "#787878", "#0099ff", "#f74c31"),
    Theme("vscode_dark", "#1e1e1e", "#252526", "#333333", "#37373d", "#3c3c3c", "#3e3e42", "#d4d4d4", "#a6a6a6", "#7a7a7a", "#007acc", "#f14c4c"),
    Theme("clash_dark", "#1c1f26", "#232731", "#181b22", "#1f4e8c", "#2a2f3a", "#323846", "#e5eaf2", "#a8b2c2", "#758094", "#2563eb", "#ef4444"),
    Theme("navy_dark", "#0f172a", "#131c31", "#0b1120", "#243249", "#1e293b", "#293548", "#e2e8f0", "#94a3b8", "#64748b", "#38bdf8", "#f43f5e"),
    Theme("clean_light", "#ffffff", "#f6f7f9", "#eceef2", "#e1e6ef", "#f2f4f7", "#e2e5ea", "#1f2328", "#57606a", "#8b949e", "#2563eb", "#ef4444"),
    Theme("warm_light", "#faf9f5", "#f2f0e8", "#e8e5db", "#e2ded2", "#ffffff", "#dedad0", "#262522", "#5c5952", "#8a867c", "#c96442", "#dc2626"),
    Theme("wechat_light", "#f5f5f5", "#eae8e7", "#2e2e2e", "#c8c6c5", "#ffffff", "#dcdcdc", "#191919", "#666666", "#999999", "#07c160", "#fa5151"),
    Theme("feishu_light", "#ffffff", "#f8f9fb", "#1f2329", "#e1eaff", "#f2f3f5", "#dee0e3", "#1f2329", "#646a73", "#8f959e", "#3370ff", "#f54a45"),
)

DARK_THEMES = THEMES[:8]
LIGHT_THEMES = THEMES[8:]

AVATAR_PALETTES = [
    ("#3b82f6", "#93c5fd"), ("#10b981", "#6ee7b7"), ("#f59e0b", "#fde68a"),
    ("#ef4444", "#fca5a5"), ("#8b5cf6", "#c4b5fd"), ("#ec4899", "#f9a8d4"),
    ("#06b6d4", "#67e8f9"), ("#6366f1", "#a5b4fc"), ("#14b8a6", "#99f6e4"),
]

WALLPAPERS = [
    "linear-gradient(135deg, #101828 0%, #1d2939 50%, #0f172a 100%)",
    "linear-gradient(135deg, #1e293b 0%, #312e81 55%, #0f172a 100%)",
    "linear-gradient(135deg, #dbeafe 0%, #ede9fe 50%, #fce7f3 100%)",
    "linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%)",
    "linear-gradient(135deg, #e2e8f0 0%, #cbd5e1 100%)",
]


def _theme_vars(t: Theme, font_size: int) -> str:
    return (
        f"--bm:{t.bg_main};--bs:{t.bg_side};--br:{t.bg_rail};--ba:{t.bg_act};"
        f"--bi:{t.bg_in};--bd:{t.border};--t1:{t.tx1};--t2:{t.tx2};--tm:{t.muted};"
        f"--ac:{t.accent};--bg:{t.badge};font-size:{font_size}px;"
    )


def _rich_avatar(rng: random.Random, seed_idx: int, label: str, size: int = 36, radius: str = "50%") -> str:
    """Multi-tone geometric/gradient avatar closer to real user profile photos than flat letters."""
    c1, c2 = AVATAR_PALETTES[seed_idx % len(AVATAR_PALETTES)]
    style = rng.choice(["grad_initial", "duo_circles", "rings"])
    if style == "duo_circles":
        return (
            f'<svg width="{size}" height="{size}" style="border-radius:{radius};flex-shrink:0" viewBox="0 0 36 36">'
            f'<rect width="36" height="36" fill="{c1}"/>'
            f'<circle cx="18" cy="14" r="7" fill="{c2}"/>'
            f'<circle cx="18" cy="34" r="13" fill="{c2}" opacity="0.88"/>'
            f"</svg>"
        )
    if style == "rings":
        return (
            f'<svg width="{size}" height="{size}" style="border-radius:{radius};flex-shrink:0" viewBox="0 0 36 36">'
            f'<rect width="36" height="36" fill="{c2}"/>'
            f'<circle cx="11" cy="12" r="9" fill="{c1}" opacity="0.85"/>'
            f'<circle cx="26" cy="25" r="10" fill="{c1}" opacity="0.65"/>'
            f'<text x="18" y="23" text-anchor="middle" fill="#fff" font-size="13" font-weight="700">{html.escape(label[:1])}</text>'
            f"</svg>"
        )
    return (
        f'<div style="width:{size}px;height:{size}px;min-width:{size}px;border-radius:{radius};'
        f'background:linear-gradient(135deg,{c1},{c2});color:#fff;font-weight:700;'
        f'display:flex;align-items:center;justify-content:center;font-size:{max(10, size//3)}px">'
        f"{html.escape(label[:1].upper())}</div>"
    )


def _favicon_dot(idx: int) -> str:
    c1, _ = AVATAR_PALETTES[idx % len(AVATAR_PALETTES)]
    return f'<span style="width:12px;height:12px;min-width:12px;border-radius:3px;background:{c1};display:inline-block"></span>'


SHARED_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 100vw; height: 100vh; overflow: hidden;
  font-family: 'Segoe UI', 'Microsoft YaHei UI', 'Noto Sans CJK SC', system-ui, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.desktop { position: relative; width: 100vw; height: 100vh; overflow: hidden; }
.win {
  position: absolute; display: flex; flex-direction: column; overflow: hidden;
  background: var(--bm); color: var(--t1);
}
.win.floating {
  border-radius: 10px;
  border: 1px solid rgba(255,255,255,0.14);
  box-shadow: 0 18px 48px rgba(0,0,0,0.48), 0 4px 14px rgba(0,0,0,0.28);
}
.win-bar {
  height: 30px; min-height: 30px; background: var(--br); border-bottom: 1px solid var(--bd);
  display: flex; align-items: center; justify-content: space-between; padding: 0 12px;
  font-size: 0.85em; color: var(--t2); user-select: none;
}
.win-btns { display: flex; gap: 12px; opacity: 0.72; font-size: 0.9em; }
.win-body { flex: 1; display: flex; overflow: hidden; min-height: 0; }
.win-body.rtl { flex-direction: row-reverse; }
.tr { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ic { width: 15px; height: 15px; flex-shrink: 0; opacity: 0.74; }
.side {
  position: relative; background: var(--bs);
  border-right: 1px solid var(--bd); border-left: 1px solid var(--bd);
  display: flex; flex-direction: column; overflow: hidden;
}
.rail {
  width: 48px; min-width: 48px; background: var(--br); border-right: 1px solid var(--bd);
  display: flex; flex-direction: column; align-items: center; padding: 12px 0; gap: 16px;
  color: var(--t2);
}
.row {
  display: flex; align-items: center; gap: 8px; padding: 6px 9px;
  border-radius: 7px; color: var(--t2); line-height: 1.32;
}
.row.act { background: var(--ba); color: var(--t1); }
.row.sub { padding-left: 18px; font-size: 0.94em; }
.sh {
  display: flex; justify-content: space-between; align-items: center;
  color: var(--tm); font-size: 0.84em; font-weight: 600; padding: 4px 8px;
}
.ts { color: var(--tm); font-size: 0.82em; flex-shrink: 0; }
.box {
  background: var(--bi); border: 1px solid var(--bd); border-radius: 7px;
  padding: 6px 10px; color: var(--tm); display: flex; align-items: center; gap: 7px;
}
.main { flex: 1; display: flex; flex-direction: column; background: var(--bm); overflow: hidden; min-width: 0; }
.hdr {
  height: 44px; min-height: 44px; padding: 0 18px; border-bottom: 1px solid var(--bd);
  display: flex; align-items: center; justify-content: space-between;
  color: var(--t1); font-weight: 600;
}
pre {
  background: var(--bi); border: 1px solid var(--bd); border-radius: 8px;
  padding: 12px 14px; font-family: 'Cascadia Code', Consolas, monospace;
  font-size: 0.88em; color: var(--t2); overflow: hidden;
}
.sb {
  position: absolute; top: 18%; right: 3px; width: 5px; height: 60%;
  border-radius: 3px; background: rgba(150,160,175,0.22);
}
.taskbar {
  position: absolute; left: 0; right: 0; bottom: 0; height: 40px;
  background: rgba(20, 24, 31, 0.88); border-top: 1px solid rgba(255,255,255,0.1);
  display: flex; align-items: center; justify-content: center; gap: 16px;
  color: #cbd5e1; font-size: 12px; z-index: 50;
}
"""


# ---------------------------------------------------------------------------
# POSITIVE APP BUILDERS
# ---------------------------------------------------------------------------

def build_ai_workspace(rng: random.Random) -> tuple[str, Theme, str]:
    t = rng.choice(THEMES[:10])
    sw = rng.randint(230, 330)
    lang = rng.choice(["mixed", "en", "zh"])
    show_proj = rng.random() < 0.65
    rtl = " rtl" if rng.random() < 0.14 else ""

    proj_html = ""
    if show_proj:
        projs = rng.sample(PROJECT_NAMES, k=rng.randint(4, 10))
        act = rng.randint(0, min(2, len(projs) - 1))
        rows = []
        for i, name in enumerate(projs):
            if i == act and rng.random() < 0.7:
                rows.append(f'<div class="row act"><span class="tr" style="flex:1">{html.escape(name)}</span><span>⋮</span></div>')
                for nc in sample_conversation_titles(rng, rng.randint(1, 2), lang):
                    rows.append(f'<div class="row sub"><span class="tr" style="flex:1">{html.escape(nc)}</span><span class="ts">{rng.choice(REL_TIMESTAMPS)}</span></div>')
                rows.append('<div class="row sub" style="opacity:.6">Show Less</div>')
            else:
                rows.append(f'<div class="row">{ICO_FOLDER}<span class="tr">{html.escape(name)}</span></div>')
        proj_html = f'<div data-privacy-class="project_tree"><div class="sh"><span>{rng.choice(["Projects","Workspaces","项目"])}</span><span>+</span></div>{"".join(rows)}</div>'

    chats = sample_conversation_titles(rng, rng.randint(14, 22), lang)
    ac = rng.randint(0, 5)
    crows = "".join(
        f'<div class="row{" act" if i==ac else ""}"><span class="tr" style="flex:1">{html.escape(c)}</span><span class="ts">{rng.choice(REL_TIMESTAMPS)}</span></div>'
        for i, c in enumerate(chats)
    )
    srch = f'<div class="box">{ICO_SEARCH}<span>Search...</span></div>' if rng.random() < 0.45 else ""
    body = f'''<div class="win-body{rtl}">
      <aside class="side" style="width:{sw}px;min-width:{sw}px;padding:10px 9px;gap:8px">
        {srch}{proj_html}
        <div style="flex:1;overflow:hidden" data-privacy-class="chat_sidebar">
          <div class="sh"><span>{rng.choice(["Conversations","Recent Chats","历史会话"])}</span>{ICO_PLUS}</div>
          {crows}
        </div>
        <div class="row" style="border-top:1px solid var(--bd);border-radius:0;padding-top:8px">{ICO_GEAR}<span>Settings</span></div>
        <div class="sb"></div>
      </aside>
      <main class="main" style="padding:18px 28px;gap:14px">
        <div class="hdr" style="padding:0 0 10px;height:auto"><span>{html.escape(chats[ac])}</span><span style="color:var(--tm)">Local-Model</span></div>
        <div style="align-self:flex-end;background:var(--ba);padding:10px 14px;border-radius:12px">帮我检查多窗口遮挡时的标注框裁剪逻辑。</div>
        <pre>{html.escape(rng.choice(CODE_SNIPPETS))}</pre>
        <div class="box" style="margin-top:auto;justify-content:space-between"><span>Ask anything...</span><span>↵</span></div>
      </main>
    </div>'''
    return body, t, "AI Workspace"


def build_im_desktop(rng: random.Random) -> tuple[str, Theme, str]:
    """QQ NT / WeChat / Discord / Feishu style with optional right-hand group member list."""
    t = rng.choice([THEMES[4], THEMES[0], THEMES[10], THEMES[11], THEMES[7], THEMES[8]])
    lw = rng.randint(220, 290)
    show_rail = rng.random() < 0.85
    show_members = rng.random() < 0.55
    rad = rng.choice(["50%", "8px"])
    contacts = rng.sample(IM_CONTACTS, k=len(IM_CONTACTS))
    ac = rng.randint(0, 4)

    items = []
    for i, (name, prev, ts, un) in enumerate(contacts):
        av = _rich_avatar(rng, i, name, size=36, radius=rad)
        badge = f'<span style="background:var(--bg);color:#fff;font-size:.74em;padding:1px 6px;border-radius:99px">{un}</span>' if un else ""
        bg = "background:var(--ba);" if i == ac else ""
        items.append(
            f'<div style="display:flex;align-items:center;gap:10px;padding:9px 11px;{bg}border-bottom:1px solid rgba(128,128,128,.08)">'
            f'{av}<div style="flex:1;min-width:0;display:flex;flex-direction:column;gap:3px">'
            f'<div style="display:flex;justify-content:space-between;gap:6px"><b class="tr">{html.escape(name)}</b><span class="ts">{ts}</span></div>'
            f'<div style="display:flex;justify-content:space-between;gap:6px"><span class="tr" style="color:var(--t2);font-size:.86em">{html.escape(prev)}</span>{badge}</div>'
            f"</div></div>"
        )

    rail = (
        f'<nav class="rail">'
        f'{_rich_avatar(rng, 2, "U", size=30, radius="50%")}'
        f'{ICO_CHAT}{ICO_LIST}{ICO_FOLDER}{ICO_GEAR}'
        f"</nav>"
        if show_rail
        else ""
    )

    members_html = ""
    if show_members:
        mw = rng.randint(175, 225)
        mrows = []
        for idx, (mname, role, rcol) in enumerate(rng.sample(GROUP_MEMBERS, k=len(GROUP_MEMBERS))):
            mav = _rich_avatar(rng, idx + 3, mname, size=24, radius="50%")
            rtag = f'<span style="background:{rcol};color:#fff;font-size:.7em;padding:1px 5px;border-radius:4px;flex-shrink:0">{role}</span>' if role else ""
            mrows.append(f'<div style="display:flex;align-items:center;gap:8px;padding:5px 10px">{mav}<span class="tr" style="flex:1;color:var(--t2)">{html.escape(mname)}</span>{rtag}</div>')
        members_html = f'''<aside class="side" style="width:{mw}px;min-width:{mw}px;border-right:none">
          <div style="padding:12px;border-bottom:1px solid var(--bd)">
            <div style="font-weight:600;margin-bottom:6px">群公告</div>
            <div style="color:var(--t2);font-size:.86em;line-height:1.45">本周五下午进行版本发布评审，请提前更新测试报告。</div>
          </div>
          <div style="flex:1;overflow:hidden;padding-top:6px" data-privacy-class="contact_list">
            <div class="sh"><span>群聊成员 293</span>{ICO_SEARCH}</div>
            {"".join(mrows)}
          </div>
        </aside>'''

    body = f'''<div class="win-body">
      {rail}
      <aside class="side" style="width:{lw}px;min-width:{lw}px">
        <div style="padding:9px;border-bottom:1px solid var(--bd)"><div class="box">{ICO_SEARCH}<span>搜索</span></div></div>
        <div style="flex:1;overflow:hidden" data-privacy-class="contact_list">{"".join(items)}</div>
      </aside>
      <section class="main">
        <div class="hdr"><span class="tr">{html.escape(contacts[ac][0])}</span><span>⋯</span></div>
        <div style="flex:1;padding:18px;display:flex;flex-direction:column;gap:12px;overflow:hidden">
          <div style="max-width:72%;padding:10px 14px;border-radius:10px;background:var(--bs);border:1px solid var(--bd)">刚才测了一下新版本的检测速度，纯 CPU 只要 28ms。</div>
          <div style="align-self:flex-end;max-width:72%;padding:10px 14px;border-radius:10px;background:var(--ac);color:#fff">可以，等把白底卡片和图标栏负样本补齐再测一轮。</div>
          <div style="max-width:72%;padding:10px 14px;border-radius:10px;background:var(--bs);border:1px solid var(--bd)">收到，晚上跑完发你预览图。</div>
        </div>
        <div style="height:88px;border-top:1px solid var(--bd);padding:10px 16px;color:var(--tm)">输入消息...</div>
      </section>
      {members_html}
    </div>'''
    return body, t, "QQ / IM Messenger"


def build_ide_workspace(rng: random.Random) -> tuple[str, Theme, str]:
    t = rng.choice([THEMES[5], THEMES[0], THEMES[7], THEMES[8]])
    tw = rng.randint(205, 275)
    rows = []
    for name, is_dir, ch in IDE_FILES:
        if is_dir:
            rows.append(f'<div class="row" style="padding:4px 10px">▾ {ICO_FOLDER}<span class="tr">{name}</span></div>')
            for fn, ext, gf in ch:
                act = " act" if fn == "detector.py" else ""
                rows.append(f'<div class="row{act}" style="padding:4px 10px 4px 24px"><span style="color:var(--ac);font-size:.74em;font-weight:700;width:24px">{ext}</span><span class="tr" style="flex:1">{fn}</span><span style="color:#e2c08d;font-size:.82em">{gf}</span></div>')
        else:
            rows.append(f'<div class="row" style="padding:4px 10px 4px 14px">{ICO_FILE}<span class="tr">{name}</span></div>')
    rchat = ""
    if rng.random() < 0.40:
        rc = "".join(f'<div class="row"><span class="tr" style="flex:1">{html.escape(x)}</span><span class="ts">{rng.choice(REL_TIMESTAMPS)}</span></div>' for x in sample_conversation_titles(rng, 12, "mixed"))
        rchat = f'<aside class="side" style="width:245px;min-width:245px;padding:6px" data-privacy-class="chat_sidebar"><div class="sh"><span>AGENT HISTORY</span></div>{rc}</aside>'
    code = "".join(f'<div style="display:flex;padding:0 14px;line-height:1.6"><span style="width:32px;color:var(--tm);text-align:right;margin-right:14px">{i+1}</span><span class="tr">{html.escape(ln)}</span></div>' for i, ln in enumerate(rng.choice(CODE_SNIPPETS).strip().splitlines()))
    body = f'''<div class="win-body">
      <div class="rail" style="width:42px;min-width:42px">{ICO_FILE}{ICO_SEARCH}{ICO_CHAT}{ICO_GEAR}</div>
      <aside class="side" style="width:{tw}px;min-width:{tw}px" data-privacy-class="project_tree">
        <div class="sh" style="padding:8px 10px;border-bottom:1px solid var(--bd)"><span>EXPLORER</span></div>
        {"".join(rows)}
      </aside>
      <main class="main">
        <div style="height:32px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex">
          <div style="padding:6px 14px;background:var(--bm);border-top:2px solid var(--ac)">detector.py</div>
          <div style="padding:6px 14px;color:var(--t2)">README.md</div>
        </div>
        <div style="flex:1;padding:12px 0;font-family:Consolas,monospace;overflow:hidden">{code}</div>
      </main>
      {rchat}
    </div>'''
    return body, t, "detector.py — Code"


def build_browser_vertical_tabs(rng: random.Random) -> tuple[str, Theme, str]:
    """Edge/Arc-style browser with vertical tabs (`browser_tabs`) + realistic webpage (often WITH white search card!)."""
    t = rng.choice([THEMES[1], THEMES[4], THEMES[7], THEMES[8]])
    vtab_w = rng.randint(145, 225)
    tabs = rng.sample(BROWSER_TAB_TITLES, k=rng.randint(12, 18))
    act = rng.randint(1, 8)
    pinned = "".join(f'<div style="width:26px;height:26px;border-radius:6px;background:var(--bi);display:flex;align-items:center;justify-content:center">{_favicon_dot(i)}</div>' for i in range(rng.randint(5, 8)))
    trows = "".join(
        f'<div class="row{" act" if i==act else ""}" style="padding:5px 7px;gap:7px;font-size:.88em">{_favicon_dot(i+2)}<span class="tr">{html.escape(title)}</span></div>'
        for i, title in enumerate(tabs)
    )
    bmarks = "".join(f'<span style="display:inline-flex;align-items:center;gap:4px;font-size:.82em;color:var(--t2)">{_favicon_dot(i)}{b}</span>' for i, b in enumerate(rng.sample(BOOKMARK_ITEMS, k=9)))
    show_bookmarks = rng.random() < 0.70

    # Inner webpage: deliberately mix white IP/search result card (hard negative content!) OR docs OR AI chat
    inner_kind = rng.choices(["web_card", "web_chat", "docs"], weights=[0.50, 0.25, 0.25], k=1)[0]
    if inner_kind == "web_card":
        inner_html = _inner_web_search_card(rng, dark_bg=(t in DARK_THEMES))
    elif inner_kind == "web_chat":
        chats = sample_conversation_titles(rng, 14, "mixed")
        crows = "".join(f'<div class="row"><span class="tr">{html.escape(c)}</span></div>' for c in chats)
        inner_html = f'''<div style="flex:1;display:flex;overflow:hidden">
          <div class="side" style="width:210px;min-width:210px;padding:8px" data-privacy-class="chat_sidebar">
            <div class="sh"><span>Today</span></div>{crows}
          </div>
          <div class="main" style="padding:28px;gap:14px">
            <h2>Assistant Workspace</h2>
            <p style="color:var(--t2);line-height:1.7">Local ONNX inference keeps all screenshot content strictly on device.</p>
          </div>
        </div>'''
    else:
        inner_html = _inner_docs_content(rng)

    bmark_bar = f'<div style="height:28px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;gap:14px;padding:0 12px;overflow:hidden" data-privacy-class="browser_tabs">{bmarks}</div>' if show_bookmarks else ""

    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div style="height:34px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;padding:0 12px;gap:10px">
        <span style="color:var(--tm)">← → ↻</span>
        <div class="box" style="flex:1;max-width:680px;padding:3px 12px;border-radius:99px;font-size:.86em">https://www.example-check.io/lookup/status?region=us</div>
      </div>
      {bmark_bar}
      <div class="win-body">
        <aside class="side" style="width:{vtab_w}px;min-width:{vtab_w}px;padding:8px 6px;gap:6px" data-privacy-class="browser_tabs">
          <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:5px;padding-bottom:6px;border-bottom:1px solid var(--bd)">{pinned}</div>
          <div style="flex:1;overflow:hidden;display:flex;flex-direction:column;gap:2px">{trows}</div>
        </aside>
        <div class="main">{inner_html}</div>
      </div>
    </div>'''
    return body, t, "Edge Browser"


# ---------------------------------------------------------------------------
# TARGETED HARD-NEGATIVE BUILDERS (ZERO data-privacy-class!)
# ---------------------------------------------------------------------------

def _inner_web_search_card(rng: random.Random, dark_bg: bool = True) -> str:
    """White/light floating analytics & search card (directly counters IPQS false positive!)."""
    bg = "#13161c" if dark_bg else "#f1f5f9"
    hero_tx = "#f1f5f9" if dark_bg else "#0f172a"
    sub_tx = "#94a3b8" if dark_bg else "#475569"
    score = rng.randint(0, 95)
    ring_col = "#10b981" if score < 30 else "#f59e0b"
    return f'''<div style="flex:1;background:{bg};padding:34px 44px;display:flex;gap:36px;align-items:flex-start;overflow:hidden">
      <div style="flex:1;display:flex;flex-direction:column;gap:14px;color:{hero_tx};padding-top:16px">
        <span style="align-self:flex-start;background:rgba(239,68,68,.18);color:#f87171;padding:3px 10px;border-radius:6px;font-size:.82em">网络诊断与质量检测</span>
        <h1 style="font-size:1.75em;line-height:1.3">节点延迟与路由状态检测报告</h1>
        <p style="color:{sub_tx};line-height:1.7">实时分析网络连通性、ASN 归属、丢包率与代理质量评分，适用于服务器运维排查与链路监控。</p>
        <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin-top:8px">
          <div style="background:rgba(255,255,255,.05);border:1px solid rgba(148,163,184,.18);border-radius:8px;padding:12px"><div style="color:{sub_tx};font-size:.82em">平均延迟</div><div style="font-size:1.3em;font-weight:700;margin-top:4px">42 ms</div></div>
          <div style="background:rgba(255,255,255,.05);border:1px solid rgba(148,163,184,.18);border-radius:8px;padding:12px"><div style="color:{sub_tx};font-size:.82em">丢包率</div><div style="font-size:1.3em;font-weight:700;margin-top:4px">0.0%</div></div>
        </div>
      </div>
      <div style="width:340px;min-width:320px;background:#ffffff;color:#111827;border-radius:12px;padding:20px;box-shadow:0 12px 32px rgba(0,0,0,.22);display:flex;flex-direction:column;gap:14px">
        <div style="display:flex;gap:8px;border:1px solid #d1d5db;border-radius:8px;padding:7px 10px;color:#6b7280;font-size:.9em">
          {ICO_SEARCH}<span style="flex:1">查找一个节点或域名...</span><span style="background:#111827;color:#fff;padding:1px 8px;border-radius:5px;font-size:.85em">查找</span>
        </div>
        <div style="font-size:1.05em;font-weight:700">AS15169 · Network Check</div>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;font-size:.84em;border-top:1px solid #e5e7eb;padding-top:10px">
          <div><div style="color:#6b7280">国家</div><b>United States</b></div>
          <div><div style="color:#6b7280">区域</div><b>California</b></div>
          <div><div style="color:#6b7280">协议</div><b>IPv6 / QUIC</b></div>
        </div>
        <div style="height:68px;background:linear-gradient(90deg,#fee2e2,#fecaca,#fee2e2);border-radius:8px;display:flex;align-items:center;justify-content:center;color:#991b1b;font-weight:600;font-size:.88em">Geo Topology Preview</div>
        <div style="display:flex;align-items:center;gap:16px">
          <div style="width:76px;height:76px;border-radius:50%;border:7px solid {ring_col};display:flex;flex-direction:column;align-items:center;justify-content:center">
            <span style="font-size:1.35em;font-weight:700">{score}</span><span style="font-size:.65em;color:#6b7280">Score</span>
          </div>
          <div style="flex:1;font-size:.84em;color:#4b5563;line-height:1.5">低风险连接，未检测到异常转发记录。</div>
        </div>
      </div>
    </div>'''


def _inner_docs_content(rng: random.Random) -> str:
    sections = "".join(
        f'<div class="sh" style="margin-top:8px"><span>{s}</span></div>' + "".join(f'<div class="row">{it}</div>' for it in its)
        for s, its in DOCS_NAV_SECTIONS
    )
    return f'''<div style="flex:1;display:flex;overflow:hidden">
      <aside class="side" style="width:230px;min-width:230px;padding:12px">{sections}</aside>
      <article class="main" style="padding:28px 38px;gap:16px">
        <h1>Quick Start Documentation</h1>
        <p style="color:var(--t2);line-height:1.7">Configure local ONNX execution providers and run batch inference on screenshots.</p>
        <pre>{html.escape(CODE_SNIPPETS[1])}</pre>
      </article>
    </div>'''


def build_neg_web_card(rng: random.Random) -> tuple[str, Theme, str]:
    """Full-screen webpage with prominent white search/analytics card (NO privacy boxes)."""
    t = rng.choice([THEMES[0], THEMES[4], THEMES[8]])
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div style="height:44px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;justify-content:space-between;padding:0 24px">
        <b>NetProbe · 质量检测</b>
        <span style="color:var(--t2);font-size:.9em">代理检测 · 路由追踪 · API 文档 · 登录</span>
      </div>
      {_inner_web_search_card(rng, dark_bg=(t in DARK_THEMES))}
    </div>'''
    return body, t, "NetProbe — Browser"


def build_neg_icon_rail_app(rng: random.Random) -> tuple[str, Theme, str]:
    """Colab / Notebook / DevTool with 50px far-left icon toolbar + optional right resource panel (NO privacy boxes!)."""
    t = rng.choice([THEMES[2], THEMES[4], THEMES[5], THEMES[8]])
    show_right = rng.random() < 0.70
    right_panel = '''<aside class="side" style="width:290px;min-width:290px;padding:16px;gap:14px;border-right:none">
      <div style="display:flex;justify-content:space-between;font-weight:600"><span>资源监控</span><span>×</span></div>
      <div style="color:var(--t2);font-size:.88em;line-height:1.6">已连接到 Python 3 GPU 后端<br>Tesla T4 · 15.0 GB VRAM</div>
      <div style="border:1px solid var(--bd);border-radius:6px;padding:10px"><div style="font-size:.82em;color:var(--tm)">系统 RAM</div><div style="font-weight:600;margin:4px 0">2.4 / 12.7 GB</div><div style="height:6px;background:var(--bi);border-radius:3px"><div style="width:24%;height:100%;background:var(--ac);border-radius:3px"></div></div></div>
      <div style="border:1px solid var(--bd);border-radius:6px;padding:10px"><div style="font-size:.82em;color:var(--tm)">GPU RAM</div><div style="font-weight:600;margin:4px 0">3.1 / 15.0 GB</div><div style="height:6px;background:var(--bi);border-radius:3px"><div style="width:21%;height:100%;background:#10b981;border-radius:3px"></div></div></div>
    </aside>''' if show_right else ""
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div style="height:38px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;justify-content:space-between;padding:0 16px;font-size:.9em">
        <span>+ 代码 · + 文本 · ▷ 全部运行</span><span style="color:var(--t2)">T4 (Python 3)</span>
      </div>
      <div class="win-body">
        <nav class="rail" style="width:52px;min-width:52px">{ICO_LIST}{ICO_SEARCH}{ICO_CODE}{ICO_KEY}{ICO_FOLDER}{ICO_GEAR}</nav>
        <main class="main" style="padding:18px 24px;gap:14px">
          <pre>!nvidia-smi --query-gpu=name,memory.total --format=csv
name, memory.total [MiB]
Tesla T4, 15360 MiB</pre>
          <pre>{html.escape(CODE_SNIPPETS[0])}</pre>
        </main>
        {right_panel}
      </div>
    </div>'''
    return body, t, "Notebook — Workspace"


def build_neg_nav_app(rng: random.Random) -> tuple[str, Theme, str]:
    """Clash Verge / Utility Settings style app with left icon+text nav menu (NO privacy boxes!)."""
    t = rng.choice([THEMES[6], THEMES[0], THEMES[7], THEMES[8]])
    menu = rng.choice(APP_NAV_MENUS)
    act = rng.randint(0, 3)
    icons = [ICO_HOME, ICO_GLOBE, ICO_LIST, ICO_CODE, ICO_KEY, ICO_FILE, ICO_SEARCH, ICO_GEAR]
    nav_rows = "".join(
        f'<div class="row{" act" if i==act else ""}" style="padding:9px 14px;gap:14px;font-weight:500">{icons[i%len(icons)]}<span>{label}</span></div>'
        for i, label in enumerate(menu)
    )
    nodes = [
        ("US-West-01", "Hysteria2", "191"), ("US-East-02", "Vless", "201"),
        ("JP-Tokyo-01", "Vless", "80"), ("SG-Core-03", "Direct", "112"),
    ]
    ncards = "".join(
        f'<div style="background:var(--bs);border:1px solid var(--bd);border-radius:8px;padding:12px;display:flex;justify-content:space-between;align-items:center">'
        f'<div><div style="font-weight:600">{n}</div><div style="color:var(--tm);font-size:.8em;margin-top:4px">{proto} · UDP</div></div>'
        f'<span style="color:#10b981;font-weight:600">{ms}</span></div>'
        for n, proto, ms in nodes
    )
    body = f'''<div class="win-body">
      <aside class="side" style="width:190px;min-width:190px;padding:14px 10px;gap:6px">
        <div style="font-size:1.15em;font-weight:700;padding:4px 10px 10px">NetTool <span style="background:var(--bg);color:#fff;font-size:.65em;padding:2px 6px;border-radius:4px">v2</span></div>
        {nav_rows}
        <div style="margin-top:auto;padding:10px;border-top:1px solid var(--bd);font-size:.85em;color:var(--t2)">↑ 22.0 KB/s · ↓ 4.1 KB/s</div>
      </aside>
      <main class="main" style="padding:20px 24px;gap:16px">
        <div style="display:flex;justify-content:space-between;align-items:center"><h3>{menu[act]}</h3><span style="background:var(--ac);color:#fff;padding:4px 12px;border-radius:6px;font-size:.86em">规则模式</span></div>
        <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:12px">{ncards}</div>
      </main>
    </div>'''
    return body, t, "NetTool Desktop"


def build_neg_github_web(rng: random.Random) -> tuple[str, Theme, str]:
    """GitHub repo / article / form webpage with right About column (NO privacy boxes)."""
    t = rng.choice([THEMES[0], THEMES[7], THEMES[8], THEMES[9]])
    rows = "".join(
        f'<div style="display:flex;justify-content:space-between;padding:8px 14px;border-bottom:1px solid var(--bd);font-size:.9em">'
        f'<span style="display:flex;align-items:center;gap:8px">{ICO_FOLDER if i < 3 else ICO_FILE}<span>{name}</span></span>'
        f'<span style="color:var(--tm)">feat: update pipeline config</span><span style="color:var(--tm)">2 days ago</span></div>'
        for i, name in enumerate(["synth", "sdk", "colab", "README.md", "pyproject.toml", "LICENSE"])
    )
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div class="hdr" style="background:var(--bs)"><span>open-org / ui-privacy-redact</span><span style="font-size:.86em;color:var(--t2)">★ Star 1.2k · Fork 148</span></div>
      <div style="flex:1;display:flex;gap:24px;padding:24px 36px;overflow:hidden">
        <div style="flex:1;display:flex;flex-direction:column;gap:14px;min-width:0">
          <div style="display:flex;justify-content:space-between"><span class="box" style="padding:4px 12px">main ▾</span><span class="box" style="background:var(--ac);color:#fff;border:none;padding:4px 12px">&lt;&gt; Code</span></div>
          <div style="border:1px solid var(--bd);border-radius:8px;overflow:hidden;background:var(--bs)">{rows}</div>
          <div style="border:1px solid var(--bd);border-radius:8px;padding:16px;background:var(--bs)">
            <h3 style="margin-bottom:8px">README.md</h3>
            <p style="color:var(--t2);line-height:1.65">Offline ONNX privacy region detector for desktop and browser screenshots. Zero cloud calls.</p>
          </div>
        </div>
        <aside style="width:260px;min-width:240px;display:flex;flex-direction:column;gap:12px">
          <b>About</b>
          <p style="color:var(--t2);font-size:.9em;line-height:1.55">Lightweight on-device model to locate chat sidebars, contact lists, project trees, and browser tab strips.</p>
          <div style="display:flex;flex-wrap:wrap;gap:6px;font-size:.8em">
            <span class="box" style="padding:2px 8px">onnx</span><span class="box" style="padding:2px 8px">privacy</span><span class="box" style="padding:2px 8px">yolo11</span>
          </div>
        </aside>
      </div>
    </div>'''
    return body, t, "GitHub — ui-privacy-redact"


def build_neg_terminal(rng: random.Random) -> tuple[str, Theme, str]:
    """Dark/light terminal console & log viewer (NO privacy boxes)."""
    t = rng.choice([THEMES[2], THEMES[5], THEMES[7], THEMES[8]])
    logs = "\n".join([
        "$ python -m sdk.detector --model models/ui_privacy_v2.onnx --image test.png",
        "[INFO] Loading ONNX session with CPUExecutionProvider (imgsz=960)",
        "[INFO] Inference finished in 41.2 ms -> 2 regions detected",
        "  - chat_sidebar (0.94) bbox=[4, 451, 259, 1000]",
        "  - project_tree (0.96) bbox=[4, 3, 261, 442]",
        "$ pytest tests/ -q",
        "14 passed in 0.82s",
    ])
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden;padding:16px 20px;gap:12px">
      <div style="display:flex;gap:10px;border-bottom:1px solid var(--bd);padding-bottom:8px;font-size:.88em">
        <span style="color:var(--ac);font-weight:600">PowerShell 7</span><span style="color:var(--tm)">Ubuntu WSL</span><span style="color:var(--tm)">Output</span>
      </div>
      <pre style="flex:1;line-height:1.7;border:none;background:transparent;padding:4px">{html.escape(logs)}</pre>
    </div>'''
    return body, t, "Windows Terminal"


POSITIVE_BUILDERS = [
    (build_ai_workspace, 0.28),
    (build_im_desktop, 0.28),
    (build_ide_workspace, 0.20),
    (build_browser_vertical_tabs, 0.24),
]

NEGATIVE_BUILDERS = [
    (build_neg_web_card, 0.28),
    (build_neg_icon_rail_app, 0.26),
    (build_neg_nav_app, 0.20),
    (build_neg_github_web, 0.14),
    (build_neg_terminal, 0.12),
]


def _pick_weighted(rng: random.Random, items):
    fns, weights = zip(*items)
    return rng.choices(fns, weights=weights, k=1)[0]


def _wrap_window(
    win_id: str,
    z_index: int,
    rect: tuple[int, int, int, int],
    theme: Theme,
    font_size: int,
    title: str,
    inner_html: str,
    floating: bool,
) -> str:
    x, y, w, h = rect
    cls = "win floating" if floating else "win"
    style = f"left:{x}px;top:{y}px;width:{w}px;height:{h}px;z-index:{z_index};{_theme_vars(theme, font_size)}"
    titlebar = (
        f'<div class="win-bar"><span class="tr">{html.escape(title)}</span>'
        f'<span class="win-btns"><span>—</span><span>□</span><span>×</span></span></div>'
        if floating
        else ""
    )
    return f'<div class="{cls}" data-win-id="{win_id}" data-z="{z_index}" style="{style}">{titlebar}{inner_html}</div>'


def render_scene(rng: random.Random, vw: int, vh: int) -> tuple[str, dict]:
    """Render either a single-window scene or a complex multi-window layered desktop composite."""
    mode = rng.choices(
        ["multi_window_browser_bg", "multi_window_desktop", "single_pos", "single_neg"],
        weights=[0.30, 0.25, 0.28, 0.17],
        k=1,
    )[0]

    windows_html: list[str] = []
    tags: list[str] = []
    wallpaper = rng.choice(WALLPAPERS)
    show_taskbar = mode in ("multi_window_desktop", "multi_window_browser_bg") and rng.random() < 0.70
    usable_h = vh - (40 if show_taskbar else 0)

    if mode == "single_pos":
        fn = _pick_weighted(rng, POSITIVE_BUILDERS)
        inner, th, title = fn(rng)
        windows_html.append(_wrap_window("w0", 0, (0, 0, vw, vh), th, rng.choice([12, 13, 14]), title, inner, False))
        tags.append(fn.__name__)

    elif mode == "single_neg":
        fn = _pick_weighted(rng, NEGATIVE_BUILDERS)
        inner, th, title = fn(rng)
        windows_html.append(_wrap_window("w0", 0, (0, 0, vw, vh), th, rng.choice([12, 13, 14]), title, inner, False))
        tags.append(fn.__name__)

    elif mode == "multi_window_browser_bg":
        # Fullscreen background (browser vertical tabs, web search card, or icon-rail app) + 1 floating foreground app
        bg_fn = rng.choices(
            [build_browser_vertical_tabs, build_neg_web_card, build_neg_icon_rail_app, build_ai_workspace],
            weights=[0.40, 0.25, 0.20, 0.15],
            k=1,
        )[0]
        inner0, th0, title0 = bg_fn(rng)
        windows_html.append(_wrap_window("w0", 0, (0, 0, vw, usable_h), th0, rng.choice([12, 13]), title0, inner0, False))
        tags.append(f"bg:{bg_fn.__name__}")

        fg_fn = _pick_weighted(rng, POSITIVE_BUILDERS[:3] + NEGATIVE_BUILDERS)
        inner1, th1, title1 = fg_fn(rng)
        fw = rng.randint(int(vw * 0.44), int(vw * 0.68))
        fh = rng.randint(int(usable_h * 0.56), int(usable_h * 0.84))
        fx = rng.randint(int(vw * 0.06), max(int(vw * 0.08), vw - fw - 16))
        fy = rng.randint(int(usable_h * 0.08), max(int(usable_h * 0.10), usable_h - fh - 12))
        windows_html.append(_wrap_window("w1", 10, (fx, fy, fw, fh), th1, rng.choice([12, 13]), title1, inner1, True))
        tags.append(f"fg:{fg_fn.__name__}")

    else:
        # Wallpaper desktop + 2 overlapping floating windows (mix of positive & hard-negative apps!)
        n_wins = rng.choices([2, 3], weights=[0.75, 0.25], k=1)[0]
        all_pool = POSITIVE_BUILDERS + [(fn, w * 0.7) for fn, w in NEGATIVE_BUILDERS]
        for idx in range(n_wins):
            fn = _pick_weighted(rng, all_pool)
            inner, th, title = fn(rng)
            fw = rng.randint(int(vw * 0.45), int(vw * 0.70))
            fh = rng.randint(int(usable_h * 0.58), int(usable_h * 0.86))
            if idx == 0:
                fx = rng.randint(12, max(16, int(vw * 0.18)))
                fy = rng.randint(12, max(16, int(usable_h * 0.14)))
            else:
                fx = rng.randint(int(vw * 0.20), max(int(vw * 0.22), vw - fw - 14))
                fy = rng.randint(int(usable_h * 0.10), max(int(usable_h * 0.12), usable_h - fh - 12))
            windows_html.append(
                _wrap_window(f"w{idx}", (idx + 1) * 10, (fx, fy, fw, fh), th, rng.choice([12, 13]), title, inner, True)
            )
            tags.append(f"w{idx}:{fn.__name__}")

    taskbar = '<div class="taskbar"><span>⊞</span><span>🔍</span><span>💬</span><span>📁</span><span>🌐</span></div>' if show_taskbar else ""
    doc = f'''<!doctype html><html><head><meta charset="utf-8"><style>{SHARED_CSS}</style></head>
    <body><div class="desktop" style="background:{wallpaper}">{"".join(windows_html)}{taskbar}</div></body></html>'''
    return doc, {"mode": mode, "windows": tags}
