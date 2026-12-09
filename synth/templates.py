"""v3 Composable UI templates covering all red-team failure modes & multi-window composites.

Positive builders:
- AI Workspace (Projects + Conversations, left/right, dark/light, borderless variants)
- IM Desktop (QQ/WeChat/Feishu, rich avatars, right member list, embedded chat mini-cards)
- Channel Workspace (Slack/Discord branded purple/teal/charcoal `# channel` + DMs/Members)
- IDE Workspace (left OR right flipped `project_tree` Explorer + optional AI history)
- Browser Vertical Tabs (Edge/Arc vertical tabs + bookmark bar + web card/docs/chat)
- Browser Horizontal Tabs (Chrome/Firefox classic top multi-tab strip + bookmark bar)

Hard-negative builders (ZERO data-privacy-class):
- Web search/analytics white card (IPQS lookalike)
- Narrow 50px icon rail app (Colab/DevTools lookalike)
- App nav menu (Clash/Settings lookalike)
- GitHub repo / Issues feed / Table / File Explorer
- Terminal console
- Music / media player (left playlist / queue + playback transport bar)
- Design / 3D inspector (left LAYERS/OUTLINER + canvas + right PROPERTIES)
"""

from __future__ import annotations

import html
import random
from dataclasses import dataclass

from .content_pool import (
    APP_NAV_MENUS,
    BOOKMARK_ITEMS,
    BROWSER_TAB_TITLES,
    CHANNEL_NAMES,
    CODE_SNIPPETS,
    DOCS_NAV_SECTIONS,
    GROUP_MEMBERS,
    IDE_FILES,
    IM_CONTACTS,
    MEDIA_TRACKS,
    PROJECT_NAMES,
    REL_TIMESTAMPS,
    sample_conversation_titles,
)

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

BRANDED_SIDEBAR_PALETTES = [
    ("#3f0e40", "#350d36", "#522653", "#e2d4e3", "#bcabbc", "#ffffff", "#1d1c1d"),  # Slack aubergine + white main
    ("#1b2836", "#141f2a", "#2b3e52", "#d8e4f0", "#8da6bf", "#ffffff", "#1f2937"),  # Slack blue + white main
    ("#123b38", "#0c2c29", "#1d524e", "#d2ecea", "#8ab9b5", "#f8fafc", "#111827"),  # Teal + light main
    ("#2b2d31", "#1e1f22", "#3f4147", "#b5bac1", "#949ba4", "#313338", "#f2f3f5"),  # Discord dark
    ("#1f2228", "#16181d", "#2c313a", "#c9d1d9", "#8b949e", "#242830", "#e6edf3"),  # Mattermost dark
]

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
    return f'<span style="width:12px;height:12px;min-width:12px;border-radius:3px;background:{c1};display:inline-block;flex-shrink:0"></span>'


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
# POSITIVE APP BUILDERS (6 distinct families)
# ---------------------------------------------------------------------------

def build_ai_workspace(rng: random.Random) -> tuple[str, Theme, str]:
    t = rng.choice(THEMES[:10])
    sw = rng.randint(215, 325)
    lang = rng.choice(["mixed", "en", "zh"])
    borderless = rng.random() < 0.35
    ultra_low_contrast = borderless and (rng.random() < 0.70)
    unified_mixed = (not ultra_low_contrast) and (rng.random() < 0.35)
    show_proj = (not ultra_low_contrast) and (not unified_mixed) and (rng.random() < 0.58)
    rtl = " rtl" if rng.random() < 0.16 else ""

    # Ultra-low-contrast borderless variant (2-4 RGB step diff, no divider/search/footer)
    if ultra_low_contrast:
        if rng.random() < 0.80:
            bg_main, bg_side = rng.choice([("#1f2022", "#1d1e20"), ("#27282b", "#242528"), ("#181a1d", "#161719")])
            tx1, tx2, tm = "#e8eaed", "#9aa0a6", "#6b7280"
        else:
            bg_main, bg_side = ("#ffffff", "#f9fafb")
            tx1, tx2, tm = "#111827", "#4b5563", "#9ca3af"
        chats = sample_conversation_titles(rng, rng.randint(15, 22), lang)
        ac = rng.randint(0, 4)
        crows = "".join(
            f'<div style="display:flex;justify-content:space-between;align-items:center;padding:7px 10px;'
            f'border-radius:6px;color:{tx1 if i==ac else tx2}">'
            f'<span class="tr" style="flex:1">{html.escape(c)}</span>'
            f'<span style="color:{tm};font-size:.82em;flex-shrink:0;margin-left:8px">{rng.choice(REL_TIMESTAMPS)}</span></div>'
            for i, c in enumerate(chats)
        )
        body = f'''<div class="win-body{rtl}" style="background:{bg_main};color:{tx1}">
          <aside style="width:{sw}px;min-width:{sw}px;background:{bg_side};padding:14px 10px;display:flex;flex-direction:column;gap:8px;overflow:hidden">
            <div style="color:{tm};font-size:.8em;padding:0 10px;letter-spacing:.4px">{rng.choice(["RECENT SESSIONS","CONVERSATIONS","历史对话"])}</div>
            <div style="flex:1;overflow:hidden" data-privacy-class="chat_sidebar">{crows}</div>
          </aside>
          <main style="flex:1;background:{bg_main};padding:32px 48px;display:flex;flex-direction:column;gap:16px;overflow:hidden">
            <h2 style="font-size:1.25em">{html.escape(chats[ac])}</h2>
            <p style="color:{tx2};line-height:1.7;max-width:680px">Minimal borderless conversation workspace with subtle luminance separation between navigation and content.</p>
            <pre>{html.escape(rng.choice(CODE_SNIPPETS))}</pre>
          </main>
        </div>'''
        return body, t, "AI Workspace"

    # Unified mixed project-group + timestamped conversation sidebar (Antigravity / Cursor desktop style)
    if unified_mixed:
        projs = rng.sample(PROJECT_NAMES, k=rng.randint(8, 12))
        mixed_rows: list[str] = []
        for idx, pname in enumerate(projs):
            mixed_rows.append(
                f'<div class="row" style="padding:4px 8px;font-size:.9em">{ICO_FOLDER}'
                f'<span class="tr" style="flex:1;font-weight:500">{html.escape(pname)}</span></div>'
            )
            if idx < rng.randint(3, 5):
                for j, title in enumerate(sample_conversation_titles(rng, rng.randint(1, 3), lang)):
                    act = " act" if (idx == 0 and j == 0) else ""
                    mixed_rows.append(
                        f'<div class="row sub{act}" style="padding:4px 8px 4px 20px;font-size:.86em">'
                        f'<span class="tr" style="flex:1">{html.escape(title)}</span>'
                        f'<span class="ts">{rng.choice(REL_TIMESTAMPS)}</span></div>'
                    )
        body = f'''<div class="win-body{rtl}">
          <aside class="side" style="width:{sw}px;min-width:{sw}px;padding:8px 7px;gap:6px;{"border:none;" if borderless else ""}">
            <div class="row" style="padding:5px 8px;font-size:.9em">{ICO_PLUS}<span>New Conversation</span></div>
            <div class="row" style="padding:4px 8px;font-size:.86em">{ICO_LIST}<span>Automations</span></div>
            <div style="flex:1;overflow:hidden;display:flex;flex-direction:column;gap:1px" data-privacy-class="chat_sidebar">
              <div class="sh"><span>Projects</span></div>
              {"".join(mixed_rows)}
            </div>
            <div class="row" style="border-top:1px solid var(--bd);border-radius:0;padding-top:6px">{ICO_GEAR}<span>Settings</span></div>
          </aside>
          <main class="main" style="padding:18px 28px;gap:14px">
            <div class="hdr" style="padding:0 0 10px;height:auto"><span>{html.escape(projs[0])}</span><span style="color:var(--tm)">Agent</span></div>
            <pre>{html.escape(rng.choice(CODE_SNIPPETS))}</pre>
            <div class="box" style="margin-top:auto;justify-content:space-between"><span>Ask anything...</span><span>↵</span></div>
          </main>
        </div>'''
        return body, t, "AI Workspace"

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
    border_style = "border:none;" if borderless else ""
    body = f'''<div class="win-body{rtl}">
      <aside class="side" style="width:{sw}px;min-width:{sw}px;padding:10px 9px;gap:8px;{border_style}">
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
        <div style="align-self:flex-end;background:var(--ba);padding:10px 14px;border-radius:12px">Check occlusion-aware bounding box clipping across overlapping windows.</div>
        <pre>{html.escape(rng.choice(CODE_SNIPPETS))}</pre>
        <div class="box" style="margin-top:auto;justify-content:space-between"><span>Ask anything...</span><span>↵</span></div>
      </main>
    </div>'''
    return body, t, "AI Workspace"


def _embedded_chat_mini_image(rng: random.Random) -> str:
    """Miniature monitoring/IP-speedtest/status card sent INSIDE a chat bubble (UNLABELED hard negative inside positive IM!)."""
    dark = rng.random() < 0.75
    bg = "#11151b" if dark else "#f8fafc"
    card = "#181d25" if dark else "#ffffff"
    bd = "#2a313d" if dark else "#e2e8f0"
    tx = "#e5e7eb" if dark else "#111827"
    sub = "#9ca3af" if dark else "#64748b"
    items = [("ChatGPT", "Native", "#10b981"), ("Claude", "Unlocked", "#10b981"), ("Netflix", "Originals", "#f59e0b"), ("Disney+", "Native", "#10b981"), ("TikTok", "US", "#3b82f6"), ("Spotify", "OK", "#10b981")]
    col_rows = "".join(
        f'<div style="display:flex;align-items:center;justify-content:space-between;gap:6px;padding:3px 0;font-size:10px;border-bottom:1px solid {bd}">'
        f'<span style="display:flex;align-items:center;gap:4px;color:{sub}"><span style="width:7px;height:7px;border-radius:50%;background:{c}"></span>{k}</span>'
        f'<span style="color:{c};font-weight:600">{v}</span></div>'
        for k, v, c in items
    )
    return f'''<div style="align-self:flex-end;background:{bg};color:{tx};border:1px solid {bd};border-radius:10px;padding:10px;width:390px;max-width:85%">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:11px;font-weight:700">
        <span>198.51.100.{rng.randint(10, 240)} · Quality Report</span>
        <span style="background:#10b981;color:#fff;padding:1px 7px;border-radius:99px;font-size:10px">Score {rng.randint(85, 99)}</span>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
        <div style="background:{card};border:1px solid {bd};border-radius:6px;padding:6px 8px">{col_rows}</div>
        <div style="background:{card};border:1px solid {bd};border-radius:6px;padding:6px 8px">{col_rows}</div>
      </div>
    </div>'''


def build_im_desktop(rng: random.Random) -> tuple[str, Theme, str]:
    """QQ NT / WeChat / Feishu style with optional right member list AND embedded chat mini-images."""
    t = rng.choice([THEMES[4], THEMES[0], THEMES[10], THEMES[11], THEMES[7], THEMES[8]])
    lw = rng.randint(220, 290)
    show_rail = rng.random() < 0.85
    show_members = rng.random() < 0.55
    embed_mini = rng.random() < 0.55
    rad = rng.choice(["50%", "8px", "4px"])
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
        f'<nav class="rail">{_rich_avatar(rng, 2, "U", size=30, radius="50%")}{ICO_CHAT}{ICO_LIST}{ICO_FOLDER}{ICO_GEAR}</nav>'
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
            <div style="color:var(--t2);font-size:.86em;line-height:1.45">Release review scheduled for Friday 15:00.</div>
          </div>
          <div style="flex:1;overflow:hidden;padding-top:6px" data-privacy-class="contact_list">
            <div class="sh"><span>群聊成员 293</span>{ICO_SEARCH}</div>
            {"".join(mrows)}
          </div>
        </aside>'''

    mini_card = _embedded_chat_mini_image(rng) if embed_mini else ""
    body = f'''<div class="win-body">
      {rail}
      <aside class="side" style="width:{lw}px;min-width:{lw}px">
        <div style="padding:9px;border-bottom:1px solid var(--bd)"><div class="box">{ICO_SEARCH}<span>搜索</span></div></div>
        <div style="flex:1;overflow:hidden" data-privacy-class="contact_list">{"".join(items)}</div>
      </aside>
      <section class="main">
        <div class="hdr"><span class="tr">{html.escape(contacts[ac][0])}</span><span>⋯</span></div>
        <div style="flex:1;padding:16px;display:flex;flex-direction:column;gap:12px;overflow:hidden">
          {mini_card}
          <div style="max-width:72%;padding:10px 14px;border-radius:10px;background:var(--bs);border:1px solid var(--bd)">刚才测了一下 v3 的本地推理耗时，CPU 稳定在 50ms 左右。</div>
          <div style="align-self:flex-end;max-width:72%;padding:10px 14px;border-radius:10px;background:var(--ac);color:#fff">收到，聊天里的测速小图不能被误框。</div>
        </div>
        <div style="height:82px;border-top:1px solid var(--bd);padding:10px 16px;color:var(--tm)">输入消息...</div>
      </section>
      {members_html}
    </div>'''
    return body, t, "IM Messenger"


def build_channel_workspace(rng: random.Random) -> tuple[str, Theme, str]:
    """Slack / Discord / Mattermost `# channel` sidebar + DMs / right-hand online members."""
    bg_side, bg_rail, bd_side, tx_side, mut_side, bg_main, tx_main = rng.choice(BRANDED_SIDEBAR_PALETTES)
    is_discord = rng.random() < 0.50
    sw = rng.randint(215, 270)
    chs = rng.sample(CHANNEL_NAMES, k=rng.randint(7, 12))
    act_ch = rng.randint(0, 3)

    ch_rows = "".join(
        f'<div style="padding:5px 12px;border-radius:6px;margin:1px 6px;color:{"#fff" if i==act_ch else tx_side};'
        f'background:{"rgba(255,255,255,0.14)" if i==act_ch else "transparent"};font-weight:{"600" if i==act_ch else "400"}">'
        f'# {c}</div>'
        for i, c in enumerate(chs)
    )

    server_rail = ""
    if is_discord or rng.random() < 0.45:
        dots = "".join(
            f'<div style="width:38px;height:38px;border-radius:{"12px" if i==0 else "50%"};background:{AVATAR_PALETTES[i%len(AVATAR_PALETTES)][0]};color:#fff;font-weight:700;display:flex;align-items:center;justify-content:center">{chr(65+i)}</div>'
            for i in range(rng.randint(4, 7))
        )
        server_rail = f'<nav style="width:60px;min-width:60px;background:{bg_rail};display:flex;flex-direction:column;align-items:center;padding:12px 0;gap:10px">{dots}</nav>'

    dm_section = ""
    right_members = ""
    m_sample = rng.sample(GROUP_MEMBERS, k=rng.randint(8, len(GROUP_MEMBERS)))
    m_rows = "".join(
        f'<div style="display:flex;align-items:center;gap:8px;padding:5px 12px;color:{tx_side}">'
        f'{_rich_avatar(rng, idx, name, size=24, radius="50%" if is_discord else "5px")}'
        f'<span class="tr" style="flex:1">{html.escape(name)}</span>'
        f'<span style="width:8px;height:8px;border-radius:50%;background:#2bac76;flex-shrink:0"></span></div>'
        for idx, (name, _, _) in enumerate(m_sample)
    )

    if is_discord:
        # Discord 3-column: channels on left (`chat_sidebar`), members on right (`contact_list`)
        right_members = f'''<aside style="width:215px;min-width:215px;background:{bg_side};border-left:1px solid {bd_side};padding:12px 0;overflow:hidden" data-privacy-class="contact_list">
          <div style="font-size:.78em;font-weight:700;color:{mut_side};padding:4px 12px 8px">ONLINE — {len(m_sample)}</div>
          {m_rows}
        </aside>'''
    else:
        # Slack stacked: channels (`chat_sidebar`) on top + Direct Messages (`contact_list`) below
        dm_section = f'''<div style="flex:1;overflow:hidden;margin-top:8px" data-privacy-class="contact_list">
          <div style="font-size:.78em;font-weight:700;color:{mut_side};padding:4px 12px">Direct Messages</div>
          {m_rows}
        </div>'''

    body = f'''<div class="win-body" style="background:{bg_main};color:{tx_main}">
      {server_rail}
      <aside style="width:{sw}px;min-width:{sw}px;background:{bg_side};border-right:1px solid {bd_side};display:flex;flex-direction:column;padding:10px 0;overflow:hidden">
        <div style="padding:2px 14px 10px;border-bottom:1px solid {bd_side};color:#fff;font-weight:700;font-size:1.05em">{rng.choice(["Acme Workspace","Builders Guild","Core Engineering"])} ▾</div>
        <div style="padding-top:8px;{"flex:1;overflow:hidden" if is_discord else ""}" data-privacy-class="chat_sidebar">
          <div style="font-size:.78em;font-weight:700;color:{mut_side};padding:4px 12px">{rng.choice(["TEXT CHANNELS","Channels"])}</div>
          {ch_rows}
        </div>
        {dm_section}
      </aside>
      <main style="flex:1;display:flex;flex-direction:column;background:{bg_main};color:{tx_main};overflow:hidden">
        <div style="height:48px;border-bottom:1px solid rgba(128,128,128,.2);display:flex;align-items:center;padding:0 20px;font-weight:700"># {chs[act_ch]}</div>
        <div style="flex:1;padding:22px;display:flex;flex-direction:column;gap:14px">
          <div><b>Alex</b> <span style="opacity:.55;font-size:.82em">10:14 AM</span><div style="margin-top:4px;opacity:.88">Pushed the v3 synthetic channel generator and ONNX export script.</div></div>
          <div><b>Sarah</b> <span style="opacity:.55;font-size:.82em">10:18 AM</span><div style="margin-top:4px;opacity:.88">Running the 14-case red-team stress suite now.</div></div>
        </div>
      </main>
      {right_members}
    </div>'''
    return body, THEMES[0], "Team Channels"


def build_ide_workspace(rng: random.Random) -> tuple[str, Theme, str]:
    """IDE workspace with Explorer on LEFT or RIGHT, optional icon rail, and SVG/emoji/minimal tree icons."""
    t = rng.choice([THEMES[5], THEMES[0], THEMES[7], THEMES[8], THEMES[9], THEMES[11]])
    tw = rng.randint(210, 280)
    flip_right = rng.random() < 0.45
    show_rail = rng.random() < 0.60
    icon_style = rng.choices(["svg", "emoji", "minimal"], weights=[0.42, 0.38, 0.20], k=1)[0]
    has_other_chat = (not flip_right or rng.random() < 0.25) and (rng.random() < 0.30)
    simple_header = rng.random() < 0.35

    rows = []
    for name, is_dir, ch in IDE_FILES:
        if is_dir:
            if icon_style == "emoji":
                rows.append(f'<div class="row" style="padding:4px 10px">▾ 📁 <span class="tr">{name}</span></div>')
            elif icon_style == "minimal":
                rows.append(f'<div class="row" style="padding:4px 10px">▾ <span class="tr" style="font-weight:600">{name}</span></div>')
            else:
                rows.append(f'<div class="row" style="padding:4px 10px">▾ {ICO_FOLDER}<span class="tr">{name}</span></div>')
            for fn, ext, gf in ch:
                act = " act" if fn == "detector.py" else ""
                if icon_style == "emoji":
                    rows.append(f'<div class="row{act}" style="padding:4px 10px 4px 24px"><span style="color:var(--t2);font-size:.82em;font-weight:600;width:28px">{ext}</span><span class="tr" style="flex:1">{fn}</span></div>')
                else:
                    rows.append(f'<div class="row{act}" style="padding:4px 10px 4px 24px"><span style="color:var(--ac);font-size:.74em;font-weight:700;width:24px">{ext}</span><span class="tr" style="flex:1">{fn}</span><span style="color:#e2c08d;font-size:.82em">{gf}</span></div>')
        else:
            if icon_style == "emoji":
                rows.append(f'<div class="row" style="padding:4px 10px 4px 12px">📄 <span class="tr">{name}</span></div>')
            elif icon_style == "minimal":
                rows.append(f'<div class="row" style="padding:4px 10px 4px 16px"><span class="tr">{name}</span></div>')
            else:
                rows.append(f'<div class="row" style="padding:4px 10px 4px 14px">{ICO_FILE}<span class="tr">{name}</span></div>')

    chat_panel = ""
    if has_other_chat:
        rc = "".join(f'<div class="row"><span class="tr" style="flex:1">{html.escape(x)}</span><span class="ts">{rng.choice(REL_TIMESTAMPS)}</span></div>' for x in sample_conversation_titles(rng, 12, "mixed"))
        chat_panel = f'<aside class="side" style="width:245px;min-width:245px;padding:6px" data-privacy-class="chat_sidebar"><div class="sh"><span>AGENT HISTORY</span></div>{rc}</aside>'

    code = "".join(f'<div style="display:flex;padding:0 14px;line-height:1.6"><span style="width:32px;color:var(--tm);text-align:right;margin-right:14px">{i+1}</span><span class="tr">{html.escape(ln)}</span></div>' for i, ln in enumerate(rng.choice(CODE_SNIPPETS).strip().splitlines()))
    rail_html = f'<div class="rail" style="width:42px;min-width:42px">{ICO_FILE}{ICO_SEARCH}{ICO_CHAT}{ICO_GEAR}</div>' if show_rail else ""
    if simple_header:
        editor_hdr = '<div style="padding:10px 18px;border-bottom:1px solid var(--bd);color:var(--t2);font-size:.92em">detector.py — ui-privacy-redact</div>'
    else:
        editor_hdr = (
            '<div style="height:32px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex">'
            '<div style="padding:6px 14px;background:var(--bm);border-top:2px solid var(--ac)">detector.py</div>'
            '<div style="padding:6px 14px;color:var(--t2)">README.md</div></div>'
        )
    rtl_cls = " rtl" if flip_right else ""
    body = f'''<div class="win-body{rtl_cls}">
      {rail_html}
      <aside class="side" style="width:{tw}px;min-width:{tw}px" data-privacy-class="project_tree">
        <div class="sh" style="padding:8px 10px;border-bottom:1px solid var(--bd)"><span>{rng.choice(["EXPLORER","PROJECT FILES","WORKSPACE"])}</span></div>
        {"".join(rows)}
      </aside>
      <main class="main">
        {editor_hdr}
        <div style="flex:1;padding:12px 0;font-family:Consolas,monospace;overflow:hidden">{code}</div>
      </main>
      {chat_panel}
    </div>'''
    return body, t, "detector.py — IDE"


def build_browser_vertical_tabs(rng: random.Random) -> tuple[str, Theme, str]:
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

    inner_kind = rng.choices(["web_card", "web_chat", "docs"], weights=[0.50, 0.25, 0.25], k=1)[0]
    if inner_kind == "web_card":
        inner_html = _inner_web_search_card(rng, dark_bg=(t in DARK_THEMES))
    elif inner_kind == "web_chat":
        chats = sample_conversation_titles(rng, 14, "mixed")
        crows = "".join(f'<div class="row"><span class="tr">{html.escape(c)}</span></div>' for c in chats)
        inner_html = f'''<div style="flex:1;display:flex;overflow:hidden">
          <div class="side" style="width:210px;min-width:210px;padding:8px" data-privacy-class="chat_sidebar"><div class="sh"><span>Today</span></div>{crows}</div>
          <div class="main" style="padding:28px;gap:14px"><h2>Assistant Workspace</h2><p style="color:var(--t2);line-height:1.7">Local ONNX inference keeps screenshots private.</p></div>
        </div>'''
    else:
        inner_html = _inner_docs_content(rng)

    bmark_bar = f'<div style="height:28px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;gap:14px;padding:0 12px;overflow:hidden">{bmarks}</div>' if show_bookmarks else ""
    top_chrome_attr = ' data-privacy-class="browser_tabs"' if show_bookmarks else ""
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div{top_chrome_attr}>
        <div style="height:34px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;padding:0 12px;gap:10px">
          <span style="color:var(--tm)">← → ↻</span>
          <div class="box" style="flex:1;max-width:680px;padding:3px 12px;border-radius:99px;font-size:.86em">https://www.example-check.io/lookup/status</div>
        </div>
        {bmark_bar}
      </div>
      <div class="win-body">
        <aside class="side" style="width:{vtab_w}px;min-width:{vtab_w}px;padding:8px 6px;gap:6px" data-privacy-class="browser_tabs">
          <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:5px;padding-bottom:6px;border-bottom:1px solid var(--bd)">{pinned}</div>
          <div style="flex:1;overflow:hidden;display:flex;flex-direction:column;gap:2px">{trows}</div>
        </aside>
        <div class="main">{inner_html}</div>
      </div>
    </div>'''
    return body, t, "Edge Browser"


def build_browser_horizontal_tabs(rng: random.Random) -> tuple[str, Theme, str]:
    """Chrome / Edge / Firefox / embedded browser unified top chrome (2-15 tabs + URL + optional bookmarks)."""
    t = rng.choice([THEMES[0], THEMES[2], THEMES[4], THEMES[5], THEMES[7], THEMES[8], THEMES[9]])
    compact = rng.random() < 0.45
    n_tabs = rng.randint(2, 5) if compact else rng.randint(8, 15)
    tabs = rng.sample(BROWSER_TAB_TITLES, k=min(n_tabs, len(BROWSER_TAB_TITLES)))
    act = rng.randint(0, len(tabs) - 1)
    tab_h = rng.choice([30, 34]) if compact else 36
    url_h = rng.choice([28, 32]) if compact else 36
    tab_min_w = 110 if compact else 95
    tab_max_w = 210 if compact else 145

    tab_html = "".join(
        f'<div style="display:flex;align-items:center;gap:6px;padding:5px 10px;border-radius:7px 7px 0 0;'
        f'background:{"var(--bs)" if i==act else "transparent"};color:{"var(--t1)" if i==act else "var(--t2)"};'
        f'min-width:{tab_min_w}px;max-width:{tab_max_w}px;font-size:.83em;border-right:1px solid var(--bd)">'
        f'{_favicon_dot(i)}<span class="tr" style="flex:1">{html.escape(title)}</span>'
        f'{"<span style=opacity:.55>×</span>" if compact else ""}</div>'
        for i, title in enumerate(tabs)
    )
    show_bm = rng.random() < (0.35 if compact else 0.85)
    use_star_bm = rng.random() < 0.45
    bm_list = rng.sample(BOOKMARK_ITEMS, k=min(11, len(BOOKMARK_ITEMS)))
    if use_star_bm:
        bmarks = "".join(f'<span style="display:inline-flex;align-items:center;gap:4px;font-size:.82em;color:var(--t2);flex-shrink:0">★ {b}</span>' for b in bm_list)
    else:
        bmarks = "".join(f'<span style="display:inline-flex;align-items:center;gap:4px;font-size:.82em;color:var(--t2);flex-shrink:0">{_favicon_dot(i+3)}{b}</span>' for i, b in enumerate(bm_list))
    bm_bar = f'<div style="height:28px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;gap:14px;padding:0 12px;overflow:hidden">{bmarks}</div>' if show_bm else ""
    sample_url = rng.choice([
        "https://docs.example.org/guides/quickstart",
        "https://github.com/org/private-repo/pulls",
        "eh670.github.io/ui-privacy-redact/",
        "https://console.internal.cloud/deployments",
        "localhost:8080/dashboard",
    ])

    inner = _inner_web_search_card(rng, dark_bg=(t in DARK_THEMES)) if rng.random() < 0.45 else _inner_docs_content(rng)
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div data-privacy-class="browser_tabs">
        <div style="height:{tab_h}px;background:var(--br);display:flex;align-items:flex-end;padding:0 8px;gap:2px;overflow:hidden">{tab_html}<span style="padding:5px 8px;color:var(--tm)">+</span></div>
        <div style="height:{url_h}px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;padding:0 12px;gap:10px">
          <span style="color:var(--tm);font-size:.88em">← → ↻</span>
          <div class="box" style="flex:1;max-width:720px;padding:2px 12px;border-radius:99px;font-size:.84em">{sample_url}</div>
        </div>
        {bm_bar}
      </div>
      <div class="main">{inner}</div>
    </div>'''
    return body, t, "Chrome Browser"


def build_ai_browser_split(rng: random.Random) -> tuple[str, Theme, str]:
    """Modern AI agent desktop split-view: narrow mixed project/chat sidebar + center chat + right embedded browser pane."""
    t = rng.choice([THEMES[0], THEMES[1], THEMES[2], THEMES[5], THEMES[7], THEMES[8]])
    sw = rng.randint(205, 255)
    browser_pct = rng.randint(36, 48)
    lang = rng.choice(["mixed", "en", "zh"])
    projs = rng.sample(PROJECT_NAMES, k=rng.randint(8, 12))
    side_rows: list[str] = []
    for idx, pname in enumerate(projs):
        folder_ico = "📁 " if (idx == 0 and rng.random() < 0.0) else (f"{ICO_FOLDER}" if rng.random() < 0.60 else "📁 ")
        side_rows.append(
            f'<div class="row" style="padding:3px 7px;font-size:.86em">{folder_ico}'
            f'<span class="tr" style="flex:1">{html.escape(pname)}</span></div>'
        )
        if idx < rng.randint(3, 5):
            for j, ctitle in enumerate(sample_conversation_titles(rng, rng.randint(1, 3), lang)):
                act = " act" if (idx == 0 and j == 0) else ""
                side_rows.append(
                    f'<div class="row sub{act}" style="padding:3px 7px 3px 18px;font-size:.82em">'
                    f'<span class="tr" style="flex:1">{html.escape(ctitle)}</span>'
                    f'<span class="ts">{rng.choice(REL_TIMESTAMPS)}</span></div>'
                )

    tabs = rng.sample(BROWSER_TAB_TITLES, k=rng.randint(2, 4))
    act_tab = rng.randint(0, len(tabs) - 1)
    flat_slim = rng.random() < 0.45
    tab_bar_h = 26 if flat_slim else 30
    url_bar_h = 26 if flat_slim else 30
    tab_bg = "var(--bs)" if flat_slim else "var(--br)"
    tab_html = "".join(
        f'<div style="display:flex;align-items:center;gap:5px;padding:{"3px 8px" if flat_slim else "4px 9px"};border-radius:{"4px" if flat_slim else "6px 6px 0 0"};'
        f'background:{"var(--ba)" if (flat_slim and i==act_tab) else ("var(--bs)" if i==act_tab else "transparent")};color:{"var(--t1)" if i==act_tab else "var(--t2)"};'
        f'max-width:175px;font-size:{"0.76em" if flat_slim else "0.8em"}">{_favicon_dot(i)}<span class="tr">{html.escape(title)}</span></div>'
        for i, title in enumerate(tabs)
    )
    url = rng.choice([
        "eh670.github.io/ui-privacy-redact/",
        "github.com/org/internal-agent/pulls",
        "localhost:3000/preview",
        "docs.internal.dev/api/v2",
    ])
    web_body = _inner_web_search_card(rng, dark_bg=(t in DARK_THEMES)) if rng.random() < 0.5 else _inner_docs_content(rng)

    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div class="win-body">
        <aside class="side" style="width:{sw}px;min-width:{sw}px;padding:8px 6px;gap:5px">
          <div class="row" style="padding:4px 7px;font-size:.86em">{ICO_PLUS}<span>New Conversation</span></div>
          <div class="row" style="padding:3px 7px;font-size:.82em">{ICO_LIST}<span>Plugins</span></div>
          <div style="flex:1;overflow:hidden;display:flex;flex-direction:column;gap:1px" data-privacy-class="chat_sidebar">
            <div class="sh"><span>Projects</span></div>
            {"".join(side_rows)}
          </div>
          <div class="row" style="border-top:1px solid var(--bd);border-radius:0;padding-top:5px;font-size:.84em">{ICO_GEAR}<span>Settings</span></div>
        </aside>
        <main class="main" style="padding:18px 24px;gap:12px;border-right:1px solid var(--bd)">
          <div style="font-weight:600;color:var(--t1)">{html.escape(projs[0])}</div>
          <p style="color:var(--t2);line-height:1.65">Inspecting live browser preview alongside local workspace history and code diffs.</p>
          <pre>{html.escape(rng.choice(CODE_SNIPPETS))}</pre>
          <div class="box" style="margin-top:auto;justify-content:space-between"><span>Ask anything...</span><span>↵</span></div>
        </main>
        <section style="width:{browser_pct}%;min-width:240px;display:flex;flex-direction:column;background:var(--bm);overflow:hidden">
          <div data-privacy-class="browser_tabs">
            <div style="height:{tab_bar_h}px;background:{tab_bg};display:flex;align-items:{"center" if flat_slim else "flex-end"};padding:0 6px;gap:3px;overflow:hidden">{tab_html}<span style="padding:3px 6px;color:var(--tm)">+</span></div>
            <div style="height:{url_bar_h}px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;padding:0 10px;gap:8px">
              <span style="color:var(--tm);font-size:.82em">← → ↻</span>
              <div class="box" style="flex:1;padding:1px 10px;border-radius:99px;font-size:.78em">{url}</div>
            </div>
          </div>
          <div class="main">{web_body}</div>
        </section>
      </div>
    </div>'''
    return body, t, "AI Agent + Embedded Browser"


def build_email_client(rng: random.Random) -> tuple[str, Theme, str]:
    """3-pane Outlook / Thunderbird / Apple Mail desktop inbox (`contact_list` middle pane)."""
    t = rng.choice([THEMES[8], THEMES[9], THEMES[0], THEMES[5]])
    subjects = sample_conversation_titles(rng, 12, rng.choice(["en", "mixed"]))
    senders = [n for n, _, _, _ in rng.sample(IM_CONTACTS, k=12)]
    erows = "".join(
        f'<div style="padding:10px 13px;border-bottom:1px solid var(--bd);background:{"var(--ba)" if i==0 else "transparent"}">'
        f'<div style="display:flex;justify-content:space-between;font-weight:700;font-size:.94em"><span class="tr">{html.escape(senders[i])}</span><span class="ts">{rng.choice(REL_TIMESTAMPS)}</span></div>'
        f'<div class="tr" style="color:var(--t1);font-size:.88em;margin-top:2px">{html.escape(subjects[i])}</div>'
        f'<div class="tr" style="color:var(--t2);font-size:.82em;margin-top:2px">Please review the updated document attached to this thread...</div></div>'
        for i in range(12)
    )
    folders = "".join(
        f'<div class="row{" act" if i==0 else ""}" style="padding:6px 12px">{f}</div>'
        for i, f in enumerate(["Inbox (18)", "Starred", "Sent", "Drafts (2)", "Archive", "Spam", "Trash"])
    )
    body = f'''<div class="win-body">
      <aside class="side" style="width:175px;min-width:175px;padding:12px 6px;gap:4px">
        <div style="margin:0 6px 8px;background:var(--ac);color:#fff;padding:7px;border-radius:7px;text-align:center;font-weight:600">+ Compose</div>
        {folders}
      </aside>
      <section class="side" style="width:{rng.randint(290, 350)}px;min-width:280px" data-privacy-class="contact_list">{erows}</section>
      <main class="main" style="padding:26px 34px;gap:14px">
        <h2>{html.escape(subjects[0])}</h2>
        <div style="color:var(--tm);font-size:.86em">From: {html.escape(senders[0])} · Today</div>
        <p style="color:var(--t2);line-height:1.7">Attached is the summary for review prior to next week's release milestone.</p>
      </main>
    </div>'''
    return body, t, "Mail Client"


# ---------------------------------------------------------------------------
# TARGETED HARD-NEGATIVE BUILDERS (ZERO data-privacy-class!)
# ---------------------------------------------------------------------------

def _inner_web_search_card(rng: random.Random, dark_bg: bool = True) -> str:
    bg = "#13161c" if dark_bg else "#f1f5f9"
    hero_tx = "#f1f5f9" if dark_bg else "#0f172a"
    sub_tx = "#94a3b8" if dark_bg else "#475569"
    score = rng.randint(0, 95)
    ring_col = "#10b981" if score < 30 else "#f59e0b"
    return f'''<div style="flex:1;background:{bg};padding:34px 44px;display:flex;gap:36px;align-items:flex-start;overflow:hidden">
      <div style="flex:1;display:flex;flex-direction:column;gap:14px;color:{hero_tx};padding-top:16px">
        <span style="align-self:flex-start;background:rgba(239,68,68,.18);color:#f87171;padding:3px 10px;border-radius:6px;font-size:.82em">网络诊断与质量检测</span>
        <h1 style="font-size:1.7em;line-height:1.3">节点延迟与路由状态检测报告</h1>
        <p style="color:{sub_tx};line-height:1.7">实时分析网络连通性、ASN 归属、丢包率与代理质量评分。</p>
      </div>
      <div style="width:340px;min-width:310px;background:#ffffff;color:#111827;border-radius:12px;padding:20px;box-shadow:0 12px 32px rgba(0,0,0,.22);display:flex;flex-direction:column;gap:14px">
        <div style="display:flex;gap:8px;border:1px solid #d1d5db;border-radius:8px;padding:7px 10px;color:#6b7280;font-size:.9em">
          {ICO_SEARCH}<span style="flex:1">查找一个节点或域名...</span><span style="background:#111827;color:#fff;padding:1px 8px;border-radius:5px;font-size:.85em">查找</span>
        </div>
        <div style="font-size:1.05em;font-weight:700">AS15169 · Network Check</div>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;font-size:.84em;border-top:1px solid #e5e7eb;padding-top:10px">
          <div><div style="color:#6b7280">国家</div><b>US</b></div>
          <div><div style="color:#6b7280">区域</div><b>CA</b></div>
          <div><div style="color:#6b7280">协议</div><b>IPv6</b></div>
        </div>
        <div style="height:64px;background:linear-gradient(90deg,#fee2e2,#fecaca,#fee2e2);border-radius:8px;display:flex;align-items:center;justify-content:center;color:#991b1b;font-weight:600;font-size:.88em">Geo Topology</div>
        <div style="display:flex;align-items:center;gap:16px">
          <div style="width:72px;height:72px;border-radius:50%;border:7px solid {ring_col};display:flex;flex-direction:column;align-items:center;justify-content:center">
            <span style="font-size:1.3em;font-weight:700">{score}</span><span style="font-size:.65em;color:#6b7280">Score</span>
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
    t = rng.choice([THEMES[0], THEMES[4], THEMES[8]])
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div style="height:44px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;justify-content:space-between;padding:0 24px">
        <b>NetProbe · 质量检测</b><span style="color:var(--t2);font-size:.9em">代理检测 · 路由追踪 · API 文档</span>
      </div>
      {_inner_web_search_card(rng, dark_bg=(t in DARK_THEMES))}
    </div>'''
    return body, t, "NetProbe — Browser"


def build_neg_icon_rail_app(rng: random.Random) -> tuple[str, Theme, str]:
    t = rng.choice([THEMES[2], THEMES[4], THEMES[5], THEMES[8]])
    right_panel = '''<aside class="side" style="width:280px;min-width:280px;padding:16px;gap:14px;border-right:none">
      <div style="display:flex;justify-content:space-between;font-weight:600"><span>资源监控</span><span>×</span></div>
      <div style="border:1px solid var(--bd);border-radius:6px;padding:10px"><div style="font-size:.82em;color:var(--tm)">系统 RAM</div><div style="font-weight:600;margin:4px 0">2.4 / 12.7 GB</div></div>
      <div style="border:1px solid var(--bd);border-radius:6px;padding:10px"><div style="font-size:.82em;color:var(--tm)">GPU RAM</div><div style="font-weight:600;margin:4px 0">3.1 / 15.0 GB</div></div>
    </aside>''' if rng.random() < 0.7 else ""
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div style="height:38px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;justify-content:space-between;padding:0 16px;font-size:.9em">
        <span>+ 代码 · + 文本 · ▷ 全部运行</span><span style="color:var(--t2)">T4 (Python 3)</span>
      </div>
      <div class="win-body">
        <nav class="rail" style="width:52px;min-width:52px">{ICO_LIST}{ICO_SEARCH}{ICO_CODE}{ICO_KEY}{ICO_FOLDER}{ICO_GEAR}</nav>
        <main class="main" style="padding:18px 24px;gap:14px"><pre>{html.escape(CODE_SNIPPETS[0])}</pre></main>
        {right_panel}
      </div>
    </div>'''
    return body, t, "Notebook — Workspace"


def build_neg_nav_app(rng: random.Random) -> tuple[str, Theme, str]:
    t = rng.choice([THEMES[6], THEMES[0], THEMES[7], THEMES[8]])
    menu = rng.choice(APP_NAV_MENUS)
    act = rng.randint(0, 3)
    icons = [ICO_HOME, ICO_GLOBE, ICO_LIST, ICO_CODE, ICO_KEY, ICO_FILE, ICO_SEARCH, ICO_GEAR]
    nav_rows = "".join(f'<div class="row{" act" if i==act else ""}" style="padding:9px 14px;gap:14px;font-weight:500">{icons[i%len(icons)]}<span>{label}</span></div>' for i, label in enumerate(menu))
    ncards = "".join(
        f'<div style="background:var(--bs);border:1px solid var(--bd);border-radius:8px;padding:12px;display:flex;justify-content:space-between"><b>{n}</b><span style="color:#10b981">{ms} ms</span></div>'
        for n, ms in [("US-West-01", 191), ("US-East-02", 201), ("JP-Tokyo-01", 80), ("SG-Core-03", 112)]
    )
    body = f'''<div class="win-body">
      <aside class="side" style="width:190px;min-width:190px;padding:14px 10px;gap:6px">
        <div style="font-size:1.15em;font-weight:700;padding:4px 10px 10px">NetTool</div>
        {nav_rows}
        <div style="margin-top:auto;padding:10px;border-top:1px solid var(--bd);font-size:.85em;color:var(--t2)">↑ 22.0 KB/s · ↓ 4.1 KB/s</div>
      </aside>
      <main class="main" style="padding:20px 24px;gap:16px"><h3>{menu[act]}</h3><div style="display:grid;grid-template-columns:repeat(2,1fr);gap:12px">{ncards}</div></main>
    </div>'''
    return body, t, "NetTool Desktop"


def build_neg_media_player(rng: random.Random) -> tuple[str, Theme, str]:
    """Music / video player with left playlist or right Up Next queue (HARD NEGATIVE twin of contact_list!)."""
    t = rng.choice([THEMES[2], THEMES[4], THEMES[7], THEMES[8]])
    queue_right = rng.random() < 0.35
    tracks = rng.sample(MEDIA_TRACKS, k=len(MEDIA_TRACKS))
    qrows = "".join(
        f'<div style="display:flex;align-items:center;gap:10px;padding:7px 10px">'
        f'<div style="width:36px;height:36px;border-radius:4px;background:linear-gradient(135deg,{AVATAR_PALETTES[i%len(AVATAR_PALETTES)][0]},{AVATAR_PALETTES[i%len(AVATAR_PALETTES)][1]});flex-shrink:0"></div>'
        f'<div style="flex:1;min-width:0"><div class="tr" style="font-weight:600">{title}</div><div class="tr" style="color:var(--t2);font-size:.84em">{artist}</div></div>'
        f'<span class="ts">{dur}</span></div>'
        for i, (title, artist, dur) in enumerate(tracks)
    )
    rtl = " rtl" if queue_right else ""
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div class="win-body{rtl}">
        <aside class="side" style="width:260px;min-width:260px;padding:12px 6px;overflow:hidden">
          <div class="sh"><span>{rng.choice(["YOUR LIBRARY · PLAYLISTS","UP NEXT QUEUE"])}</span><span>♫</span></div>
          {qrows}
        </aside>
        <main class="main" style="padding:32px;background:linear-gradient(180deg,var(--ba) 0%,var(--bm) 48%);gap:14px">
          <span style="font-size:.82em;text-transform:uppercase;color:var(--t2)">Playlist · 48 songs</span>
          <h1 style="font-size:2.4em">Deep Focus Mix</h1>
          <div><span style="background:#1db954;color:#000;padding:8px 24px;border-radius:99px;font-weight:700;display:inline-block">▶ Play</span></div>
        </main>
      </div>
      <div style="height:60px;background:var(--br);border-top:1px solid var(--bd);display:flex;align-items:center;justify-content:center;gap:24px;color:var(--t2)">
        <span>◀◀</span><span>⏸</span><span>▶▶</span><span>1:42 / 3:42</span>
      </div>
    </div>'''
    return body, t, "Music Player"


def build_neg_design_tool(rng: random.Random) -> tuple[str, Theme, str]:
    """Figma / Blender / Photoshop workspace with left LAYERS/OUTLINER + canvas + right PROPERTIES (HARD NEGATIVE!)."""
    t = rng.choice([THEMES[5], THEMES[2], THEMES[0], THEMES[8]])
    layers = "".join(
        f'<div style="padding:5px 10px 5px {10+(i%3)*14}px;color:var(--t2);font-size:.9em">◇ {rng.choice(["Frame","Group","Vector","Mesh","Camera"])}_{i:02d}</div>'
        for i in range(1, 20)
    )
    props = "".join(
        f'<div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid var(--bd);font-size:.88em">'
        f'<span style="color:var(--t2)">{k}</span><span style="background:var(--bi);padding:2px 8px;border-radius:4px">{v}</span></div>'
        for k, v in [("X", "142 px"), ("Y", "88 px"), ("Width", "640 px"), ("Height", "360 px"), ("Radius", "12 px"), ("Opacity", "100%"), ("Fill", "#2563EB")]
    )
    body = f'''<div class="win-body">
      <aside class="side" style="width:225px;min-width:225px;padding:10px 4px;overflow:hidden">
        <div class="sh"><span>{rng.choice(["LAYERS","SCENE OUTLINER"])}</span></div>{layers}
      </aside>
      <main class="main" style="align-items:center;justify-content:center">
        <div style="width:380px;height:230px;background:var(--ac);border-radius:14px;display:flex;align-items:center;justify-content:center;color:#fff;font-size:1.6em;font-weight:700">Artboard Canvas</div>
      </main>
      <aside class="side" style="width:230px;min-width:230px;padding:12px;border-right:none">
        <div class="sh" style="padding:0 0 8px"><span>PROPERTIES</span></div>{props}
      </aside>
    </div>'''
    return body, t, "Design Studio"


def build_neg_github_or_terminal(rng: random.Random) -> tuple[str, Theme, str]:
    t = rng.choice([THEMES[0], THEMES[5], THEMES[7], THEMES[8]])
    if rng.random() < 0.55:
        rows = "".join(
            f'<div style="display:flex;justify-content:space-between;padding:8px 14px;border-bottom:1px solid var(--bd);font-size:.9em">'
            f'<span style="display:flex;align-items:center;gap:8px">{ICO_FOLDER if i < 3 else ICO_FILE}<span>{name}</span></span>'
            f'<span style="color:var(--tm)">update pipeline</span><span style="color:var(--tm)">{i+1}d ago</span></div>'
            for i, name in enumerate(["synth", "sdk", "eval", "README.md", "pyproject.toml", "LICENSE"])
        )
        body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
          <div class="hdr" style="background:var(--bs)"><span>open-org / ui-privacy-redact</span><span style="font-size:.86em;color:var(--t2)">★ 1.2k · Issues 12</span></div>
          <div style="flex:1;display:flex;gap:24px;padding:24px 36px;overflow:hidden">
            <div style="flex:1;border:1px solid var(--bd);border-radius:8px;overflow:hidden;background:var(--bs)">{rows}</div>
            <aside style="width:240px;display:flex;flex-direction:column;gap:10px"><b>About</b><p style="color:var(--t2);font-size:.9em">Offline ONNX privacy region detector.</p></aside>
          </div>
        </div>'''
        return body, t, "GitHub Repo"
    logs = "\n".join([
        "$ python -m eval.stress_test --model models/ui_privacy_v3.onnx",
        "[INFO] Running 14 adversarial red-team scenarios...",
        "PASS fp_03_music_player (clean, 48.2ms)",
        "PASS fp_06_design_inspector (clean, 49.1ms)",
        "PASS fn_01_chrome_horiz_tabs (hits=2/2)",
        "PASS fn_02_slack_purple (hits=2/2)",
    ])
    body = f'<div style="flex:1;padding:18px 22px"><pre style="height:100%;line-height:1.7">{html.escape(logs)}</pre></div>'
    return body, t, "Terminal"


def build_neg_spreadsheet_table(rng: random.Random) -> tuple[str, Theme, str]:
    """Excel / Airtable / Notion dense multi-column data table with timestamps & status pills (HARD NEGATIVE)."""
    t = rng.choice([THEMES[8], THEMES[9], THEMES[0], THEMES[5]])
    statuses = [("In Progress", "#2563eb"), ("Done", "#10b981"), ("Review", "#f59e0b"), ("Blocked", "#ef4444")]
    rows = "".join(
        f'<tr><td style="padding:7px 10px;border-bottom:1px solid var(--bd);color:var(--tm)">{i}</td>'
        f'<td style="padding:7px 10px;border-bottom:1px solid var(--bd)"><b>ITEM-{100+i}</b> Pipeline milestone task #{i}</td>'
        f'<td style="padding:7px 10px;border-bottom:1px solid var(--bd)"><span style="background:{statuses[i%4][1]}22;color:{statuses[i%4][1]};padding:2px 8px;border-radius:99px;font-size:.82em">{statuses[i%4][0]}</span></td>'
        f'<td style="padding:7px 10px;border-bottom:1px solid var(--bd)">P{(i%3)+1}</td>'
        f'<td style="padding:7px 10px;border-bottom:1px solid var(--bd);color:var(--tm)">{i}h ago</td></tr>'
        for i in range(1, 22)
    )
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div class="hdr" style="background:var(--bs)"><span>Q4 Engineering Tracker</span><span style="font-size:.86em;color:var(--t2)">File · Filter · Sort · Export</span></div>
      <div style="flex:1;padding:10px 18px;overflow:hidden">
        <table style="width:100%;border-collapse:collapse">
          <thead><tr style="text-align:left;color:var(--tm);border-bottom:2px solid var(--bd)">
            <th style="padding:7px 10px">#</th><th style="padding:7px 10px">Task Name</th><th style="padding:7px 10px">Status</th><th style="padding:7px 10px">Priority</th><th style="padding:7px 10px">Updated</th>
          </tr></thead>
          <tbody>{rows}</tbody>
        </table>
      </div>
    </div>'''
    return body, t, "Spreadsheet Tracker"


def build_neg_file_explorer(rng: random.Random) -> tuple[str, Theme, str]:
    """Windows 11 Explorer / macOS Finder with Quick Access nav + file detail table (HARD NEGATIVE)."""
    t = rng.choice([THEMES[4], THEMES[5], THEMES[8], THEMES[10]])
    nav = "".join(
        f'<div class="row" style="padding:5px 10px">{ICO_FOLDER}<span>{x}</span></div>'
        for x in ["Home", "Desktop", "Downloads", "Documents", "Pictures", "Music", "Videos", "Local Disk (C:)", "Data (D:)"]
    )
    exts = [("report", "PDF Document"), ("archive", "ZIP Archive"), ("dataset", "CSV File"), ("build", "Executable")]
    files = "".join(
        f'<tr><td style="padding:6px 10px;display:flex;align-items:center;gap:7px">{ICO_FILE}<span>{exts[i%4][0]}_2026_{i:02d}.{exts[i%4][1][:3].lower()}</span></td>'
        f'<td style="padding:6px 10px;color:var(--tm)">2026/12/0{(i%8)+1} 14:2{i%9}</td>'
        f'<td style="padding:6px 10px;color:var(--tm)">{exts[i%4][1]}</td>'
        f'<td style="padding:6px 10px;color:var(--tm)">{120+i*19} KB</td></tr>'
        for i in range(1, 19)
    )
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div style="height:40px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;align-items:center;padding:0 14px;gap:12px">
        <span>← → ↑</span><div class="box" style="flex:1;padding:3px 12px">This PC &gt; Documents &gt; Releases</div>
      </div>
      <div class="win-body">
        <aside class="side" style="width:205px;min-width:205px;padding:10px 6px">{nav}</aside>
        <main class="main" style="padding:10px 14px">
          <table style="width:100%;border-collapse:collapse">
            <thead><tr style="text-align:left;color:var(--tm);border-bottom:1px solid var(--bd)">
              <th style="padding:6px 10px">Name</th><th style="padding:6px 10px">Date modified</th><th style="padding:6px 10px">Type</th><th style="padding:6px 10px">Size</th>
            </tr></thead>
            <tbody>{files}</tbody>
          </table>
        </main>
      </div>
    </div>'''
    return body, t, "File Explorer"


def build_neg_game_launcher(rng: random.Random) -> tuple[str, Theme, str]:
    """Steam / Epic / Store dark game library with left game list + right hero banner + PLAY button (HARD NEGATIVE)."""
    t = rng.choice([THEMES[7], THEMES[6], THEMES[4]])
    games = [
        "Elden Ring", "Cyberpunk 2077", "Hades II", "Factorio", "Hollow Knight",
        "Portal 2", "Stardew Valley", "Counter-Strike 2", "Dota 2", "Sekiro",
        "Satisfactory", "Helldivers 2", "Subnautica", "Terraria", "Baldur's Gate 3", "Celeste",
    ]
    act = rng.randint(0, 4)
    grows = "".join(
        f'<div class="row{" act" if i==act else ""}" style="padding:5px 10px;font-size:.9em">'
        f'<span style="width:14px;height:14px;border-radius:3px;background:{AVATAR_PALETTES[i%len(AVATAR_PALETTES)][0]};flex-shrink:0"></span>'
        f'<span class="tr">{g}</span></div>'
        for i, g in enumerate(games)
    )
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div style="height:38px;background:var(--br);border-bottom:1px solid var(--bd);display:flex;align-items:center;padding:0 18px;gap:20px;font-weight:700;font-size:.9em">
        <span>STORE</span><span style="color:var(--ac)">LIBRARY</span><span>COMMUNITY</span>
      </div>
      <div class="win-body">
        <aside class="side" style="width:235px;min-width:235px;padding:10px 4px;overflow:hidden">
          <div class="sh"><span>RECENT GAMES ({len(games)})</span></div>{grows}
        </aside>
        <main class="main" style="padding:36px;background:linear-gradient(180deg,var(--ba) 0%,var(--bm) 55%);gap:16px">
          <h1 style="font-size:2.4em;color:#fff">{games[act].upper()}</h1>
          <div style="display:flex;align-items:center;gap:18px">
            <span style="background:#5ba32b;color:#fff;padding:9px 28px;border-radius:5px;font-weight:700">▶ PLAY</span>
            <span style="color:var(--t2)">PLAY TIME: {rng.randint(12, 240)} hrs · ACHIEVEMENTS: 34/42</span>
          </div>
        </main>
      </div>
    </div>'''
    return body, t, "Game Library"


def build_neg_code_editor_tabs(rng: random.Random) -> tuple[str, Theme, str]:
    """Sidebar-free multi-tab code editor + terminal (HARD NEGATIVE: code editor tabs != browser_tabs)."""
    t = rng.choice([THEMES[5], THEMES[0], THEMES[7], THEMES[8]])
    files = ["detector.py", "watch.py", "clipboard.py", "app.js", "index.html", "pyproject.toml", "README.md"]
    picked = rng.sample(files, k=rng.randint(4, 6))
    act = rng.randint(0, len(picked) - 1)
    tabs = "".join(
        f'<div style="display:flex;align-items:center;gap:6px;padding:6px 14px;font-size:.85em;'
        f'background:{"var(--bm)" if i==act else "var(--bs)"};color:{"var(--t1)" if i==act else "var(--t2)"};'
        f'border-right:1px solid var(--bd);border-top:{"2px solid var(--ac)" if i==act else "2px solid transparent"}">'
        f'<span>{f}</span><span style="opacity:.5">×</span></div>'
        for i, f in enumerate(picked)
    )
    code = "".join(
        f'<div style="display:flex;padding:0 16px;line-height:1.65"><span style="width:36px;color:var(--tm);text-align:right;margin-right:14px">{i+1}</span>'
        f'<span class="tr">{html.escape(ln)}</span></div>'
        for i, ln in enumerate(rng.choice(CODE_SNIPPETS).strip().splitlines())
    )
    body = f'''<div style="flex:1;display:flex;flex-direction:column;overflow:hidden">
      <div style="height:34px;background:var(--bs);border-bottom:1px solid var(--bd);display:flex;overflow:hidden">{tabs}</div>
      <div style="flex:1;background:var(--bm);padding:14px 0;font-family:Consolas,monospace;overflow:hidden">{code}</div>
      <div style="height:150px;background:var(--br);border-top:1px solid var(--bd);padding:10px 16px;font-family:Consolas,monospace;font-size:.86em;color:var(--t2)">
        <div style="color:var(--tm);margin-bottom:6px">TERMINAL · powershell</div>
        <div>$ python -m unittest discover -s tests -v</div>
        <div style="color:#4ade80">Ran 14 tests in 0.026s — OK</div>
      </div>
    </div>'''
    return body, t, "Code Editor"


POSITIVE_BUILDERS = [
    (build_ai_workspace, 0.16),
    (build_ai_browser_split, 0.14),
    (build_im_desktop, 0.18),
    (build_channel_workspace, 0.12),
    (build_ide_workspace, 0.15),
    (build_browser_vertical_tabs, 0.09),
    (build_browser_horizontal_tabs, 0.10),
    (build_email_client, 0.06),
]

NEGATIVE_BUILDERS = [
    (build_neg_web_card, 0.12),
    (build_neg_icon_rail_app, 0.11),
    (build_neg_nav_app, 0.09),
    (build_neg_media_player, 0.12),
    (build_neg_design_tool, 0.10),
    (build_neg_spreadsheet_table, 0.13),
    (build_neg_file_explorer, 0.11),
    (build_neg_game_launcher, 0.09),
    (build_neg_code_editor_tabs, 0.08),
    (build_neg_github_or_terminal, 0.05),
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
    macos_chrome: bool = False,
) -> str:
    x, y, w, h = rect
    cls = "win floating" if floating else "win"
    style = f"left:{x}px;top:{y}px;width:{w}px;height:{h}px;z-index:{z_index};{_theme_vars(theme, font_size)}"
    if floating:
        if macos_chrome:
            dots = (
                '<span style="display:flex;gap:6px;align-items:center">'
                '<span style="width:11px;height:11px;border-radius:50%;background:#ff5f56"></span>'
                '<span style="width:11px;height:11px;border-radius:50%;background:#ffbd2e"></span>'
                '<span style="width:11px;height:11px;border-radius:50%;background:#27c93f"></span></span>'
            )
            titlebar = f'<div class="win-bar">{dots}<span class="tr">{html.escape(title)}</span><span style="width:45px"></span></div>'
        else:
            titlebar = (
                f'<div class="win-bar"><span class="tr">{html.escape(title)}</span>'
                f'<span class="win-btns"><span>—</span><span>□</span><span>×</span></span></div>'
            )
    else:
        titlebar = ""
    return f'<div class="{cls}" data-win-id="{win_id}" data-z="{z_index}" style="{style}">{titlebar}{inner_html}</div>'


def render_scene(rng: random.Random, vw: int, vh: int) -> tuple[str, dict]:
    mode = rng.choices(
        ["multi_window_browser_bg", "multi_window_desktop", "split_50_50", "single_pos", "single_neg"],
        weights=[0.24, 0.20, 0.14, 0.24, 0.18],
        k=1,
    )[0]

    windows_html: list[str] = []
    tags: list[str] = []
    wallpaper = rng.choice(WALLPAPERS)
    show_taskbar = mode in ("multi_window_desktop", "multi_window_browser_bg", "split_50_50") and rng.random() < 0.65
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

    elif mode == "split_50_50":
        half = vw // 2
        all_pool = POSITIVE_BUILDERS + NEGATIVE_BUILDERS
        fn_l = _pick_weighted(rng, all_pool)
        fn_r = _pick_weighted(rng, all_pool)
        il, thl, tl = fn_l(rng)
        ir, thr, tr = fn_r(rng)
        windows_html.append(_wrap_window("w0", 0, (0, 0, half, usable_h), thl, 12, tl, il, False))
        windows_html.append(_wrap_window("w1", 5, (half, 0, vw - half, usable_h), thr, 12, tr, ir, False))
        tags.extend([f"L:{fn_l.__name__}", f"R:{fn_r.__name__}"])

    elif mode == "multi_window_browser_bg":
        bg_fn = rng.choices(
            [build_browser_vertical_tabs, build_browser_horizontal_tabs, build_neg_web_card, build_neg_icon_rail_app, build_neg_media_player],
            weights=[0.30, 0.25, 0.18, 0.15, 0.12],
            k=1,
        )[0]
        inner0, th0, title0 = bg_fn(rng)
        windows_html.append(_wrap_window("w0", 0, (0, 0, vw, usable_h), th0, rng.choice([12, 13]), title0, inner0, False))
        tags.append(f"bg:{bg_fn.__name__}")

        fg_fn = _pick_weighted(rng, POSITIVE_BUILDERS[:4] + NEGATIVE_BUILDERS)
        inner1, th1, title1 = fg_fn(rng)
        fw = rng.randint(int(vw * 0.44), int(vw * 0.68))
        fh = rng.randint(int(usable_h * 0.56), int(usable_h * 0.84))
        fx = rng.randint(int(vw * 0.06), max(int(vw * 0.08), vw - fw - 16))
        fy = rng.randint(int(usable_h * 0.08), max(int(usable_h * 0.10), usable_h - fh - 12))
        windows_html.append(
            _wrap_window("w1", 10, (fx, fy, fw, fh), th1, rng.choice([12, 13]), title1, inner1, True, rng.random() < 0.35)
        )
        tags.append(f"fg:{fg_fn.__name__}")

    else:
        n_wins = rng.choices([2, 3], weights=[0.75, 0.25], k=1)[0]
        all_pool = POSITIVE_BUILDERS + [(fn, w * 0.8) for fn, w in NEGATIVE_BUILDERS]
        use_mac = rng.random() < 0.35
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
                _wrap_window(f"w{idx}", (idx + 1) * 10, (fx, fy, fw, fh), th, rng.choice([12, 13]), title, inner, True, use_mac)
            )
            tags.append(f"w{idx}:{fn.__name__}")

    taskbar = '<div class="taskbar"><span>⊞</span><span>🔍</span><span>💬</span><span>📁</span><span>🌐</span></div>' if show_taskbar else ""
    doc = f'''<!doctype html><html><head><meta charset="utf-8"><style>{SHARED_CSS}</style></head>
    <body><div class="desktop" style="background:{wallpaper}">{"".join(windows_html)}{taskbar}</div></body></html>'''
    return doc, {"mode": mode, "windows": tags}
