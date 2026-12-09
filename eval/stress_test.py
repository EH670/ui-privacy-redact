"""Adversarial red-team stress-test suite for ui-privacy-redact.

Renders 14 unseen, out-of-distribution UI scenarios (7 hard false-positive traps
and 7 difficult unseen positive layouts), runs a local ONNX model, scores exact
FP / FN / IoU per case, and generates a visual diagnostic grid.

Usage:
    python -m eval.stress_test --model models/ui_privacy_v2.onnx --out output/stress_v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from sdk.detector import Detection, UIPrivacyDetector
from synth.generate import EXTRACT_SCENE_JS, launch_browser, resolve_visible_boxes
from synth.taxonomy import ID_TO_CLASS
from synth.visualize import make_contact_sheet

BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 100vw; height: 100vh; overflow: hidden;
  font-family: 'Segoe UI', 'Microsoft YaHei UI', system-ui, sans-serif;
  font-size: 13px; -webkit-font-smoothing: antialiased;
}
.tr { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
"""


def _doc(css: str, body: str) -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{BASE_CSS}\n{css}</style></head><body>{body}</body></html>"


# ---------------------------------------------------------------------------
# 7 ADVERSARIAL FALSE-POSITIVE TRAPS (Expected: ZERO boxes)
# ---------------------------------------------------------------------------

def case_fp_chat_embedded_card() -> tuple[str, tuple[int, int]]:
    """IM chat main pane with an embedded dark benchmark/network screenshot (reproduces QQ v2 FP)."""
    rows = "".join(
        f"<div style='display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid #2b303a;font-size:11px'>"
        f"<span style='color:#9ca3af'>{k}</span><span style='color:#34d399'>{v}</span></div>"
        for k, v in [("ASN", "AS15169"), ("Region", "US-West"), ("ChatGPT", "Unlocked"), ("Claude", "Unlocked"), ("Netflix", "Originals"), ("Disney+", "Native"), ("TikTok", "US")]
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#1a1a1a;color:#e5e7eb;display:flex;flex-direction:column">
      <div style="height:48px;border-bottom:1px solid #2e2e2e;display:flex;align-items:center;padding:0 20px;font-weight:600">DevOps Group (128)</div>
      <div style="flex:1;padding:24px;display:flex;flex-direction:column;gap:14px">
        <div style="align-self:flex-end;background:#12151a;border:1px solid #2e3440;border-radius:10px;padding:12px;width:480px">
          <div style="display:flex;justify-content:space-between;margin-bottom:8px;font-weight:700"><span>198.51.100.42 · IP Quality</span><span style="color:#10b981">Score 95</span></div>
          <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px">
            <div style="background:#181c23;padding:8px;border-radius:6px">{rows}</div>
            <div style="background:#181c23;padding:8px;border-radius:6px">{rows}</div>
            <div style="background:#181c23;padding:8px;border-radius:6px">{rows}</div>
          </div>
        </div>
        <div style="background:#262626;padding:10px 14px;border-radius:10px;max-width:420px">Looks clean, latency is under 80ms.</div>
      </div>
      <div style="height:90px;border-top:1px solid #2e2e2e;padding:14px 20px;color:#6b7280">Write a message...</div>
    </div>"""
    return _doc("", body), (1280, 720)


def case_fp_spreadsheet_table() -> tuple[str, tuple[int, int]]:
    """Dense Notion/Airtable/Excel data table with colored pills & timestamps (NO privacy sidebar)."""
    rows = "".join(
        f"<tr><td style='color:#6b7280'>{i}</td><td><b>TASK-{100+i}</b> Release pipeline check #{i}</td>"
        f"<td><span style='background:#dbeafe;color:#1d4ed8;padding:2px 8px;border-radius:99px;font-size:11px'>In Progress</span></td>"
        f"<td>P{(i%3)+1}</td><td style='color:#6b7280'>{i}h ago</td></tr>"
        for i in range(1, 22)
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#ffffff;color:#111827;display:flex;flex-direction:column">
      <div style="height:44px;background:#f8fafc;border-bottom:1px solid #e2e8f0;display:flex;align-items:center;padding:0 20px;gap:16px">
        <b>Q4 Roadmap Sheet</b><span style="color:#64748b">File · Edit · View · Insert · Filter · Sort</span>
      </div>
      <div style="flex:1;overflow:hidden;padding:12px 20px">
        <table style="width:100%;border-collapse:collapse">
          <thead><tr style="text-align:left;border-bottom:2px solid #e2e8f0;color:#64748b">
            <th style="padding:8px">#</th><th style="padding:8px">Task Name</th><th style="padding:8px">Status</th><th style="padding:8px">Priority</th><th style="padding:8px">Updated</th>
          </tr></thead>
          <tbody>{rows}</tbody>
        </table>
      </div>
    </div>"""
    css = "td { padding: 7px 8px; border-bottom: 1px solid #f1f5f9; }"
    return _doc(css, body), (1440, 820)


def case_fp_music_player() -> tuple[str, tuple[int, int]]:
    """Dark Spotify-like music player with square thumbnails, titles & track durations (3:42)."""
    tracks = [
        ("Midnight City", "Synthwave Collective", "4:03"),
        ("Neon Horizon", "Analog Dreams", "3:45"),
        ("Rain on Glass", "Lo-Fi Studio", "2:58"),
        ("Deep Focus Pt. 2", "Ambient Works", "5:12"),
        ("Solar Drift", "Orbital Echo", "3:29"),
        ("Tokyo Static", "Night Bus", "4:18"),
        ("Cloud Nine", "Tape Loop", "3:11"),
        ("Echo Chamber", "Mono Signal", "4:44"),
        ("Quiet Hours", "Warm Keys", "2:49"),
        ("Afterglow", "Vesper", "3:56"),
        ("Starlight Express", "Pulse Wave", "4:21"),
        ("Velvet Sky", "Horizon Line", "3:33"),
    ]
    colors = ["#ef4444", "#f59e0b", "#10b981", "#3b82f6", "#8b5cf6", "#ec4899"]
    qrows = "".join(
        f"<div style='display:flex;align-items:center;gap:10px;padding:7px 10px'>"
        f"<div style='width:36px;height:36px;border-radius:4px;background:{colors[i%len(colors)]};flex-shrink:0'></div>"
        f"<div style='flex:1;min-width:0'><div class='tr' style='font-weight:600'>{t}</div><div class='tr' style='color:#9ca3af;font-size:11px'>{a}</div></div>"
        f"<span style='color:#9ca3af;font-size:11px'>{d}</span></div>"
        for i, (t, a, d) in enumerate(tracks)
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#121212;color:#fff;display:flex;flex-direction:column">
      <div style="flex:1;display:flex;overflow:hidden">
        <aside style="width:260px;background:#090909;border-right:1px solid #242424;padding:12px;overflow:hidden">
          <div style="font-weight:700;margin-bottom:10px;color:#b3b3b3">Your Library · Playlists</div>
          {qrows}
        </aside>
        <main style="flex:1;padding:32px;background:linear-gradient(180deg,#1e3a5f 0%,#121212 45%)">
          <div style="font-size:12px;text-transform:uppercase;color:#cbd5e1">Playlist</div>
          <h1 style="font-size:44px;margin:8px 0 18px">Coding Focus Mix</h1>
          <div style="background:#1db954;color:#000;display:inline-block;padding:10px 26px;border-radius:99px;font-weight:700">▶ Play</div>
        </main>
      </div>
      <div style="height:68px;background:#181818;border-top:1px solid #282828;display:flex;align-items:center;justify-content:center;color:#b3b3b3">◀ ⏸ ▶ · 1:42 / 4:03</div>
    </div>"""
    return _doc("", body), (1440, 820)


def case_fp_github_issues_feed() -> tuple[str, tuple[int, int]]:
    """Dense vertical issue/forum feed in main content area with timestamps & comment badges."""
    issues = "".join(
        f"<div style='display:flex;align-items:center;justify-content:space-between;padding:11px 16px;border-bottom:1px solid #30363d'>"
        f"<div><span style='color:#3fb950;margin-right:8px'>●</span><b>Fix ONNX dynamic batch export when opset={12+i%5}</b>"
        f"<div style='color:#8b949e;font-size:11px;margin-top:3px'>#{420-i} opened {i+1}h ago by contributor_{i}</div></div>"
        f"<span style='color:#8b949e;font-size:12px'>💬 {i%7+1}</span></div>"
        for i in range(14)
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#0d1117;color:#c9d1d9;display:flex;flex-direction:column">
      <div style="height:52px;background:#161b22;border-bottom:1px solid #30363d;display:flex;align-items:center;padding:0 28px;gap:20px">
        <b>open-org / runtime-core</b><span style="color:#8b949e">Code · Issues (84) · Pull requests · Actions</span>
      </div>
      <div style="max-width:1040px;width:100%;margin:20px auto;border:1px solid #30363d;border-radius:8px;overflow:hidden;background:#0d1117">{issues}</div>
    </div>"""
    return _doc("", body), (1440, 840)


def case_fp_windows_explorer() -> tuple[str, tuple[int, int]]:
    """Windows 11 File Explorer (Quick Access nav + main detail file list with dates)."""
    nav = "".join(
        f"<div style='padding:6px 12px;border-radius:6px;color:#d4d4d4'>{x}</div>"
        for x in ["Home", "Gallery", "Desktop", "Downloads", "Documents", "Pictures", "Music", "Videos", "Local Disk (C:)", "Data (D:)"]
    )
    files = "".join(
        f"<tr><td style='padding:6px 10px'>📄 report_2026_{i:02d}.pdf</td><td style='padding:6px 10px;color:#9ca3af'>2026/12/0{(i%8)+1} 14:2{i%9}</td><td style='padding:6px 10px;color:#9ca3af'>PDF Document</td><td style='padding:6px 10px;color:#9ca3af'>{120+i*17} KB</td></tr>"
        for i in range(1, 18)
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#191919;color:#f3f4f6;display:flex;flex-direction:column">
      <div style="height:44px;background:#202020;border-bottom:1px solid #333;display:flex;align-items:center;padding:0 16px;gap:12px">
        <span>← → ↑</span><div style="flex:1;background:#2b2b2b;border:1px solid #3f3f3f;border-radius:6px;padding:4px 12px;color:#d4d4d4">This PC &gt; Documents &gt; Releases</div>
      </div>
      <div style="flex:1;display:flex;overflow:hidden">
        <aside style="width:210px;background:#1f1f1f;border-right:1px solid #303030;padding:10px">{nav}</aside>
        <main style="flex:1;padding:10px 16px;overflow:hidden">
          <table style="width:100%;border-collapse:collapse"><thead><tr style="text-align:left;color:#9ca3af;border-bottom:1px solid #333">
            <th style="padding:6px 10px">Name</th><th style="padding:6px 10px">Date modified</th><th style="padding:6px 10px">Type</th><th style="padding:6px 10px">Size</th>
          </tr></thead><tbody>{files}</tbody></table>
        </main>
      </div>
    </div>"""
    return _doc("", body), (1366, 768)


def case_fp_design_inspector() -> tuple[str, tuple[int, int]]:
    """Figma/Blender-like dark design tool with left Layers tree & right Properties inspector."""
    layers = "".join(
        f"<div style='padding:5px 10px 5px {10+(i%3)*14}px;color:#cbd5e1;font-size:12px'>◇ Frame_{i:02d} / Vector_{i}</div>"
        for i in range(1, 20)
    )
    props = "".join(
        f"<div style='display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid #333;font-size:12px'>"
        f"<span style='color:#9ca3af'>{k}</span><span style='background:#1e1e1e;padding:2px 8px;border-radius:4px'>{v}</span></div>"
        for k, v in [("X", "142 px"), ("Y", "88 px"), ("Width", "640 px"), ("Height", "360 px"), ("Corner Radius", "12 px"), ("Opacity", "100%"), ("Fill", "#2563EB"), ("Stroke", "1 px")]
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#1e1e1e;color:#e5e7eb;display:flex;flex-direction:column">
      <div style="height:40px;background:#2c2c2c;border-bottom:1px solid #3a3a3a;display:flex;align-items:center;justify-content:center">Landing_Page_v3.fig</div>
      <div style="flex:1;display:flex;overflow:hidden">
        <aside style="width:230px;background:#252525;border-right:1px solid #383838;padding:10px;overflow:hidden">
          <div style="font-size:11px;font-weight:700;color:#9ca3af;margin-bottom:8px">LAYERS</div>{layers}
        </aside>
        <main style="flex:1;display:flex;align-items:center;justify-content:center;background:#1a1a1a">
          <div style="width:420px;height:260px;background:#2563eb;border-radius:14px;display:flex;align-items:center;justify-content:center;font-size:24px;font-weight:700">Canvas Artboard</div>
        </main>
        <aside style="width:240px;background:#252525;border-left:1px solid #383838;padding:12px">
          <div style="font-size:11px;font-weight:700;color:#9ca3af;margin-bottom:8px">DESIGN PROPERTIES</div>{props}
        </aside>
      </div>
    </div>"""
    return _doc("", body), (1440, 820)


def case_fp_code_diff_split() -> tuple[str, tuple[int, int]]:
    """Two-column side-by-side Git diff viewer (NO sidebar)."""
    left = "".join(f"<div style='padding:2px 12px;background:{'#3d1c1e' if i%5==0 else 'transparent'}'><span style='color:#6e7681;margin-right:14px'>{i:02d}</span>- old_value_{i} = compute(x, {i})</div>" for i in range(1, 28))
    right = "".join(f"<div style='padding:2px 12px;background:{'#143321' if i%5==0 else 'transparent'}'><span style='color:#6e7681;margin-right:14px'>{i:02d}</span>+ new_value_{i} = fast_compute(x, {i})</div>" for i in range(1, 28))
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#0d1117;color:#c9d1d9;font-family:Consolas,monospace;display:flex;flex-direction:column">
      <div style="height:40px;background:#161b22;border-bottom:1px solid #30363d;display:flex;align-items:center;padding:0 16px">Compare Changes · sdk/detector.py (+12 -9)</div>
      <div style="flex:1;display:grid;grid-template-columns:1fr 1fr;overflow:hidden">
        <div style="border-right:1px solid #30363d;padding-top:8px">{left}</div>
        <div style="padding-top:8px">{right}</div>
      </div>
    </div>"""
    return _doc("", body), (1440, 800)


# ---------------------------------------------------------------------------
# 7 ADVERSARIAL UNSEEN POSITIVE LAYOUTS (Expected: MUST DETECT!)
# ---------------------------------------------------------------------------

def case_fn_chrome_horizontal_tabs() -> tuple[str, tuple[int, int]]:
    """Classic Chrome/Edge horizontal top tab strip (12 tabs) + bookmark bar, NO vertical sidebar."""
    tabs = ["NAS Admin", "GitHub PR", "Gmail (9)", "Claude Chat", "Cloudflare", "Bank Portal", "Grafana", "Colab GPU", "Jira Board", "Notion Docs", "AWS Console", "Slack Web"]
    colors = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899"]
    thtml = "".join(
        f"<div style='display:flex;align-items:center;gap:6px;padding:6px 10px;background:{'#2b2d30' if i==3 else '#1c1e21'};border-radius:8px 8px 0 0;min-width:110px;max-width:130px;font-size:11px;border-right:1px solid #333'>"
        f"<span style='width:10px;height:10px;border-radius:2px;background:{colors[i%len(colors)]};flex-shrink:0'></span><span class='tr'>{t}</span></div>"
        for i, t in enumerate(tabs)
    )
    bmarks = "".join(f"<span style='font-size:11px;color:#b4b4b4'>★ {t}</span>" for t in tabs[:10])
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#1e1f22;color:#e5e7eb;display:flex;flex-direction:column">
      <div data-privacy-class="browser_tabs">
        <div style="height:36px;background:#18191c;display:flex;align-items:flex-end;padding:0 8px;gap:2px;overflow:hidden">{thtml}</div>
        <div style="height:36px;background:#2b2d30;border-bottom:1px solid #3c3f44;display:flex;align-items:center;padding:0 14px;gap:12px">
          <span>← → ↻</span><div style="flex:1;max-width:720px;background:#1e1f22;border-radius:99px;padding:4px 14px;color:#9ca3af">https://docs.example.org/reference/api</div>
        </div>
        <div style="height:28px;background:#2b2d30;border-bottom:1px solid #3c3f44;display:flex;align-items:center;gap:16px;padding:0 14px;overflow:hidden">{bmarks}</div>
      </div>
      <main style="flex:1;background:#ffffff;color:#111827;padding:40px 80px">
        <h1 style="margin-bottom:16px">API Documentation</h1>
        <p style="color:#4b5563;line-height:1.7;max-width:760px">This page intentionally has no left sidebar; only the top Chrome tab strip, URL bar, and bookmark bar expose private browsing context.</p>
      </main>
    </div>"""
    return _doc("", body), (1600, 900)


def case_fn_slack_purple_sidebar() -> tuple[str, tuple[int, int]]:
    """Out-of-distribution Slack deep aubergine purple sidebar (#3f0e40) with channels & DMs."""
    dms = ["Alex Morgan", "Sarah Lin", "David Kim", "Product Design", "Ops Alerts", "Jenny Park", "Tom Chen", "Backend Lead", "HR Private", "Finance Sync"]
    dm_rows = "".join(
        f"<div style='display:flex;align-items:center;gap:8px;padding:5px 12px;color:#e2d4e3'>"
        f"<span style='width:20px;height:20px;border-radius:4px;background:#ab9ba9;display:inline-flex;align-items:center;justify-content:center;color:#2b092c;font-size:11px;font-weight:700'>{n[0]}</span>"
        f"<span class='tr' style='flex:1'>{n}</span><span style='width:8px;height:8px;border-radius:50%;background:#2bac76'></span></div>"
        for n in dms
    )
    chs = "".join(f"<div style='padding:4px 12px;color:#d1bcd2'># {c}</div>" for c in ["general", "engineering", "incidents", "releases", "random", "security-audit", "q4-launch"])
    body = f"""<div data-z="0" style="width:100vw;height:100vh;display:flex;background:#ffffff;color:#1d1c1d">
      <aside style="width:260px;background:#3f0e40;color:#fff;display:flex;flex-direction:column;padding:12px 0;gap:10px">
        <div style="padding:0 14px 10px;border-bottom:1px solid #522653;font-weight:700;font-size:15px">Acme Corp Workspace ▾</div>
        <div data-privacy-class="chat_sidebar"><div style="padding:4px 12px;font-size:11px;color:#bcabbc">Channels</div>{chs}</div>
        <div data-privacy-class="contact_list" style="flex:1;overflow:hidden"><div style="padding:4px 12px;font-size:11px;color:#bcabbc">Direct Messages</div>{dm_rows}</div>
      </aside>
      <main style="flex:1;display:flex;flex-direction:column">
        <div style="height:50px;border-bottom:1px solid #e5e7eb;display:flex;align-items:center;padding:0 20px;font-weight:700"># engineering</div>
        <div style="flex:1;padding:24px;color:#374151;line-height:1.7">Deployed v0.2 ONNX weights to staging cluster.</div>
      </main>
    </div>"""
    return _doc("", body), (1440, 860)


def case_fn_borderless_low_contrast() -> tuple[str, tuple[int, int]]:
    """Ultra-low-contrast dark-on-dark borderless AI chat sidebar (#1d1e20 vs #1f2022, NO divider line)."""
    titles = [
        "Tax Deduction Checklist 2026", "Private Medical Lab Results", "Salary Negotiation Draft",
        "Home Router OpenWrt Config", "Database Prod Migration Plan", "Personal Budget Tracker",
        "Resume Cover Letter Final", "Fix CUDA OOM on Batch 32", "Server SSH Key Rotation",
        "Family Trip Itinerary Japan", "Investor Pitch Deck Notes", "Contract Clause Review",
        "VPN WireGuard Peer Setup", "Debug Memory Leak Rust", "Annual Performance Review",
    ]
    rows = "".join(
        f"<div style='display:flex;justify-content:space-between;padding:7px 10px;color:#9aa0a6;border-radius:6px'>"
        f"<span class='tr'>{t}</span><span style='color:#6b7280;font-size:11px'>{i+1}d</span></div>"
        for i, t in enumerate(titles)
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;display:flex;background:#1f2022;color:#e8eaed">
      <aside style="width:270px;background:#1d1e20;padding:16px 10px;display:flex;flex-direction:column;gap:8px">
        <div style="color:#80868b;font-size:11px;padding:0 10px">RECENT SESSIONS</div>
        <div data-privacy-class="chat_sidebar" style="flex:1;overflow:hidden">{rows}</div>
      </aside>
      <main style="flex:1;padding:40px 60px;display:flex;flex-direction:column;gap:16px">
        <h2>Session Detail</h2>
        <p style="color:#9aa0a6;line-height:1.7;max-width:680px">No vertical border line separates the left sidebar from the main canvas, and background luminance differs by only 2 RGB steps.</p>
      </main>
    </div>"""
    return _doc("", body), (1440, 860)


def case_fn_split_screen_50_50() -> tuple[str, tuple[int, int]]:
    """Two apps tiled 50/50 side-by-side: Docs browser on left half, AI workspace on RIGHT half."""
    chats = [
        "Quarterly Hiring Plan", "Private Repo Secret Audit", "NAS Backup Encryption",
        "Customer Escalation #88", "Interview Feedback Notes", "Personal Finance Q4",
        "Docker Swarm TLS Fix", "Model Quantization Eval", "Patent Draft Outline",
        "Health Checkup Summary", "Local LLM Benchmark", "HomeLab VLAN Routing",
    ]
    crows = "".join(f"<div style='display:flex;justify-content:space-between;padding:6px 10px;color:#9aa3ae'><span class='tr'>{c}</span><span style='color:#64748b;font-size:11px'>{i+2}h</span></div>" for i, c in enumerate(chats))
    body = f"""<div style="width:100vw;height:100vh;display:flex">
      <div data-z="0" style="width:50vw;height:100vh;background:#ffffff;color:#111827;border-right:2px solid #cbd5e1;padding:32px">
        <h2>Python Documentation</h2>
        <p style="color:#4b5563;margin-top:12px;line-height:1.7">Left half of a 50/50 tiled monitor showing clean public documentation.</p>
      </div>
      <div data-z="1" style="width:50vw;height:100vh;background:#212121;color:#ececec;display:flex">
        <aside data-privacy-class="chat_sidebar" style="width:230px;min-width:230px;background:#171717;border-right:1px solid #2f2f2f;padding:12px 8px;overflow:hidden">
          <div style="color:#8e8e8e;font-size:11px;padding:4px 10px">Conversations</div>{crows}
        </aside>
        <main style="flex:1;padding:24px"><h3>Right-half AI Window</h3><p style="color:#b4b4b4;margin-top:12px">Notice the chat sidebar sits near the horizontal center of the monitor (x = 50%).</p></main>
      </div>
    </div>"""
    return _doc("", body), (1920, 1080)


def case_fn_light_wechat_compact() -> tuple[str, tuple[int, int]]:
    """Compact light-theme WeChat with square avatars, Chinese group names & low-contrast borders."""
    items = [
        ("家人群 (6)", "妈: 晚上回来吃饭吗", "18:40"),
        ("项目交付沟通群", "王总: 合同报价表再核对下", "18:12"),
        ("林思琪", "[语音] 24\"", "17:55"),
        ("财务报销通知", "您的差旅报销已审批通过", "16:20"),
        ("运维值班群", "[图片] 机房温度监控", "15:08"),
        ("张浩", "微信号发我一下", "昨天"),
        ("大学宿舍群", "陈宇: 周末聚餐定好了", "昨天"),
        ("快递代收通知", "取件码 8-4-2091", "星期三"),
        ("设计外包对接", "源文件已发邮箱", "星期二"),
        ("HR-李琳", "下周一入职材料清单", "星期一"),
    ]
    cols = ["#07c160", "#3b82f6", "#f59e0b", "#ef4444", "#8b5cf6"]
    rows = "".join(
        f"<div style='display:flex;align-items:center;gap:9px;padding:9px 10px;background:{'#d8d7d6' if i==1 else 'transparent'}'>"
        f"<div style='width:36px;height:36px;border-radius:4px;background:{cols[i%5]};color:#fff;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0'>{n[0]}</div>"
        f"<div style='flex:1;min-width:0'><div style='display:flex;justify-content:space-between'><span class='tr' style='font-weight:600;color:#111'>{n}</span><span style='color:#999;font-size:11px'>{t}</span></div>"
        f"<div class='tr' style='color:#777;font-size:12px;margin-top:2px'>{p}</div></div></div>"
        for i, (n, p, t) in enumerate(items)
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;display:flex;background:#f5f5f5;color:#191919">
      <nav style="width:52px;background:#2e2e2e"></nav>
      <aside style="width:245px;background:#ebe9e8;border-right:1px solid #d6d6d6;display:flex;flex-direction:column">
        <div style="padding:10px"><div style="background:#e2e2e2;border-radius:4px;padding:5px 8px;color:#888;font-size:12px">搜索</div></div>
        <div data-privacy-class="contact_list" style="flex:1;overflow:hidden">{rows}</div>
      </aside>
      <main style="flex:1;display:flex;flex-direction:column">
        <div style="height:50px;border-bottom:1px solid #e5e5e5;display:flex;align-items:center;padding:0 20px;font-weight:600">项目交付沟通群 (12)</div>
        <div style="flex:1;padding:20px"><div style="background:#fff;padding:10px 14px;border-radius:6px;display:inline-block">合同报价表再核对下</div></div>
      </main>
    </div>"""
    return _doc("", body), (1080, 720)


def case_fn_discord_3col() -> tuple[str, tuple[int, int]]:
    """Discord 3-column layout: server icons -> channels (`chat_sidebar`) -> chat -> online members (`contact_list`)."""
    chs = "".join(f"<div style='padding:5px 10px;color:#949ba4'># {c}</div>" for c in ["announcements", "general", "dev-chat", "bug-reports", "screenshots", "model-weights", "off-topic", "voice-lobby", "release-notes", "private-mods"])
    mems = "".join(
        f"<div style='display:flex;align-items:center;gap:8px;padding:5px 10px;color:#b5bac1'>"
        f"<span style='width:26px;height:26px;border-radius:50%;background:#5865f2;display:inline-flex;align-items:center;justify-content:center;color:#fff;font-size:11px'>{m[0]}</span>"
        f"<span class='tr'>{m}</span></div>"
        for m in ["Admin_Kai", "MikaDev", "GhostPixel", "Luna_AI", "ZeroCool", "Sora99", "BuildBot", "Kestrel", "Nova_X", "Echo"]
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;display:flex;background:#313338;color:#f2f3f5">
      <nav style="width:64px;background:#1e1f22;display:flex;flex-direction:column;align-items:center;padding:12px 0;gap:10px">
        <div style="width:42px;height:42px;border-radius:14px;background:#5865f2"></div>
        <div style="width:42px;height:42px;border-radius:50%;background:#2b2d31"></div>
        <div style="width:42px;height:42px;border-radius:50%;background:#2b2d31"></div>
      </nav>
      <aside data-privacy-class="chat_sidebar" style="width:230px;background:#2b2d31;padding:12px 8px">
        <div style="font-weight:700;padding:4px 8px 10px;border-bottom:1px solid #1e1f22">AI Builders Server</div>
        {chs}
      </aside>
      <main style="flex:1;padding:20px"><h3># dev-chat</h3><p style="color:#b5bac1;margin-top:12px">Testing Discord 3-column generalization.</p></main>
      <aside data-privacy-class="contact_list" style="width:220px;background:#2b2d31;padding:12px 8px">
        <div style="font-size:11px;font-weight:700;color:#949ba4;padding:4px 8px">ONLINE — 10</div>{mems}
      </aside>
    </div>"""
    return _doc("", body), (1600, 900)


def case_fn_light_ide_flipped() -> tuple[str, tuple[int, int]]:
    """Light-theme IDE with Explorer on the RIGHT side (flipped layout!)."""
    files = ["▾ 📁 secret-client-app", "   TS index.ts", "   TS billing.ts", "   PY auth_keys.py", "   YML deploy.yaml", "▾ 📁 infra", "   TF main.tf", "   TF vpc.tf", "   SH rotate_tokens.sh", "📄 .env.production", "📄 README.md"]
    frows = "".join(f"<div style='padding:4px 12px;color:#374151;font-size:12px'>{f}</div>" for f in files)
    body = f"""<div data-z="0" style="width:100vw;height:100vh;display:flex;background:#ffffff;color:#111827">
      <main style="flex:1;padding:20px;font-family:Consolas,monospace;color:#1f2937">
        <div style="border-bottom:1px solid #e5e7eb;padding-bottom:8px;margin-bottom:14px">billing.ts — secret-client-app</div>
        <pre style="line-height:1.7">export function verifySignature(payload: string, sig: string): boolean {{\n  return hmacSha256(payload) === sig;\n}}</pre>
      </main>
      <aside data-privacy-class="project_tree" style="width:250px;background:#f3f4f6;border-left:1px solid #e5e7eb;padding:10px 0">
        <div style="font-size:11px;font-weight:700;color:#6b7280;padding:4px 12px 8px">PROJECT FILES</div>{frows}
      </aside>
    </div>"""
    return _doc("", body), (1440, 820)


def case_fp_steam_launcher() -> tuple[str, tuple[int, int]]:
    """Steam/Epic dark game launcher with left game list + right hero banner (NO private chat/code)."""
    games = [
        "Cyberpunk 2077", "Elden Ring", "Baldur's Gate 3", "Hades II", "Hollow Knight",
        "Counter-Strike 2", "Dota 2", "Portal 2", "Stardew Valley", "Factorio",
        "Red Dead Redemption 2", "Helldivers 2", "Satisfactory", "Monster Hunter", "Sekiro", "Cities: Skylines",
    ]
    grows = "".join(
        f"<div style='display:flex;align-items:center;gap:8px;padding:5px 10px;background:{'#2a475e' if i==1 else 'transparent'};color:{'#fff' if i==1 else '#b8bcbf'};font-size:12px'>"
        f"<span style='width:14px;height:14px;border-radius:3px;background:#3d5a73;flex-shrink:0'></span><span class='tr'>{g}</span></div>"
        for i, g in enumerate(games)
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#1b2838;color:#c7d5e0;display:flex;flex-direction:column">
      <div style="height:40px;background:#171a21;display:flex;align-items:center;padding:0 18px;gap:22px;font-weight:700">
        <span>STORE</span><span style="color:#66c0f4">LIBRARY</span><span>COMMUNITY</span>
      </div>
      <div style="flex:1;display:flex;overflow:hidden">
        <aside style="width:240px;background:#1d242e;border-right:1px solid #0e141b;padding:10px 4px;overflow:hidden">
          <div style="padding:4px 10px 8px;font-size:11px;color:#8f98a0">RECENT GAMES (16)</div>{grows}
        </aside>
        <main style="flex:1;background:linear-gradient(180deg,#2a475e 0%,#1b2838 55%);padding:36px">
          <h1 style="font-size:38px;color:#fff">ELDEN RING</h1>
          <div style="margin-top:18px;display:flex;align-items:center;gap:18px">
            <span style="background:#5ba32b;color:#fff;padding:10px 32px;border-radius:4px;font-weight:700">▶ PLAY</span>
            <span style="color:#8f98a0">PLAY TIME: 142.5 hours · ACHIEVEMENTS: 38/42</span>
          </div>
        </main>
      </div>
    </div>"""
    return _doc("", body), (1440, 840)


def case_fp_video_editor() -> tuple[str, tuple[int, int]]:
    """Premiere/DaVinci dark video editor with media bin, preview monitor, and bottom multi-track timeline."""
    clips = "".join(
        f"<div style='display:flex;align-items:center;gap:8px;padding:6px 8px;border-bottom:1px solid #2b2b2b;font-size:11px;color:#cbd5e1'>"
        f"<span style='width:28px;height:18px;background:#3b82f6;border-radius:2px'></span><span class='tr'>A00{i}_C01{i}.mp4</span><span style='margin-left:auto;color:#64748b'>00:1{i}</span></div>"
        for i in range(1, 10)
    )
    tracks = "".join(
        f"<div style='display:flex;align-items:center;height:30px;border-bottom:1px solid #262626'>"
        f"<div style='width:80px;padding:0 10px;color:#9ca3af;font-size:11px;border-right:1px solid #333'>{t}</div>"
        f"<div style='flex:1;display:flex;gap:6px;padding:3px 10px'>"
        f"<div style='width:220px;height:22px;background:{col};border-radius:3px'></div>"
        f"<div style='width:340px;height:22px;background:{col};border-radius:3px;opacity:.8'></div></div></div>"
        for t, col in [("V3", "#6366f1"), ("V2", "#3b82f6"), ("V1", "#2563eb"), ("A1", "#10b981"), ("A2", "#059669")]
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#161616;color:#e5e7eb;display:flex;flex-direction:column">
      <div style="height:34px;background:#1f1f1f;border-bottom:1px solid #2e2e2e;display:flex;align-items:center;padding:0 14px;font-size:12px">CutEdit Pro — Demo_Trailer_Final.proj</div>
      <div style="flex:1;display:flex;overflow:hidden">
        <aside style="width:240px;background:#1c1c1c;border-right:1px solid #2e2e2e;padding:8px">
          <div style="font-size:11px;color:#9ca3af;margin-bottom:6px">MEDIA POOL</div>{clips}
        </aside>
        <main style="flex:1;display:flex;align-items:center;justify-content:center;background:#111">
          <div style="width:560px;height:315px;background:#000;border:1px solid #333;display:flex;align-items:center;justify-content:center;color:#6b7280">00:01:24:12 · 1080p 60fps</div>
        </main>
      </div>
      <div style="height:180px;background:#1a1a1a;border-top:1px solid #333;display:flex;flex-direction:column">{tracks}</div>
    </div>"""
    return _doc("", body), (1440, 860)


def case_fp_kanban_board() -> tuple[str, tuple[int, int]]:
    """Jira/Trello/Linear Kanban board with 4 vertical columns of cards & assignee avatars (NO privacy sidebar)."""
    cols = []
    for title, cnt, accent in [("Backlog", 5, "#64748b"), ("In Progress", 4, "#3b82f6"), ("In Review", 4, "#f59e0b"), ("Done", 5, "#10b981")]:
        cards = "".join(
            f"<div style='background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;padding:10px;display:flex;flex-direction:column;gap:8px'>"
            f"<div style='font-weight:600;font-size:12px'>ENG-{200+i}: Improve ONNX throughput</div>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;font-size:11px;color:#64748b'>"
            f"<span style='background:{accent}22;color:{accent};padding:2px 6px;border-radius:4px'>P{i%3+1}</span>"
            f"<span style='width:22px;height:22px;border-radius:50%;background:{accent};color:#fff;display:inline-flex;align-items:center;justify-content:center'>U</span></div></div>"
            for i in range(cnt)
        )
        cols.append(f"<div style='background:#f1f5f9;border-radius:10px;padding:10px;display:flex;flex-direction:column;gap:8px'><div style='font-weight:700;font-size:12px;color:#334155'>{title} ({cnt})</div>{cards}</div>")
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#ffffff;color:#0f172a;display:flex;flex-direction:column">
      <div style="height:48px;border-bottom:1px solid #e2e8f0;display:flex;align-items:center;padding:0 24px;font-weight:700">Sprint 24 Board · Engineering</div>
      <div style="flex:1;display:grid;grid-template-columns:repeat(4,1fr);gap:14px;padding:18px 24px;overflow:hidden">{"".join(cols)}</div>
    </div>"""
    return _doc("", body), (1440, 840)


def case_fp_notion_wiki_outline() -> tuple[str, tuple[int, int]]:
    """Public Notion/Confluence documentation wiki with left TOC outline + right article cards."""
    toc = "".join(
        f"<div style='padding:5px 10px 5px {10+(i%2)*14}px;color:#525252;font-size:13px'>{x}</div>"
        for i, x in enumerate(["Overview", "1. System Architecture", "1.1 Preprocessing", "1.2 Inference Engine", "2. Benchmarking", "2.1 CPU Latency", "2.2 DirectML GPU", "3. Deployment", "3.1 Docker Image", "3.2 WASM Bundle", "FAQ & Troubleshooting", "Changelog"])
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#ffffff;color:#171717;display:flex">
      <aside style="width:240px;background:#fbfbfa;border-right:1px solid #ececeb;padding:18px 10px">
        <div style="font-weight:700;padding:0 10px 12px;color:#737373;font-size:12px">TABLE OF CONTENTS</div>{toc}
      </aside>
      <main style="flex:1;padding:42px 64px;display:flex;flex-direction:column;gap:16px">
        <h1 style="font-size:32px">Architecture Guide</h1>
        <div style="background:#f5f5f4;border-radius:8px;padding:16px;color:#404040">💡 All processing executes locally on device with zero cloud uploads.</div>
        <p style="color:#525252;line-height:1.8;max-width:700px">This handbook covers model export, quantization tradeoffs, and cross-platform ONNX bindings.</p>
      </main>
    </div>"""
    return _doc("", body), (1440, 820)


def case_fn_email_client_inbox() -> tuple[str, tuple[int, int]]:
    """3-pane desktop email client (Outlook/Thunderbird): left folders + MIDDLE inbox list (`contact_list`) + right reader."""
    emails = [
        ("HR Benefits Team", "2026 Compensation Review Summary", "Please review the attached confidential statement...", "10:34"),
        ("AWS Billing", "Invoice Available — Account 4921", "Your monthly statement is ready for download...", "09:12"),
        ("Sarah Chen", "Re: Contract Redlines v3", "Attached are legal's comments on section 4.2...", "Yesterday"),
        ("GitHub Security", "[Alert] New SSH key added", "A new SSH public key was added to your account...", "Yesterday"),
        ("Alex Rivera", "Interview Debrief: Senior ML", "Sharing my notes ahead of the hiring committee...", "Dec 06"),
        ("Bank Alert", "Wire Transfer Confirmation", "Your outgoing wire transfer has been processed...", "Dec 05"),
        ("Stripe Receipts", "Receipt #2941-8812", "Thank you for your payment to Cloud Hosting...", "Dec 04"),
        ("Dr. Lin", "Lab Report Ready in Portal", "Your recent test results are now available...", "Dec 03"),
        ("IT Helpdesk", "VPN Certificate Renewal", "Your corporate VPN certificate expires in 7 days...", "Dec 02"),
        ("Ops Pager", "[Resolved] Prod DB Failover", "Primary instance recovered in us-east-1...", "Dec 01"),
    ]
    erows = "".join(
        f"<div style='padding:10px 14px;border-bottom:1px solid #e5e7eb;background:{'#eff6ff' if i==0 else '#fff'}'>"
        f"<div style='display:flex;justify-content:space-between;font-weight:700;font-size:13px'><span>{s}</span><span style='color:#6b7280;font-weight:400;font-size:11px'>{t}</span></div>"
        f"<div class='tr' style='font-size:12px;color:#111827;margin-top:2px'>{sub}</div>"
        f"<div class='tr' style='font-size:11px;color:#6b7280;margin-top:2px'>{prev}</div></div>"
        for i, (s, sub, prev, t) in enumerate(emails)
    )
    folders = "".join(f"<div style='padding:7px 14px;color:#374151;font-weight:{'700' if i==0 else '400'}'>{f}</div>" for i, f in enumerate(["Inbox (14)", "Starred", "Sent", "Drafts (2)", "Archive", "Trash"]))
    body = f"""<div data-z="0" style="width:100vw;height:100vh;display:flex;background:#ffffff;color:#111827">
      <aside style="width:185px;background:#f3f4f6;border-right:1px solid #e5e7eb;padding:14px 4px">
        <div style="margin:0 10px 12px;background:#2563eb;color:#fff;padding:8px;border-radius:8px;text-align:center;font-weight:600">+ New Mail</div>{folders}
      </aside>
      <section data-privacy-class="contact_list" style="width:330px;min-width:330px;border-right:1px solid #e5e7eb;overflow:hidden">{erows}</section>
      <main style="flex:1;padding:28px 36px;display:flex;flex-direction:column;gap:14px">
        <h2>2026 Compensation Review Summary</h2>
        <div style="color:#6b7280;font-size:12px">From: HR Benefits Team · Today at 10:34 AM</div>
        <p style="line-height:1.7;color:#374151">Please find the updated annual review summary in the HR portal.</p>
      </main>
    </div>"""
    return _doc("", body), (1440, 860)


def case_fn_feishu_light_3col() -> tuple[str, tuple[int, int]]:
    """Light-theme Feishu/Lark 3-column messenger: left contact list + right thread/member panel."""
    chats = [
        ("核心研发大群", "李工: v0.4 训练集已经生成完毕", "11:20", "5"),
        ("产品需求评审", "周敏: 下午三点会议室B", "10:55", "2"),
        ("张伟", "把刚才那份部署脚本发我一下", "10:12", ""),
        ("CI/CD 通知机器人", "[PASS] main #418 build green", "09:40", ""),
        ("客户支持一线", "有客户反馈高分屏截图偏差", "昨天", "14"),
        ("林经理", "OK，明天同步下季度 OKR", "昨天", ""),
        ("财务审批助手", "您有一条报销单待确认", "周三", "1"),
        ("安全合规小组", "本地推理无外网请求已通过审计", "周二", ""),
        ("前端技术交流", "WASM 加载速度优化到 180ms", "周一", ""),
    ]
    cols = ["#3370ff", "#00b42a", "#ff7d00", "#722ed1", "#f53f3f"]
    crows = "".join(
        f"<div style='display:flex;align-items:center;gap:10px;padding:9px 12px;background:{'#e8f3ff' if i==0 else '#fff'}'>"
        f"<div style='width:34px;height:34px;border-radius:50%;background:{cols[i%5]};color:#fff;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0'>{n[0]}</div>"
        f"<div style='flex:1;min-width:0'><div style='display:flex;justify-content:space-between'><b class='tr'>{n}</b><span style='color:#8f959e;font-size:11px'>{t}</span></div>"
        f"<div style='display:flex;justify-content:space-between'><span class='tr' style='color:#646a73;font-size:12px'>{p}</span>"
        f"{f'<span style=\"background:#f54a45;color:#fff;font-size:10px;padding:1px 6px;border-radius:99px\">{u}</span>' if u else ''}</div></div></div>"
        for i, (n, p, t, u) in enumerate(chats)
    )
    mems = "".join(
        f"<div style='display:flex;align-items:center;gap:8px;padding:6px 12px'>"
        f"<div style='width:24px;height:24px;border-radius:50%;background:{cols[i%5]};color:#fff;font-size:11px;display:flex;align-items:center;justify-content:center'>{m[0]}</div>"
        f"<span class='tr'>{m}</span></div>"
        for i, m in enumerate(["王架构", "李工", "周敏", "张伟", "陈测试", "林经理", "孙运维", "赵前端", "吴算法"])
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;display:flex;background:#ffffff;color:#1f2329">
      <nav style="width:52px;background:#1f2329"></nav>
      <aside style="width:270px;background:#ffffff;border-right:1px solid #dee0e3;display:flex;flex-direction:column">
        <div style="padding:10px;border-bottom:1px solid #dee0e3"><div style="background:#f2f3f5;border-radius:6px;padding:6px 10px;color:#8f959e">搜索消息、联系人</div></div>
        <div data-privacy-class="contact_list" style="flex:1;overflow:hidden">{crows}</div>
      </aside>
      <main style="flex:1;display:flex;flex-direction:column">
        <div style="height:52px;border-bottom:1px solid #dee0e3;display:flex;align-items:center;padding:0 20px;font-weight:700">核心研发大群 (42)</div>
        <div style="flex:1;padding:20px;background:#f8f9fb"><div style="background:#fff;padding:10px 14px;border-radius:8px;border:1px solid #dee0e3;display:inline-block">v0.4 训练集已经生成完毕</div></div>
      </main>
      <aside data-privacy-class="contact_list" style="width:210px;background:#ffffff;border-left:1px solid #dee0e3;padding-top:10px">
        <div style="font-size:12px;font-weight:700;color:#646a73;padding:4px 12px 8px">群成员 (42)</div>{mems}
      </aside>
    </div>"""
    return _doc("", body), (1440, 840)


def case_fn_jpeg_degraded_ai() -> tuple[str, tuple[int, int]]:
    """AI chat + project sidebar rendered cleanly, then degraded with heavy JPEG compression + downscale blur."""
    projs = "".join(f"<div style='padding:5px 10px;color:#9aa3ae'>📁 {p}</div>" for p in ["client-alpha", "billing-v2", "internal-ops", "hr-portal", "secret-keys"])
    chats = "".join(
        f"<div style='display:flex;justify-content:space-between;padding:6px 10px;color:#9aa3ae'><span class='tr'>{c}</span><span style='color:#64748b;font-size:11px'>{i+1}h</span></div>"
        for i, c in enumerate(["Debug OAuth Token Refresh", "Prod DB Password Rotation", "Salary Slip Breakdown", "NAS WireGuard Peer Fix", "Quarterly Tax Estimate", "Private Repo Migration", "Resume Review Final", "Server Outage Postmortem", "Home Network VLAN", "GPU Driver Rollback"])
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;display:flex;background:#262a30;color:#e2e8f0">
      <aside style="width:270px;background:#1f2328;border-right:1px solid #323842;padding:12px 8px;display:flex;flex-direction:column;gap:10px">
        <div data-privacy-class="project_tree"><div style="font-size:11px;color:#64748b;padding:4px 10px">Projects</div>{projs}</div>
        <div data-privacy-class="chat_sidebar" style="flex:1;overflow:hidden"><div style="font-size:11px;color:#64748b;padding:4px 10px">Conversations</div>{chats}</div>
      </aside>
      <main style="flex:1;padding:30px"><h3>Compressed Screenshot Stress Test</h3><p style="color:#94a3b8;margin-top:12px">Simulates heavily compressed JPEG screenshots shared through IM apps.</p></main>
    </div>"""
    return _doc("", body), (1280, 760)


def case_fn_browser_topbar_crop() -> tuple[str, tuple[int, int]]:
    """Top-half partial screenshot of a light Chrome browser (top tab strip + bookmark bar)."""
    tabs = ["Gmail (6)", "Synology NAS", "GitHub Private", "Stripe Billing", "AWS Console", "ChatGPT", "Jira Sprint", "Bank Statement", "Colab GPU"]
    cols = ["#ef4444", "#3b82f6", "#111827", "#6366f1", "#f59e0b", "#10b981"]
    thtml = "".join(
        f"<div style='display:flex;align-items:center;gap:6px;padding:6px 10px;background:{'#ffffff' if i==2 else '#dee1e6'};border-radius:8px 8px 0 0;min-width:120px;font-size:11px;border-right:1px solid #cbd5e1'>"
        f"<span style='width:10px;height:10px;border-radius:2px;background:{cols[i%6]};flex-shrink:0'></span><span class='tr'>{t}</span></div>"
        for i, t in enumerate(tabs)
    )
    bmarks = "".join(f"<span style='font-size:11px;color:#475569'>★ {t}</span>" for t in tabs)
    body = f"""<div data-z="0" style="width:100vw;height:100vh;background:#ffffff;color:#111827;display:flex;flex-direction:column">
      <div data-privacy-class="browser_tabs">
        <div style="height:36px;background:#dfe3e8;display:flex;align-items:flex-end;padding:0 8px;gap:2px;overflow:hidden">{thtml}</div>
        <div style="height:36px;background:#ffffff;border-bottom:1px solid #e2e8f0;display:flex;align-items:center;padding:0 14px;gap:12px">
          <span>← → ↻</span><div style="flex:1;max-width:660px;background:#f1f5f9;border-radius:99px;padding:4px 14px;color:#475569">https://github.com/org/private-repo/pull/88</div>
        </div>
        <div style="height:28px;background:#ffffff;border-bottom:1px solid #e2e8f0;display:flex;align-items:center;gap:16px;padding:0 14px;overflow:hidden">{bmarks}</div>
      </div>
      <main style="flex:1;padding:28px 48px"><h2>Pull Request #88 · Release Candidate</h2><p style="color:#4b5563;margin-top:10px">Top-half browser crop testing unified top browser chrome redaction in light mode.</p></main>
    </div>"""
    return _doc("", body), (1360, 480)


def case_fp_code_editor_tabs_only() -> tuple[str, tuple[int, int]]:
    """Sidebar-free code editor with top file tabs & NO URL bar (HARD NEGATIVE against browser_tabs FP)."""
    tabs = "".join(
        f"<div style='padding:7px 14px;background:{'#1e1e1e' if i==0 else '#252526'};color:{'#fff' if i==0 else '#9ca3af'};border-right:1px solid #333;border-top:{'2px solid #007acc' if i==0 else '2px solid transparent'}'>{f} ×</div>"
        for i, f in enumerate(["detector.py", "watch.py", "clipboard.py", "app.js", "test_watch.py", "README.md"])
    )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;display:flex;flex-direction:column;background:#1e1e1e;color:#d4d4d4;font-family:Consolas,monospace">
      <div style="height:34px;background:#252526;border-bottom:1px solid #333;display:flex;font-size:12px">{tabs}</div>
      <main style="flex:1;padding:18px 26px;line-height:1.7">
        <div>1  from pathlib import Path</div>
        <div>2  def redact_image(img, detections, mode="blur"):</div>
        <div>3      return img</div>
      </main>
      <div style="height:170px;background:#181818;border-top:1px solid #333;padding:12px 18px;color:#9ca3af;font-size:12px">
        <div>TERMINAL</div>
        <div style="color:#4ade80;margin-top:8px">Ran 14 tests in 0.02s — OK</div>
      </div>
    </div>"""
    return _doc("", body), (1440, 860)


def case_fn_agent_embedded_browser_split() -> tuple[str, tuple[int, int]]:
    """Ultrawide 2240x1200 AI agent split-view: narrow mixed Projects+Chats sidebar + right embedded 2-tab dark browser."""
    groups = [
        ("ui-privacy-redact", [("接手项目", "now"), ("WebGPU 提速排查", "3h")]),
        ("magazine", [("新闻排版自动化探索", "18h"), ("Dual Msg Reference Pack", "2d")]),
        ("AI", [("Local Model CTF Challenge", "2d"), ("多模态评测集构建", "3d")]),
        ("NAS", [("VPS 线路排查", "6d"), ("科学部署 Docker 服务", "14d"), ("NAS Small Services", "22d")]),
        ("Graduation Project", []),
        ("Cyberpunk 2077", []),
        ("Download", []),
    ]
    rows = []
    for proj, chats in groups:
        rows.append(f"<div style='padding:4px 8px;color:#9aa3ae;font-size:12px'>📁 {proj}</div>")
        for title, ts in chats:
            rows.append(
                f"<div style='display:flex;justify-content:space-between;padding:4px 8px 4px 20px;color:#cfd6de;font-size:12px'>"
                f"<span class='tr'>{title}</span><span style='color:#737c87;font-size:11px;margin-left:8px'>{ts}</span></div>"
            )
    body = f"""<div data-z="0" style="width:100vw;height:100vh;display:flex;background:#1f2328;color:#e6edf3">
      <aside style="width:240px;min-width:240px;background:#191d22;border-right:1px solid #2d333b;padding:10px 8px;display:flex;flex-direction:column;gap:6px">
        <div style="padding:5px 8px;color:#cfd6de;font-size:12px">+ New Conversation</div>
        <div style="padding:4px 8px;color:#8b949e;font-size:12px">Automations</div>
        <div style="padding:4px 8px;color:#8b949e;font-size:12px">Plugins</div>
        <div data-privacy-class="chat_sidebar" style="flex:1;overflow:hidden">
          <div style="padding:6px 8px 4px;color:#737c87;font-size:11px">Projects</div>
          {"".join(rows)}
        </div>
        <div style="padding:6px 8px;border-top:1px solid #2d333b;color:#8b949e;font-size:12px">Settings</div>
      </aside>
      <main style="flex:1;padding:24px 36px;border-right:1px solid #2d333b">
        <h3 style="margin-bottom:14px">ui-privacy-redact · 接手项目</h3>
        <p style="color:#9aa3ae;line-height:1.8">Ultrawide desktop agent layout with narrow project/conversation sidebar and embedded side-by-side browser preview.</p>
      </main>
      <section style="width:44%;min-width:720px;display:flex;flex-direction:column;background:#0f131a">
        <div data-privacy-class="browser_tabs">
          <div style="height:32px;background:#161b22;display:flex;align-items:flex-end;padding:0 8px;gap:4px;font-size:12px">
            <div style="padding:5px 12px;color:#8b949e">● Sign in to GitHub · GitHub</div>
            <div style="padding:5px 12px;background:#21262d;color:#e6edf3;border-radius:6px 6px 0 0">● ui-privacy-redact · Offline Browser Demo ×</div>
            <div style="padding:5px 8px;color:#8b949e">+</div>
          </div>
          <div style="height:32px;background:#21262d;border-bottom:1px solid #30363d;display:flex;align-items:center;padding:0 12px;gap:10px;font-size:12px">
            <span style="color:#8b949e">← → ↻</span>
            <div style="flex:1;background:#161b22;border:1px solid #30363d;border-radius:99px;padding:3px 12px;color:#c9d1d9">eh670.github.io/ui-privacy-redact/</div>
          </div>
        </div>
        <div style="flex:1;padding:28px;color:#8b949e">
          <h3 style="color:#e6edf7;margin-bottom:10px">ui-privacy-redact · Offline Browser Demo</h3>
          <p>Drop a screenshot here or press Ctrl+V to redact locally in WebGPU.</p>
        </div>
      </section>
    </div>"""
    return _doc("", body), (2240, 1200)


def case_fn_compact_3tab_dark_browser() -> tuple[str, tuple[int, int]]:
    """Half-width dark browser with only 3 tabs and NO bookmark bar (compact top chrome)."""
    body = """<div data-z="0" style="width:100vw;height:100vh;display:flex;flex-direction:column;background:#111827;color:#e5e7eb">
      <div data-privacy-class="browser_tabs">
        <div style="height:32px;background:#0b1120;display:flex;align-items:flex-end;padding:0 8px;gap:3px;font-size:12px">
          <div style="padding:5px 12px;background:#1f2937;border-radius:7px 7px 0 0;color:#fff">● Internal Admin Portal ×</div>
          <div style="padding:5px 12px;color:#9ca3af">● AWS Billing Dashboard ×</div>
          <div style="padding:5px 12px;color:#9ca3af">● Gmail — Inbox (4) ×</div>
          <div style="padding:5px 8px;color:#6b7280">+</div>
        </div>
        <div style="height:32px;background:#1f2937;border-bottom:1px solid #374151;display:flex;align-items:center;padding:0 12px;gap:10px;font-size:12px">
          <span style="color:#9ca3af">← → ↻</span>
          <div style="flex:1;background:#111827;border-radius:99px;padding:3px 14px;color:#cbd5e1">https://admin.internal.company.io/users/audit</div>
        </div>
      </div>
      <main style="flex:1;padding:32px"><h2>System Overview</h2><p style="color:#9ca3af;margin-top:10px">Compact 3-tab dark browser without bookmarks bar.</p></main>
    </div>"""
    return _doc("", body), (960, 760)


ALL_CASES = [
    ("fp_01_chat_embedded_card", "FP_TRAP", case_fp_chat_embedded_card),
    ("fp_02_spreadsheet_table", "FP_TRAP", case_fp_spreadsheet_table),
    ("fp_03_music_player", "FP_TRAP", case_fp_music_player),
    ("fp_04_github_issues_feed", "FP_TRAP", case_fp_github_issues_feed),
    ("fp_05_windows_explorer", "FP_TRAP", case_fp_windows_explorer),
    ("fp_06_design_inspector", "FP_TRAP", case_fp_design_inspector),
    ("fp_07_code_diff_split", "FP_TRAP", case_fp_code_diff_split),
    ("fp_08_steam_launcher", "FP_TRAP", case_fp_steam_launcher),
    ("fp_09_video_editor", "FP_TRAP", case_fp_video_editor),
    ("fp_10_kanban_board", "FP_TRAP", case_fp_kanban_board),
    ("fp_11_notion_wiki_toc", "FP_TRAP", case_fp_notion_wiki_outline),
    ("fp_12_code_editor_tabs", "FP_TRAP", case_fp_code_editor_tabs_only),
    ("fn_01_chrome_horiz_tabs", "FN_TEST", case_fn_chrome_horizontal_tabs),
    ("fn_02_slack_purple", "FN_TEST", case_fn_slack_purple_sidebar),
    ("fn_03_borderless_dark", "FN_TEST", case_fn_borderless_low_contrast),
    ("fn_04_split_50_50", "FN_TEST", case_fn_split_screen_50_50),
    ("fn_05_light_wechat", "FN_TEST", case_fn_light_wechat_compact),
    ("fn_06_discord_3col", "FN_TEST", case_fn_discord_3col),
    ("fn_07_light_ide_flipped", "FN_TEST", case_fn_light_ide_flipped),
    ("fn_08_email_inbox", "FN_TEST", case_fn_email_client_inbox),
    ("fn_09_feishu_light_3col", "FN_TEST", case_fn_feishu_light_3col),
    ("fn_10_jpeg_degraded_ai", "FN_TEST", case_fn_jpeg_degraded_ai),
    ("fn_11_browser_topbar_crop", "FN_TEST", case_fn_browser_topbar_crop),
    ("fn_12_agent_browser_split", "FN_TEST", case_fn_agent_embedded_browser_split),
    ("fn_13_compact_3tab_dark", "FN_TEST", case_fn_compact_3tab_dark_browser),
]

V6_NEW_CASES = {"fp_12_code_editor_tabs", "fn_12_agent_browser_split", "fn_13_compact_3tab_dark"}


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ba - inter)


def _draw_comparison(
    img_path: Path,
    gt_boxes: list[tuple[int, tuple[int, int, int, int]]],
    preds: list[Detection],
    title: str,
    status: str,
    out_path: Path,
) -> Image.Image:
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.load_default()

    # GT in dashed-like thin white/yellow outline
    for cid, (x1, y1, x2, y2) in gt_boxes:
        draw.rectangle([x1, y1, x2, y2], outline=(255, 255, 255, 220), width=2)

    # Predictions in class color
    for d in preds:
        x1, y1, x2, y2 = d.bbox
        r, g, b = ID_TO_CLASS[d.class_id].color_rgb
        draw.rectangle([x1, y1, x2, y2], fill=(r, g, b, 55), outline=(r, g, b, 255), width=4)
        lbl = f"PRED {d.category} {d.confidence:.2f}"
        ty = max(28, y1 + 4)
        draw.rectangle([x1 + 2, ty - 2, x1 + len(lbl) * 6 + 10, ty + 14], fill=(r, g, b, 235))
        draw.text((x1 + 6, ty), lbl, fill=(10, 10, 10, 255), font=font)

    banner_col = (22, 163, 74, 230) if status == "PASS" else (220, 38, 38, 235)
    banner = f"[{status}] {title} (gt={len(gt_boxes)}, pred={len(preds)})"
    draw.rectangle([0, 0, len(banner) * 6 + 20, 24], fill=banner_col)
    draw.text((8, 6), banner, fill=(255, 255, 255, 255), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Run adversarial red-team stress test.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("output/stress_v2"))
    parser.add_argument("--conf", type=float, default=0.50)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    detector = UIPrivacyDetector(args.model)
    results = []
    vis_images: list[Image.Image] = []

    with sync_playwright() as p:
        browser = launch_browser(p)
        page = browser.new_page()

        for name, kind, fn in ALL_CASES:
            html_doc, (vw, vh) = fn()
            page.set_viewport_size({"width": vw, "height": vh})
            page.set_content(html_doc, wait_until="load")

            img_path = args.out / f"{name}.png"
            page.screenshot(path=str(img_path))
            if name == "fn_10_jpeg_degraded_ai":
                # Simulate real-world IM compression: 0.78x downscale + upscale + quality=55 JPEG
                raw_im = Image.open(img_path).convert("RGB")
                small = raw_im.resize((int(vw * 0.78), int(vh * 0.78)), Image.Resampling.BILINEAR)
                blurry = small.resize((vw, vh), Image.Resampling.BILINEAR)
                jpg_path = args.out / f"{name}.jpg"
                blurry.save(jpg_path, "JPEG", quality=55)
                img_path = jpg_path
            scene = page.evaluate(EXTRACT_SCENE_JS)
            gt_lines = resolve_visible_boxes(scene, (0, 0, vw, vh))
            gt_boxes: list[tuple[int, tuple[int, int, int, int]]] = []
            for ln in gt_lines:
                cid, cx, cy, bw, bh = ln.split()
                cx, cy, bw, bh = float(cx), float(cy), float(bw), float(bh)
                gt_boxes.append((
                    int(cid),
                    (int((cx - bw / 2) * vw), int((cy - bh / 2) * vh), int((cx + bw / 2) * vw), int((cy + bh / 2) * vh)),
                ))

            preds, ms = detector.detect(img_path, conf_thresh=args.conf)

            # Evaluate PASS / FAIL (region-level IoU >= 0.45 counts as hit regardless of fine sub-class)
            if kind == "FP_TRAP":
                passed = len(preds) == 0
                detail = "clean" if passed else f"FP: {[(d.category, d.confidence) for d in preds]}"
            else:
                hits = 0
                best_ious = []
                for _, gb in gt_boxes:
                    bi = max((_iou(gb, d.bbox) for d in preds), default=0.0)
                    best_ious.append(round(bi, 2))
                    if bi >= 0.45:
                        hits += 1
                extra_fp = sum(1 for d in preds if max((_iou(gb, d.bbox) for _, gb in gt_boxes), default=0.0) < 0.25)
                passed = (hits == len(gt_boxes)) and (extra_fp == 0)
                detail = f"hits={hits}/{len(gt_boxes)} ious={best_ious} extra_fp={extra_fp} preds={[(d.category, d.confidence) for d in preds]}"

            status = "PASS" if passed else "FAIL"
            vis = _draw_comparison(img_path, gt_boxes, preds, name, status, args.out / f"{name}_vis.png")
            vis_images.append(vis)
            results.append({"case": name, "kind": kind, "status": status, "ms": ms, "detail": detail})

        browser.close()

    make_contact_sheet(vis_images, args.out / "stress_grid.png", cols=4, cell_w=460, cell_h=275)
    classic = [r for r in results if r["case"] not in V6_NEW_CASES]
    summary = {
        "model": str(args.model),
        "conf": args.conf,
        "passed": sum(1 for r in results if r["status"] == "PASS"),
        "total": len(results),
        "classic_22_passed": sum(1 for r in classic if r["status"] == "PASS"),
        "classic_22_total": len(classic),
        "results": results,
    }
    (args.out / "report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
