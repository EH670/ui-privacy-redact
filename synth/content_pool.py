"""Realistic synthetic bilingual text pools (100% fictional, zero real PII)."""

import random

CONVERSATION_TITLES_EN = [
    "Local IPv6 Status Check",
    "NAS Small Services Deployment",
    "Analyzing Endfield Project Origin",
    "Windows Memory Usage Troubleshooting",
    "Video Editing and Compression Pipeline",
    "Monthly Token Usage Check",
    "Multi-Agent Collaboration Capabilities",
    "GitHub Authorship Options Explained",
    "Filter Out Blurry Bird Photos",
    "Fix Docker Compose Network Timeout",
    "Postgres Index Tuning Notes",
    "Compare Rust vs Go for CLI Tools",
    "Explain WebGPU Compute Shaders",
    "Refactor Auth Middleware to JWT",
    "Debug ONNX Runtime Dynamic Shapes",
    "Summarize Q3 Architecture RFC",
    "Draft Release Notes v0.4.2",
    "Optimize React Virtualized List",
    "Nginx Reverse Proxy WebSocket Error",
    "Kubernetes Pod Eviction Postmortem",
    "Generate Unit Tests for Parser",
    "SQLite WAL Mode Concurrency Limits",
    "Linux Systemd Service Auto Restart",
    "Design Rate Limiter with Token Bucket",
]

CONVERSATION_TITLES_ZH = [
    "照片筛选脚本优化",
    "电脑崩溃重启原因排查",
    "识别会话用量监控插件",
    "模型量化 INT8 精度掉点分析",
    "局域网 NAS 异地组网方案",
    "Windows 高 DPI 截图坐标偏移修复",
    "简历项目经历润色建议",
    "周报总结与下周排期",
    "家庭宽带公网 IPv6 端口映射",
    "显卡驱动回退后黑屏处理",
    "前端 Canvas 高斯模糊性能优化",
    "毕业论文实验图表配色方案",
    "MySQL 慢查询索引覆盖排查",
    "开源协议 MIT 与 Apache 2.0 区别",
    "远程桌面延迟高排查记录",
    "自动备份脚本定时任务配置",
    "多显示器缩放不一致问题",
    "本地部署轻量视觉检测模型",
]

PROJECT_NAMES = [
    "photo-filter",
    "graduation-project",
    "nas-stack",
    "tts-pipeline",
    "yolo-detect",
    "ui-privacy-redact",
    "dotfiles",
    "notes-vault",
    "api-gateway",
    "shader-lab",
    "mobile-client",
    "invoice-ocr",
    "media-indexer",
    "home-automation",
    "rust-proxy",
    "docs-site",
    "照片筛选",
    "毕设实验",
    "个人博客",
    "数据采集",
    "Download",
    "Workspace-Dev",
]

BROWSER_TAB_TITLES = [
    "NAS - Synology DiskStation",
    "GitHub - devuser/private-infra",
    "Google AI Studio · Prompt Lab",
    "Cloudflare Dashboard · DNS",
    "IP 质量体检报告 - 代理检测",
    "Billing & Invoices · Cloud",
    "Tailscale Admin Console",
    "Notion - 2026 Q4 个人规划",
    "Gmail - 收件箱 (14)",
    "Proxmox VE · pve-home",
    "Hugging Face - Datasets",
    "Bilibili - 3D 渲染教程",
    "ArtStation - Concept Art",
    "Google Colab - train_v2.ipynb",
    "Grafana - HomeLab Metrics",
    "RouterOS WebFig · 192.168.1.1",
    "StackOverflow - ONNX NMS",
    "淘宝 - 订单详情",
]

BOOKMARK_ITEMS = [
    "GitHub", "NAS管理", "AI Studio", "Cloudflare", "Grafana",
    "ArtStation", "Sketchfab", "Colab", "DockerHub", "论文检索",
    "测速工具", "网盘", "文档库", "内网入口",
]

CHANNEL_NAMES = [
    "general", "engineering", "announcements", "dev-ops", "incidents",
    "releases", "design-review", "random", "security-audit", "backend",
    "frontend", "model-weights", "bug-reports", "q4-roadmap", "voice-lobby",
    "private-ops", "customer-support", "infra-alerts", "daily-standup",
]

MEDIA_TRACKS = [
    ("Neon Drift", "Synth Studio", "3:42"),
    ("Rainy Window", "Lo-Fi Lab", "2:54"),
    ("Focus Mode", "Ambient Tape", "4:18"),
    ("Night Highway", "Analog Wave", "3:59"),
    ("Quiet Library", "Piano Works", "3:15"),
    ("Ocean Static", "Deep Sleep", "5:02"),
    ("Solar Echo", "Modular Drift", "4:11"),
    ("City Lights", "Midnight Bus", "3:28"),
    ("Cloud Walk", "Soft Keys", "2:47"),
    ("After Hours", "Mono Signal", "4:35"),
    ("Horizon Line", "Vesper", "3:50"),
    ("Warm Vinyl", "Beat Loop", "3:06"),
]

GROUP_MEMBERS = [
    ("林知远", "群主", "#d97706"),
    ("陈默-Dev", "管理员", "#2563eb"),
    ("小鱼儿", "管理员", "#2563eb"),
    ("客服小助手", "机器人", "#0891b2"),
    ("Alex_K", "", ""),
    ("周明轩", "", ""),
    ("NightOwl99", "", ""),
    ("测试账号02", "", ""),
    ("张雨晴", "", ""),
    ("RefactorBot", "管理员", "#2563eb"),
    ("老王修电脑", "", ""),
    ("Mika_Chan", "", ""),
]

IDE_FILES = [
    ("src", True, [
        ("main.py", "PY", "M"),
        ("detector.py", "PY", ""),
        ("overlay.rs", "RS", "U"),
        ("config.ts", "TS", "M"),
        ("utils.py", "PY", ""),
    ]),
    ("models", True, [
        ("privacy_v2.onnx", "BIN", ""),
        ("labels.yaml", "YML", ""),
    ]),
    ("web-demo", True, [
        ("App.tsx", "TSX", "M"),
        ("worker.ts", "TS", ""),
        ("styles.css", "CSS", ""),
    ]),
    ("tests", True, [
        ("test_crop.py", "PY", ""),
        ("test_bbox.py", "PY", "U"),
    ]),
    ("README.md", False, []),
    ("package.json", False, []),
    ("pyproject.toml", False, []),
    (".env.local", False, []),
]

IM_CONTACTS = [
    ("产品研发群 (18)", "林经理: 下周二前把接口文档更新一下", "10:42", "3"),
    ("陈思远", "[图片] 刚才那个报错截图我发你了", "10:15", "1"),
    ("运维告警通知", "Node-03 CPU 使用率恢复正常 (28%)", "09:50", ""),
    ("设计评审小组", "王小羽: 新版暗黑模式配色已上传", "昨天", "12"),
    ("Alex Rivera", "Can you check PR #214 before lunch?", "昨天", ""),
    ("前端交流群", "有人遇到 Vite 6 打包内存溢出吗", "昨天", "99+"),
    ("李明", "好的，晚点我拉一下最新分支测测", "星期三", ""),
    ("Sarah Chen", "Uploaded the revised benchmark CSV", "星期二", ""),
    ("文件传输助手", "budget_2026_draft.xlsx", "星期一", ""),
    ("后端架构组", "Redis 集群今晚 23:00 滚动升级", "12/04", ""),
    ("周凯", "周末打球去不去？", "12/03", "2"),
    ("DevOps Alerts", "Build #892 passed on main branch", "12/01", ""),
    ("UI/UX Sync", "Let's simplify the sidebar spacing", "11/28", ""),
    ("张伟", "收到，明天上午同步进度", "11/25", ""),
]

REL_TIMESTAMPS = [
    "12m", "45m", "1h", "3h", "8h", "14h", "15h", "20h",
    "1d", "2d", "3d", "5d", "7d", "8d", "10d", "11d", "17d", "18d", "21d", "22d",
]

DOCS_NAV_SECTIONS = [
    ("Getting Started", ["Introduction", "Installation", "Quick Start", "CLI Reference", "Configuration"]),
    ("Core Concepts", ["Architecture", "Routing", "Middleware", "State Management", "Error Handling"]),
    ("API Reference", ["Client Options", "Hooks & Events", "Plugins", "Type Definitions", "Migration Guide"]),
    ("Deployment", ["Docker", "Static Export", "Environment Variables", "Troubleshooting"]),
]

APP_NAV_MENUS = [
    ["首页", "代理", "订阅", "连接", "规则", "日志", "测试", "设置"],
    ["Overview", "Proxies", "Profiles", "Connections", "Rules", "Logs", "Settings"],
    ["General", "Appearance", "Shortcuts", "Notifications", "Storage", "Network", "Privacy", "About"],
    ["仪表盘", "节点管理", "流量统计", "告警规则", "系统日志", "插件市场", "偏好设置"],
]

CODE_SNIPPETS = [
    """import math
from dataclasses import dataclass

@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

def clip_box(box: Box, w: int, h: int) -> Box | None:
    x1 = max(0.0, min(box.x1, float(w)))
    y1 = max(0.0, min(box.y1, float(h)))
    x2 = max(0.0, min(box.x2, float(w)))
    y2 = max(0.0, min(box.y2, float(h)))
    if (x2 - x1) < 24 or (y2 - y1) < 32:
        return None
    return Box(x1, y1, x2, y2)
""",
    """export async function runInference(session, tensor) {
  const feeds = { images: tensor };
  const start = performance.now();
  const output = await session.run(feeds);
  const elapsedMs = Math.round(performance.now() - start);
  return { boxes: postprocess(output.output0), elapsedMs };
}

function postprocess(raw, scoreThreshold = 0.35) {
  const results = [];
  for (let i = 0; i < raw.dims[1]; i++) {
    const score = raw.data[i * 6 + 4];
    if (score >= scoreThreshold) {
      results.push({ score, cls: raw.data[i * 6 + 5] });
    }
  }
  return results;
}
""",
]


def sample_conversation_titles(rng: random.Random, count: int, lang_mode: str) -> list[str]:
    if lang_mode == "en":
        pool = CONVERSATION_TITLES_EN
    elif lang_mode == "zh":
        pool = CONVERSATION_TITLES_ZH
    else:
        pool = CONVERSATION_TITLES_EN + CONVERSATION_TITLES_ZH
    return [rng.choice(pool) for _ in range(count)]
