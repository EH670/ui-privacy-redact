# ui-privacy-redact

[![CI](https://github.com/EH670/ui-privacy-redact/actions/workflows/ci.yml/badge.svg)](https://github.com/EH670/ui-privacy-redact/actions/workflows/ci.yml)
[![Live Demo (WebGPU / WASM)](https://img.shields.io/badge/Live_Demo-WebGPU_%2F_WASM-10b981)](https://eh670.github.io/ui-privacy-redact/)
[![Windows Desktop App](https://img.shields.io/badge/Windows_Tray_App-ui--privacy--redact--desktop-0078d4)](https://github.com/EH670/ui-privacy-redact-desktop)
[![Releases](https://img.shields.io/github/v/release/EH670/ui-privacy-redact?include_prereleases)](https://github.com/EH670/ui-privacy-redact/releases)

> **Looking for a ready-to-use Windows system-tray auto-redactor?** Try the standalone pure-Rust desktop app **[EH670/ui-privacy-redact-desktop](https://github.com/EH670/ui-privacy-redact-desktop)** — zero WebView, `~0.6 MB` standby RAM, `<90 MB` 4K peak, seamless halo Blur / global-grid Mosaic, zero-race in-flight `Ctrl+V` paste guard, `Ctrl+Z` undo, and UAC-free Administrator autostart. ([Download Latest Windows x64 Portable](https://github.com/EH670/ui-privacy-redact-desktop/releases/latest))

Lightweight, 100% offline **UI privacy region detector**, synthetic multi-window dataset pipeline, Python CLI/SDK, and zero-upload browser WebGPU/WASM demo for automatically redacting sensitive UI containers in screenshots — including chat sidebars, IM contact/member lists, email inboxes, IDE project trees, and browser tab/URL strips.

> Unlike OCR/regex PII redactors that only catch formatted text (emails, phone numbers, API keys), `ui-privacy-redact` detects **unstructured layout-level privacy containers** (private conversation titles, workspace folder trees, Slack/Discord `# channels`, IM contacts, and browser tabs/URL bars) locally in ~`50 ms` on CPU with zero cloud calls.

![Synthetic Multi-Window Preview](assets/synth_v3_contact_sheet.png)

## Model Lineup (`v6`, 960px ONNX)

Download weights from [GitHub Releases](https://github.com/EH670/ui-privacy-redact/releases):

| Model | Backbone | ONNX Size | CPU / WebGPU Latency | Val `mAP50` (`50–95`) | 25-Case Red-Team (`conf=0.50`) | 4K HiDPI (`3840×2160`) | Recommended For |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ui_privacy_v6_n_int8.onnx`** | `YOLO11n INT8` | `4.33 MB` | `~45 ms` CPU (`~70 MB` 4K peak) | — *(PTQ)* | **`23 / 25`** (`12/12` zero FP) | **`25 / 25`** (`IoU 0.934`) | Ultra-low-RAM desktop default (`.ort` mmap) |
| **`ui_privacy_v6_s_int8.onnx`** | `YOLO11s INT8` | `11.95 MB` | `~63 ms` CPU (`~82 MB` 4K peak) | — *(PTQ)* | **`24 / 25`** (`12/12` zero FP, `18/18` recall) | **`23 / 25`** (`IoU 0.909`) | High-recall desktop & native 4K (`< 100 MB` peak) |
| **`ui_privacy_v6_n.onnx`** | `YOLO11n FP32` | `10.37 MB` | `~55 ms` / `~30–55 ms` | `0.986` (`0.977`) | **`23 / 25`** (`12/12` zero FP) | **`25 / 25`** (`IoU 0.939`) | Browser WebGPU/WASM demo, DirectML GPU |
| **`ui_privacy_v6_s.onnx`** | `YOLO11s FP32` | `36.38 MB` | `~90 ms` | `0.984` (`0.979`) | **`23 / 25`** (`12/12` zero FP, `3/3` new v6 traps) | **`22 / 25`** (`IoU 0.906`) | DirectML GPU acceleration, reference FP32 |

> Previous `v5` weights (`ui_privacy_v5_n.onnx`, `ui_privacy_v5_s.onnx`) remain available under `v0.5.0-beta` / `v0.6.0-beta` releases (`v5_s` scores `21/25` on the expanded 25-case benchmark).

## Label Taxonomy

| ID | Class | Target UI Regions |
| :-: | :--- | :--- |
| `0` | `chat_sidebar` | AI assistant conversation histories, Slack/Discord `# channel` sidebars, app session lists |
| `1` | `contact_list` | IM contact/conversation lists, Direct Messages, group/server member panels, email client inbox lists |
| `2` | `project_tree` | IDE file explorers (left or right) and workspace project folder trees |
| `3` | `browser_tabs` | Browser vertical tab sidebars and unified horizontal browser top chrome (tabs + URL bar + bookmark bar) |

## Quick Start

### 1. Install Python Package & CLI

```bash
pip install -e .

# Optional: install Playwright for local synthetic dataset generation & red-team eval
pip install -e ".[synth]"
```

### 2. CLI Usage (Single File, Batch Directory, or Clipboard Auto-Redact)

```bash
# Redact a single screenshot (--model auto-detects local models/ui_privacy_v6_n.onnx if omitted)
ui-privacy-redact \
  --model models/ui_privacy_v6_n.onnx \
  --input screenshot.png \
  --out redacted.png \
  --mode blur \
  --conf 0.50

# Batch redact a whole directory, filtering specific categories
ui-privacy-redact \
  --model models/ui_privacy_v6_s.onnx \
  --input ./raw_screenshots/ \
  --out ./clean_screenshots/ \
  --categories chat_sidebar,contact_list,browser_tabs \
  --mode mosaic

# Clipboard auto-redaction watcher (Windows native / macOS):
# Capture with Win+Shift+S / PrtSc -> auto-redact in ~55 ms -> Ctrl+V directly
ui-privacy-redact watch --mode blur --beep

# Optional: also strip hidden/blind watermarks (light | medium | strong) or inspect via reveal mode
ui-privacy-redact --input shot.png --out clean.png --strip-watermark medium
ui-privacy-redact --input shot.png --out revealed.png --reveal-watermark contrast
ui-privacy-redact watch --mode blur --strip-watermark light --beep
```

Clipboard watcher highlights:
- Zero idle CPU on Windows via native `GetClipboardSequenceNumber` polling + content-hash loop prevention
- Leaves clipboard untouched when no privacy regions are detected
- Global hotkeys on Windows (`--no-hotkeys` to disable): **`Ctrl+Alt+Shift+P`** pauses/resumes; **`Ctrl+Alt+Shift+Z`** restores the last unredacted original screenshot to clipboard without re-triggering

### 3. Python SDK API

```python
from PIL import Image
from sdk import UIPrivacyDetector, redact_image, strip_watermark

detector = UIPrivacyDetector("models/ui_privacy_v6_n.onnx")
img = Image.open("screenshot.png")
detections, elapsed_ms = detector.detect(img, conf_thresh=0.50)
redacted = redact_image(img, detections, mode="blur", strength=16)
cleaned, wm_stats = strip_watermark(redacted, level="medium")
cleaned.save("redacted.png")
```

### 4. Offline Browser Demo (ONNX Runtime Web · WebGPU / WASM)

Try it immediately in your browser — **zero image uploads**, runs 100% locally via WebGPU (`~30–55 ms`) with automatic WASM fallback:

- **Live Demo (auto-loads `ui_privacy_v6_n.onnx`)**: https://eh670.github.io/ui-privacy-redact/
- Or run locally from source:

```bash
python -m http.server -d web 8080
# Open http://127.0.0.1:8080/index.html
```

Features:
- **WebGPU-first with automatic WASM fallback** and background kernel warmup
- One-click built-in synthetic sample screenshots, drag-and-drop, or `Ctrl+V` clipboard paste
- Instant `<1 ms` confidence threshold filtering and per-category toggles (`chat_sidebar`, `contact_list`, `project_tree`, `browser_tabs`)
- **Click any box** to toggle redaction on/off, **drag anywhere** on the image to add a manual mask, then **Copy PNG** to clipboard or **Download PNG**
- Optional **Hidden Watermark Defense** (`Light` / `Medium` / `Strong` zero-warp strip levels offloaded to a Web Worker for smooth 4K editing) and **Reveal View** (`Contrast` / `Bitplane`) to verify invisible watermarks disappear locally
- Load any custom exported `.onnx` weight file from disk (or pass `?model=./ui_privacy_v6_s.onnx`)

### 5. Synthetic Data, Red-Team Benchmark & Tests

```bash
# Generate synthetic multi-window YOLO dataset locally
python -m synth.generate --count 100 --out output/dataset_v5 --format jpg --workers 4 --preview-count 16

# Run 22-case adversarial red-team stress test
python -m eval.stress_test --model models/ui_privacy_v5_s.onnx --out output/stress_v5_s --conf 0.50

# Run unit tests & end-to-end Web WASM demo verification
python -m unittest discover -s tests -v
python -m eval.verify_web_demo --model models/ui_privacy_v5_n.onnx --image output/stress_v5_n/fn_01_chrome_horiz_tabs.png
```

## Milestones

| Version | Dataset & Model | Val `mAP50` | Red-Team (`conf=0.50`) | Highlights |
| :--- | :--- | :---: | :---: | :--- |
| **`v0.1`** | 600 single-window · `YOLO11n @ 640px` | — | — | Validated zero-shot synthetic-to-real transfer on unseen AI/IM apps |
| **`v0.2`** | 2,000 multi-window · `YOLO11n @ 960px` | `0.940` | `8 / 14` | Added `browser_tabs`, Z-order occlusion subtraction, eliminated web search card & icon rail FPs |
| **`v0.3`** | 3,000 multi-window · `YOLO11n @ 960px` | `0.966` | `11 / 14` (`18 / 22`) | Added Slack/Discord `# channels`, flipped IDE, embedded chat mini-images, media & design negatives |
| **`v0.4`** | 3,600 multi-window · `YOLO11n @ 960px` | `0.949` | `20 / 22` (`11/11` FP clean) | Added spreadsheet, file explorer, Steam launcher hard negatives, email inbox, JPEG aug, strip merger |
| **`v0.5`** | 4,200 multi-window · `YOLO11n` + `YOLO11s @ 960px` | **`0.996`** | **`21 / 22`** (`11/11` FP clean) | Unified browser top chrome (tabs + URL + bookmarks -> `browser_tabs` AP50 `0.989`), macOS chrome, dual-tier ONNX |
| **`v0.6`** | Packaging & Tooling Release | — | — | Pure-frontend offline WebGPU/WASM demo (`web/` + GitHub Pages), `ui-privacy-redact` batch CLI, GitHub Actions CI |
| **`v0.7`** | 4,800 v6 multi-window · `YOLO11n` + `YOLO11s @ 960px` | **`0.986`** | **`23 / 25`** (`12/12` FP clean) | Ultrawide 2K split-views, embedded compact dark browser topbars, borderless low-contrast sidebars, code-tab hard negatives, offline clipboard auto-redaction (`watch` + Win32 hotkeys) |

## License

[MIT](LICENSE)
