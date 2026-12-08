# ui-privacy-redact

Lightweight, 100% offline **UI privacy region detector**, synthetic multi-window dataset pipeline, and ONNX Runtime SDK for automatically redacting sensitive UI containers in screenshots — including chat sidebars, IM contact/member lists, IDE project trees, and browser tab strips.

> Unlike OCR/regex PII redactors that only catch formatted text (emails, phone numbers, API keys), `ui-privacy-redact` detects **unstructured layout-level privacy containers** (such as private conversation titles, workspace folder names, Slack/Discord channels, and browser history tabs) locally in ~50 ms on CPU without sending unredacted screenshots to any cloud API.

![Synthetic v3 Multi-Window Preview](assets/synth_v3_contact_sheet.png)

## Label Taxonomy (`v0.3`)

| ID | Class | Target UI Regions |
| :-: | :--- | :--- |
| `0` | `chat_sidebar` | AI assistant conversation histories, Slack/Discord `# channel` sidebars, app session lists |
| `1` | `contact_list` | IM contact/conversation lists, Direct Messages, and group/server member panels |
| `2` | `project_tree` | IDE file explorers (left or right) and workspace project folder trees |
| `3` | `browser_tabs` | Browser vertical tab sidebars, horizontal top tab strips, and bookmark bars |

## Highlights

- **Privacy-Safe Synthetic Pipeline (`synth/`)**: Renders realistic single-window, 50/50 split-screen, and multi-window layered desktops via Playwright (with wallpapers, taskbars, floating window shadows, exact Z-order occlusion subtraction, partial drag-crop simulation, embedded chat mini-cards, and targeted hard negatives), exporting pixel-accurate YOLO labels from `getBoundingClientRect()`. Supports multilingual (English + CJK) synthetic UI rendering.
- **Zero-Heavy-Dependency SDK (`sdk/`)**: Runs locally with only `onnxruntime`, `numpy`, and `Pillow` (no `torch` or `opencv` required). Auto-detects model input size (`640` / `960`), performs class-agnostic NMS, and provides Gaussian blur, pixel mosaic, and solid mask redaction.
- **Compact & Fast (`v0.3`, YOLO11n @ `960px`)**: `10.37 MB` ONNX model, ~`49 ms` per image on CPU (`CPUExecutionProvider`).

## Quick Start

### 1. Install

```bash
pip install -e .

# Optional: install Playwright for local synthetic dataset generation & red-team eval
pip install -e ".[synth]"
```

### 2. Detect & Redact Locally

Download `ui_privacy_v3.onnx` from [GitHub Releases](https://github.com/EH670/ui-privacy-redact/releases/tag/v0.3.0-alpha) into `models/`, then run:

```bash
python -m sdk.detector \
  --model models/ui_privacy_v3.onnx \
  --image screenshot.png \
  --out redacted.png \
  --mode blur \
  --conf 0.50
```

Python API:

```python
from PIL import Image
from sdk import UIPrivacyDetector, redact_image

detector = UIPrivacyDetector("models/ui_privacy_v3.onnx")
img = Image.open("screenshot.png")
detections, elapsed_ms = detector.detect(img, conf_thresh=0.50)
redacted = redact_image(img, detections, mode="blur")
redacted.save("redacted.png")
```

### 3. Generate Synthetic YOLO Dataset

```bash
python -m synth.generate \
  --count 100 \
  --out output/dataset_v3 \
  --format jpg \
  --workers 4 \
  --preview-count 16
```

### 4. Run Adversarial Red-Team Benchmark

```bash
python -m eval.stress_test --model models/ui_privacy_v3.onnx --out output/stress_v3 --conf 0.50
```

### 5. Remote GPU Training via Colab CLI

```bash
colab new -s v3 --gpu T4
colab upload output/synth_v3.tar.gz /content/synth_v3.tar.gz -s v3
colab exec -s v3 -f colab/train_v3_remote.py --timeout 3600
colab download /content/ui_privacy_v3.onnx models/ui_privacy_v3.onnx -s v3
colab stop -s v3
```

## Milestones

| Version | Dataset & Model | Validation `mAP50` | Adversarial Red-Team (`conf=0.50`) | Key Progress |
| :--- | :--- | :---: | :---: | :--- |
| **`v0.1`** | 600 single-window · `YOLO11n @ 640px` | — | — | Validated zero-shot synthetic-to-real transfer on unseen desktop AI/IM apps |
| **`v0.2`** | 2,000 multi-window · `YOLO11n @ 960px` | `0.940` | `8 / 14` | Added `browser_tabs`, Z-order occlusion subtraction, eliminated web search card & narrow icon rail FPs |
| **`v0.3`** | 3,000 multi-window · `YOLO11n @ 960px` | `0.966` | `11 / 14` (`18 / 22`) | Added Slack/Discord `# channels`, horizontal top tabs, flipped right-side IDE, embedded chat mini-images, media & design negatives |
| **`v0.4`** | 3,600 multi-window · `YOLO11n @ 960px` | `0.949` | **`20 / 22`** (**11/11 FP clean**) | Added spreadsheet, file explorer, Steam launcher hard negatives, email inbox, JPEG compression aug, SDK horizontal strip merger & unit tests |

## License

[MIT](LICENSE)
