# ui-privacy-redact

Lightweight, 100% offline **UI privacy region detector**, synthetic multi-window dataset pipeline, and ONNX Runtime SDK for automatically redacting sensitive UI containers in screenshots — including chat sidebars, IM contact/member lists, IDE project trees, and browser tab strips.

> Unlike OCR/regex PII redactors that only catch formatted text (emails, phone numbers, API keys), `ui-privacy-redact` detects **unstructured layout-level privacy containers** (such as private conversation titles, workspace folder names, and browser history tabs) locally in ~50 ms on CPU without sending unredacted screenshots to any cloud API.

![Synthetic v2 Multi-Window Preview](assets/synth_v2_contact_sheet.png)

## Label Taxonomy (`v0.2`)

| ID | Class | Target UI Regions |
| :-: | :--- | :--- |
| `0` | `chat_sidebar` | AI assistant or app conversation history lists (titles, relative timestamps, recent chats) |
| `1` | `contact_list` | IM contact/conversation lists and group member panels (avatars, names, previews, unread badges) |
| `2` | `project_tree` | IDE file explorers and workspace project folder trees |
| `3` | `browser_tabs` | Browser vertical tab sidebars and bookmark/tab strips |

## Highlights

- **Privacy-Safe Synthetic Pipeline (`synth/`)**: Renders realistic single-window and multi-window layered desktops via Playwright (with wallpapers, taskbars, floating window shadows, exact Z-order occlusion subtraction, partial drag-crop simulation, and targeted hard negatives), exporting pixel-accurate YOLO labels from `getBoundingClientRect()`. Supports multilingual (English + CJK) synthetic UI rendering for cross-locale generalization.
- **Zero-Heavy-Dependency SDK (`sdk/`)**: Runs locally with only `onnxruntime`, `numpy`, and `Pillow` (no `torch` or `opencv` required). Auto-detects the model input size (`640` / `960`), performs class-agnostic NMS, and provides Gaussian blur, pixel mosaic, and solid mask redaction.
- **Compact & Fast (`v0.2`, YOLO11n @ `960px`)**: `10.37 MB` ONNX model, ~`53 ms` per image on CPU (`CPUExecutionProvider`).

## Quick Start

### 1. Install

```bash
pip install -e .

# Optional: install Playwright for local synthetic dataset generation
pip install -e ".[synth]"
```

### 2. Detect & Redact Locally

Download `ui_privacy_v2.onnx` from [GitHub Releases](https://github.com/EH670/ui-privacy-redact/releases/tag/v0.2.0-alpha) into `models/`, then run:

```bash
python -m sdk.detector \
  --model models/ui_privacy_v2.onnx \
  --image screenshot.png \
  --out redacted.png \
  --mode blur \
  --conf 0.70
```

Python API:

```python
from PIL import Image
from sdk import UIPrivacyDetector, redact_image

detector = UIPrivacyDetector("models/ui_privacy_v2.onnx")
img = Image.open("screenshot.png")
detections, elapsed_ms = detector.detect(img, conf_thresh=0.70)
redacted = redact_image(img, detections, mode="blur")
redacted.save("redacted.png")
```

### 3. Generate Synthetic YOLO Dataset

```bash
python -m synth.generate \
  --count 100 \
  --out output/dataset_v2 \
  --format jpg \
  --workers 4 \
  --preview-count 16
```

### 4. Run Adversarial Red-Team Benchmark

```bash
python -m eval.stress_test --model models/ui_privacy_v2.onnx --out output/stress_v2 --conf 0.50
```

### 5. Build Colab Training Notebook

```bash
python colab/build_notebook.py
# Outputs colab/ui_privacy_v2_train.ipynb with SHA256-verified embedded synth/ sources
```

## Milestones

- **`v0.1`**: Initial 4-template single-window generator (600 images @ `640px`), validating zero-shot synthetic-to-real transfer on unseen desktop chat/IM apps.
- **`v0.2`**: Expanded to 4 privacy classes (`+browser_tabs`), multi-window Z-order occlusion compositor, and targeted hard negatives (web search/analytics cards, narrow icon toolbars, navigation menus, terminals; 2,000 images @ `960px`), eliminating false positives on search cards and icon rails while reaching `0.95–0.97` confidence on real unseen sidebars and vertical tab strips.

## License

[MIT](LICENSE)
