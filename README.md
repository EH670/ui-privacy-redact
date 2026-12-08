# ui-privacy-redact

轻量、100% 本地离线、面向 **UI 语义隐私区块**（聊天侧边栏、联系人/群成员列表、项目文件树、浏览器垂直标签与书签栏）的开源检测模型、合成数据管线与推理 SDK。

> 解决现有 OCR/正则脱敏无法识别“非结构化历史会话标题/项目名/标签页”的痛点，同时避免 VLM 延迟过高与云端隐私泄露。

![Synthetic v2 Multi-Window Preview](assets/synth_v2_contact_sheet.png)

## v0.2 标签体系

| ID | 类别名 | 覆盖范围 |
| :-: | :--- | :--- |
| `0` | `chat_sidebar` | AI 对话 / 应用历史会话列表（标题、相对时间戳等） |
| `1` | `contact_list` | IM 联系人列表 / 群聊成员列表（头像、昵称、预览、角标） |
| `2` | `project_tree` | IDE 文件树、工作区项目文件夹列表 |
| `3` | `browser_tabs` | 浏览器垂直标签栏与书签栏 |

## 架构特点
- **零隐私风险数据管线（`synth/`）**：基于 Playwright 多窗口叠层合成（支持壁纸、任务栏、悬浮窗阴影、Z-order 精确遮挡减法裁框、局部框选裁剪与定向难负样本），通过 `getBoundingClientRect()` 自动导出像素级 YOLO 标注。
- **轻量本地推理 SDK（`sdk/`）**：仅依赖 `onnxruntime` + `numpy` + `Pillow`（无 `torch`/`cv2`），自动读取模型输入尺寸（支持 `640` / `960`），内置跨类别 NMS 与高斯模糊 / 马赛克 / 纯色遮罩。
- **单模型体积与速度（`v0.2` YOLO11n @ `960px`）**：ONNX 权重 `10.37 MB`，普通 CPU 单图推理约 `~53 ms`。

## 快速使用

### 1. 安装依赖
```bash
pip install -e .
# 如需本地生成合成数据集：
pip install -e ".[synth]"
```

### 2. 本地检测与自动打码
从 GitHub Releases 下载 `ui_privacy_v2.onnx` 放到 `models/` 目录后执行：
```bash
python -m sdk.detector \
  --model models/ui_privacy_v2.onnx \
  --image screenshot.png \
  --out redacted.png \
  --mode blur \
  --conf 0.70
```

Python API：
```python
from sdk import UIPrivacyDetector, redact_image
from PIL import Image

detector = UIPrivacyDetector("models/ui_privacy_v2.onnx")
img = Image.open("screenshot.png")
detections, elapsed_ms = detector.detect(img, conf_thresh=0.70)
redacted = redact_image(img, detections, mode="blur")
```

### 3. 生成合成 YOLO 数据集
```bash
python -m synth.generate --count 100 --out output/dataset_v2 --format jpg --workers 4 --preview-count 16
```

### 4. 生成 Colab 训练笔记本
```bash
python colab/build_notebook.py
# 生成 colab/ui_privacy_v2_train.ipynb（内嵌 SHA256 校验的 synth/ 代码）
```

## 里程碑记录
- **v0.1**：单窗口 4 模板（600 图，`640px`），验证纯合成数据可零样本迁移至真实 Antigravity / QQ NT 界面。
- **v0.2**：升级为 4 类标签 + 多窗口叠层 Z-order 遮挡合成 + 白底搜索卡/窄图标条/终端难负样本（2,000 图，`960px`），消除白底卡片与窄图标栏误报，真实截图主侧边栏/垂直标签栏置信度达 `0.95~0.97`。

## License
MIT
