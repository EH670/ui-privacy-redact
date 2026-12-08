/* Pure client-side ONNX Runtime Web detector & interactive redactor.
 * Zero network uploads: all preprocessing, NMS, strip merging, and canvas blurring run locally.
 */

const CLASSES = [
  { id: 0, name: "chat_sidebar", color: "#ff5656" },
  { id: 1, name: "contact_list", color: "#40baff" },
  { id: 2, name: "project_tree", color: "#52d68a" },
  { id: 3, name: "browser_tabs", color: "#ffc43d" },
];

const state = {
  session: null,
  inputName: "images",
  imgsz: 960,
  sourceImage: null,
  detections: [],
  enabledCats: new Set(CLASSES.map((c) => c.name)),
  mode: "blur",
  strength: 16,
  confThresh: 0.5,
  showBoxes: true,
};

const els = {
  modelInput: document.getElementById("modelInput"),
  loadModelBtn: document.getElementById("loadModelBtn"),
  modelStatus: document.getElementById("modelStatus"),
  imageInput: document.getElementById("imageInput"),
  loadImageBtn: document.getElementById("loadImageBtn"),
  categoryChecks: document.getElementById("categoryChecks"),
  modeSelect: document.getElementById("modeSelect"),
  strengthRange: document.getElementById("strengthRange"),
  strengthVal: document.getElementById("strengthVal"),
  confRange: document.getElementById("confRange"),
  confVal: document.getElementById("confVal"),
  showBoxes: document.getElementById("showBoxes"),
  detList: document.getElementById("detList"),
  downloadBtn: document.getElementById("downloadBtn"),
  dropzone: document.getElementById("dropzone"),
  placeholder: document.getElementById("placeholder"),
  canvas: document.getElementById("previewCanvas"),
  perfBar: document.getElementById("perfBar"),
};

function initCategoryToggles() {
  els.categoryChecks.innerHTML = "";
  for (const c of CLASSES) {
    const label = document.createElement("label");
    label.className = "check-item";
    label.innerHTML = `
      <input type="checkbox" checked data-cat="${c.name}" />
      <span class="swatch" style="background:${c.color}"></span>
      <span>${c.name}</span>
    `;
    label.querySelector("input").addEventListener("change", (e) => {
      if (e.target.checked) state.enabledCats.add(c.name);
      else state.enabledCats.delete(c.name);
      render();
    });
    els.categoryChecks.appendChild(label);
  }
}

async function loadModelBuffer(buffer, label) {
  els.modelStatus.textContent = `Loading ${label}...`;
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    const session = await ort.InferenceSession.create(buffer, {
      executionProviders: ["wasm"],
    });
    state.session = session;
    state.inputName = session.inputNames[0];
    // Infer square input size from metadata if available, else default 960
    const meta = session.inputMetadata?.[0]?.dimensions;
    state.imgsz = Array.isArray(meta) && typeof meta[2] === "number" ? meta[2] : 960;
    els.modelStatus.textContent = `Loaded ${label} (imgsz=${state.imgsz}, WASM local).`;
    if (state.sourceImage) await runInference();
  } catch (err) {
    els.modelStatus.textContent = `Model load failed: ${err.message}`;
    console.error(err);
  }
}

function letterbox(img, target) {
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const scale = Math.min(target / w, target / h);
  const nw = Math.round(w * scale);
  const nh = Math.round(h * scale);
  const padW = (target - nw) / 2;
  const padH = (target - nh) / 2;

  const off = document.createElement("canvas");
  off.width = target;
  off.height = target;
  const ctx = off.getContext("2d");
  ctx.fillStyle = "rgb(114,114,114)";
  ctx.fillRect(0, 0, target, target);
  ctx.drawImage(img, Math.round(padW - 0.1), Math.round(padH - 0.1), nw, nh);

  const imgData = ctx.getImageData(0, 0, target, target).data;
  const area = target * target;
  const tensorData = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    tensorData[i] = imgData[i * 4] / 255.0;
    tensorData[area + i] = imgData[i * 4 + 1] / 255.0;
    tensorData[2 * area + i] = imgData[i * 4 + 2] / 255.0;
  }
  return {
    tensor: new ort.Tensor("float32", tensorData, [1, 3, target, target]),
    scale,
    padW,
    padH,
    origW: w,
    origH: h,
  };
}

function nms(boxes, scores, iouThresh = 0.45) {
  const order = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).map((x) => x[1]);
  const keep = [];
  while (order.length > 0) {
    const i = order.shift();
    keep.push(i);
    const a = boxes[i];
    const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
    for (let k = order.length - 1; k >= 0; k--) {
      const b = boxes[order[k]];
      const ix1 = Math.max(a[0], b[0]);
      const iy1 = Math.max(a[1], b[1]);
      const ix2 = Math.min(a[2], b[2]);
      const iy2 = Math.min(a[3], b[3]);
      const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
      const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
      const iou = inter / (areaA + areaB - inter + 1e-6);
      if (iou > iouThresh) order.splice(k, 1);
    }
  }
  return keep;
}

function mergeHorizontalStrips(dets) {
  const strips = [];
  const others = [];
  for (const d of dets) {
    const [x1, y1, x2, y2] = d.bbox;
    const w = x2 - x1;
    const h = y2 - y1;
    if (d.category === "browser_tabs" && h <= 130 && w >= h * 2.5) strips.push(d);
    else others.push(d);
  }
  if (strips.length <= 1) return dets;
  strips.sort((a, b) => a.bbox[1] - b.bbox[1] || a.bbox[0] - b.bbox[0]);
  const merged = [];
  for (const cur of strips) {
    const [cx1, cy1, cx2, cy2] = cur.bbox;
    const ch = Math.max(1, cy2 - cy1);
    let placed = false;
    for (let i = 0; i < merged.length; i++) {
      const [mx1, my1, mx2, my2] = merged[i].bbox;
      const mh = Math.max(1, my2 - my1);
      const yInter = Math.max(0, Math.min(cy2, my2) - Math.max(cy1, my1));
      const yRatio = yInter / Math.min(ch, mh);
      const xGap = Math.max(0, Math.max(cx1 - mx2, mx1 - cx2));
      if (yRatio >= 0.45 && xGap <= 120) {
        merged[i] = {
          ...merged[i],
          confidence: Math.max(merged[i].confidence, cur.confidence),
          bbox: [Math.min(mx1, cx1), Math.min(my1, cy1), Math.max(mx2, cx2), Math.max(my2, cy2)],
        };
        placed = true;
        break;
      }
    }
    if (!placed) merged.push(cur);
  }
  return [...others, ...merged].sort((a, b) => b.confidence - a.confidence);
}

async function runInference() {
  if (!state.session || !state.sourceImage) {
    render();
    return;
  }
  els.perfBar.textContent = "Running local WASM inference...";
  const t0 = performance.now();
  const { tensor, scale, padW, padH, origW, origH } = letterbox(state.sourceImage, state.imgsz);
  const outputs = await state.session.run({ [state.inputName]: tensor });
  const outTensor = outputs[state.session.outputNames[0]];
  const dims = outTensor.dims; // [1, 4+C, N]
  const data = outTensor.data;
  const numCh = dims[1];
  const numAnchors = dims[2];
  const numClasses = numCh - 4;

  const candBoxes = [];
  const candScores = [];
  const candClasses = [];

  for (let i = 0; i < numAnchors; i++) {
    let bestC = 0;
    let bestS = -1;
    for (let c = 0; c < numClasses; c++) {
      const s = data[(4 + c) * numAnchors + i];
      if (s > bestS) {
        bestS = s;
        bestC = c;
      }
    }
    if (bestS < state.confThresh) continue;
    const cx = data[0 * numAnchors + i];
    const cy = data[1 * numAnchors + i];
    const bw = data[2 * numAnchors + i];
    const bh = data[3 * numAnchors + i];
    candBoxes.push([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]);
    candScores.push(bestS);
    candClasses.push(bestC);
  }

  const keep = nms(candBoxes, candScores, 0.45);
  let dets = keep.map((k) => {
    const b = candBoxes[k];
    const cls = CLASSES[candClasses[k]] || CLASSES[0];
    return {
      classId: cls.id,
      category: cls.name,
      color: cls.color,
      confidence: Number(candScores[k].toFixed(4)),
      enabled: true,
      bbox: [
        Math.max(0, Math.min(origW, Math.round((b[0] - padW) / scale))),
        Math.max(0, Math.min(origH, Math.round((b[1] - padH) / scale))),
        Math.max(0, Math.min(origW, Math.round((b[2] - padW) / scale))),
        Math.max(0, Math.min(origH, Math.round((b[3] - padH) / scale))),
      ],
    };
  });

  dets = mergeHorizontalStrips(dets);
  state.detections = dets;
  const elapsed = (performance.now() - t0).toFixed(1);
  els.perfBar.textContent = `Local WASM inference: ${elapsed} ms · ${dets.length} region(s) detected.`;
  render();
}

function render(includeOutlines = state.showBoxes) {
  if (!state.sourceImage) return;
  const img = state.sourceImage;
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  els.canvas.width = w;
  els.canvas.height = h;
  els.canvas.style.display = "block";
  els.placeholder.style.display = "none";
  els.dropzone.classList.add("has-image");

  const ctx = els.canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(img, 0, 0, w, h);

  const active = state.detections.filter((d) => d.enabled && state.enabledCats.has(d.category));
  for (const d of active) {
    const [x1, y1, x2, y2] = d.bbox;
    const rw = Math.max(1, x2 - x1);
    const rh = Math.max(1, y2 - y1);
    ctx.save();
    ctx.beginPath();
    ctx.rect(x1, y1, rw, rh);
    ctx.clip();
    if (state.mode === "solid") {
      ctx.fillStyle = "#202226";
      ctx.fillRect(x1, y1, rw, rh);
    } else if (state.mode === "mosaic") {
      const blk = Math.max(6, state.strength);
      const sw = Math.max(1, Math.floor(rw / blk));
      const sh = Math.max(1, Math.floor(rh / blk));
      const tmp = document.createElement("canvas");
      tmp.width = sw;
      tmp.height = sh;
      tmp.getContext("2d").drawImage(img, x1, y1, rw, rh, 0, 0, sw, sh);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(tmp, 0, 0, sw, sh, x1, y1, rw, rh);
      ctx.imageSmoothingEnabled = true;
    } else {
      ctx.filter = `blur(${state.strength}px)`;
      ctx.drawImage(img, 0, 0, w, h);
    }
    ctx.restore();
  }

  if (includeOutlines) {
    for (const d of state.detections) {
      if (!state.enabledCats.has(d.category)) continue;
      const [x1, y1, x2, y2] = d.bbox;
      ctx.save();
      ctx.strokeStyle = d.color;
      ctx.lineWidth = d.enabled ? 3 : 2;
      if (!d.enabled) ctx.setLineDash([6, 6]);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const tag = `${d.category} ${d.confidence.toFixed(2)}${d.enabled ? "" : " (OFF)"}`;
      ctx.font = "bold 12px monospace";
      const tw = ctx.measureText(tag).width + 12;
      const ty = Math.max(2, y1 + 2);
      ctx.fillStyle = d.color;
      ctx.fillRect(x1 + 2, ty, tw, 18);
      ctx.fillStyle = "#111";
      ctx.fillText(tag, x1 + 7, ty + 13);
      ctx.restore();
    }
  }

  // Update sidebar detection list
  els.detList.innerHTML = "";
  if (state.detections.length === 0) {
    els.detList.innerHTML = '<span class="hint">No privacy regions detected.</span>';
  } else {
    state.detections.forEach((d, idx) => {
      const item = document.createElement("div");
      item.className = `det-pill${d.enabled ? "" : " disabled"}`;
      item.innerHTML = `<span><span class="swatch" style="display:inline-block;background:${d.color};margin-right:6px"></span>${d.category}</span><span>${d.confidence.toFixed(2)}</span>`;
      item.addEventListener("click", () => {
        state.detections[idx].enabled = !state.detections[idx].enabled;
        render();
      });
      els.detList.appendChild(item);
    });
  }
  els.downloadBtn.disabled = false;
}

function loadImageFile(file) {
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = async () => {
    state.sourceImage = img;
    state.detections = [];
    await runInference();
    URL.revokeObjectURL(url);
  };
  img.src = url;
}

// Event wiring
els.loadModelBtn.addEventListener("click", () => els.modelInput.click());
els.modelInput.addEventListener("change", async (e) => {
  const f = e.target.files?.[0];
  if (f) await loadModelBuffer(await f.arrayBuffer(), f.name);
});

els.loadImageBtn.addEventListener("click", () => els.imageInput.click());
els.imageInput.addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (f) loadImageFile(f);
});

els.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropzone.classList.add("dragover");
});
els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
els.dropzone.addEventListener("drop", async (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("dragover");
  const f = e.dataTransfer.files?.[0];
  if (!f) return;
  if (f.name.endsWith(".onnx")) await loadModelBuffer(await f.arrayBuffer(), f.name);
  else if (f.type.startsWith("image/")) loadImageFile(f);
});

window.addEventListener("paste", (e) => {
  for (const item of e.clipboardData?.items || []) {
    if (item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) loadImageFile(f);
      break;
    }
  }
});

els.canvas.addEventListener("click", (e) => {
  if (!state.detections.length) return;
  const rect = els.canvas.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width) * els.canvas.width;
  const y = ((e.clientY - rect.top) / rect.height) * els.canvas.height;
  for (const d of state.detections) {
    if (!state.enabledCats.has(d.category)) continue;
    const [x1, y1, x2, y2] = d.bbox;
    if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
      d.enabled = !d.enabled;
      render();
      break;
    }
  }
});

els.modeSelect.addEventListener("change", (e) => {
  state.mode = e.target.value;
  render();
});
els.strengthRange.addEventListener("input", (e) => {
  state.strength = Number(e.target.value);
  els.strengthVal.textContent = String(state.strength);
  render();
});
els.confRange.addEventListener("change", async (e) => {
  state.confThresh = Number(e.target.value);
  els.confVal.textContent = state.confThresh.toFixed(2);
  await runInference();
});
els.showBoxes.addEventListener("change", (e) => {
  state.showBoxes = e.target.checked;
  render();
});

els.downloadBtn.addEventListener("click", () => {
  render(false);
  const a = document.createElement("a");
  a.download = "redacted.png";
  a.href = els.canvas.toDataURL("image/png");
  a.click();
  render(state.showBoxes);
});

initCategoryToggles();

// Optional URL query parameter ?model=./ui_privacy_v5_n.onnx for hosted deployments
const presetModel = new URLSearchParams(window.location.search).get("model");
if (presetModel) {
  fetch(presetModel)
    .then((r) => (r.ok ? r.arrayBuffer() : null))
    .then((buf) => {
      if (buf) loadModelBuffer(buf, presetModel);
    })
    .catch(() => {});
}
