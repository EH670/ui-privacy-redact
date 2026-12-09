/* Pure client-side ONNX Runtime Web detector & interactive redactor.
 * Zero network uploads: WebGPU-accelerated (with WASM fallback), warmup,
 * instant confidence filtering, and click-toggle / drag-to-add manual masks.
 */

const CLASSES = [
  { id: 0, name: "chat_sidebar", color: "#ff5656" },
  { id: 1, name: "contact_list", color: "#40baff" },
  { id: 2, name: "project_tree", color: "#52d68a" },
  { id: 3, name: "browser_tabs", color: "#ffc43d" },
];

const MANUAL_COLOR = "#c084fc";
const RAW_CONF_THRESH = 0.15;

const state = {
  session: null,
  backend: null,
  inputName: "images",
  imgsz: 960,
  sourceImage: null,
  rawDetections: [],
  detections: [],
  manualBoxes: [],
  disabledKeys: new Set(),
  enabledCats: new Set(CLASSES.map((c) => c.name)),
  mode: "blur",
  strength: 16,
  confThresh: 0.5,
  showBoxes: true,
  lastInferMs: null,
  sessionQueue: Promise.resolve(),
  drag: null,
  nextManualId: 1,
};

const els = {
  backendBadge: document.getElementById("backendBadge"),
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
  clearManualBtn: document.getElementById("clearManualBtn"),
  detList: document.getElementById("detList"),
  copyBtn: document.getElementById("copyBtn"),
  downloadBtn: document.getElementById("downloadBtn"),
  dropzone: document.getElementById("dropzone"),
  placeholder: document.getElementById("placeholder"),
  canvas: document.getElementById("previewCanvas"),
  perfBar: document.getElementById("perfBar"),
};

function enqueueSessionTask(fn) {
  const next = state.sessionQueue.then(fn, fn);
  state.sessionQueue = next.catch(() => {});
  return next;
}

function detKey(d) {
  const [x1, y1, x2, y2] = d.bbox;
  const q = (v) => Math.round(v / 12);
  return `${d.category}:${q(x1)},${q(y1)},${q(x2)},${q(y2)}`;
}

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

async function detectWebGPU() {
  if (!navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function createBestSession(buffer) {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  if (self.crossOriginIsolated) {
    ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 4);
  }

  const hasWebGPU = await detectWebGPU();
  if (hasWebGPU) {
    try {
      const session = await ort.InferenceSession.create(buffer.slice(0), {
        executionProviders: ["webgpu"],
      });
      return { session, backend: "WebGPU" };
    } catch (err) {
      console.warn("WebGPU session init failed, falling back to WASM:", err);
    }
  }

  const session = await ort.InferenceSession.create(buffer.slice(0), {
    executionProviders: ["wasm"],
  });
  const threads = ort.env.wasm.numThreads || 1;
  return { session, backend: threads > 1 ? `WASM (${threads}T)` : "WASM" };
}

async function loadModelBuffer(buffer, label) {
  els.modelStatus.textContent = `Initializing ${label}...`;
  try {
    const { session, backend } = await createBestSession(buffer);
    state.session = session;
    state.backend = backend;
    state.inputName = session.inputNames[0];
    const meta = session.inputMetadata?.[0]?.dimensions;
    state.imgsz = Array.isArray(meta) && typeof meta[2] === "number" ? meta[2] : 960;
    els.backendBadge.textContent = `100% Local · ${backend} · Zero Uploads`;

    // Warm up once to compile WebGPU WGSL shaders / WASM kernels before first user drop
    els.modelStatus.textContent = `Warming up ${label} (${backend})...`;
    await enqueueSessionTask(async () => {
      const dummy = new ort.Tensor(
        "float32",
        new Float32Array(3 * state.imgsz * state.imgsz),
        [1, 3, state.imgsz, state.imgsz],
      );
      await session.run({ [state.inputName]: dummy });
    });

    els.modelStatus.textContent = `Loaded ${label} (imgsz=${state.imgsz}, ${backend} local).`;
    if (state.sourceImage) await runInference();
  } catch (err) {
    els.modelStatus.textContent = `Model load failed: ${err.message}`;
    console.error(err);
  }
}

async function fetchModelWithProgress(url, label) {
  els.modelStatus.textContent = `Downloading ${label} to browser cache...`;
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const total = Number(resp.headers.get("content-length") || 0);

  if (!resp.body || !total) {
    const buf = await resp.arrayBuffer();
    await loadModelBuffer(buf, label);
    return;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const mb = (loaded / (1024 * 1024)).toFixed(1);
    const totalMb = (total / (1024 * 1024)).toFixed(1);
    els.modelStatus.textContent = `Downloading ${label}: ${mb} / ${totalMb} MB...`;
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  await loadModelBuffer(merged.buffer, label);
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
    const p = i << 2;
    tensorData[i] = imgData[p] * (1 / 255);
    tensorData[area + i] = imgData[p + 1] * (1 / 255);
    tensorData[2 * area + i] = imgData[p + 2] * (1 / 255);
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

function decodeOutput(outTensor, scale, padW, padH, origW, origH) {
  const dims = outTensor.dims;
  const data = outTensor.data;
  const raw = [];

  // Format 1: End-to-end nms=True output: [1, N, 6] -> [x1, y1, x2, y2, score, cls]
  if (dims.length === 3 && dims[2] === 6) {
    const n = dims[1];
    for (let i = 0; i < n; i++) {
      const off = i * 6;
      const score = data[off + 4];
      if (score < RAW_CONF_THRESH) continue;
      const cid = Math.round(data[off + 5]);
      const cls = CLASSES[cid];
      if (!cls) continue;
      const x1 = Math.max(0, Math.min(origW, Math.round((data[off] - padW) / scale)));
      const y1 = Math.max(0, Math.min(origH, Math.round((data[off + 1] - padH) / scale)));
      const x2 = Math.max(0, Math.min(origW, Math.round((data[off + 2] - padW) / scale)));
      const y2 = Math.max(0, Math.min(origH, Math.round((data[off + 3] - padH) / scale)));
      if (x2 > x1 && y2 > y1) {
        raw.push({
          classId: cls.id,
          category: cls.name,
          color: cls.color,
          confidence: Number(score.toFixed(4)),
          bbox: [x1, y1, x2, y2],
        });
      }
    }
    return raw;
  }

  // Format 2: Standard Ultralytics YOLO11 output: [1, 4+C, N]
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
    if (bestS < RAW_CONF_THRESH) continue;
    const cx = data[0 * numAnchors + i];
    const cy = data[1 * numAnchors + i];
    const bw = data[2 * numAnchors + i];
    const bh = data[3 * numAnchors + i];
    candBoxes.push([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]);
    candScores.push(bestS);
    candClasses.push(bestC);
  }

  const keep = nms(candBoxes, candScores, 0.45);
  for (const k of keep) {
    const b = candBoxes[k];
    const cls = CLASSES[candClasses[k]] || CLASSES[0];
    const x1 = Math.max(0, Math.min(origW, Math.round((b[0] - padW) / scale)));
    const y1 = Math.max(0, Math.min(origH, Math.round((b[1] - padH) / scale)));
    const x2 = Math.max(0, Math.min(origW, Math.round((b[2] - padW) / scale)));
    const y2 = Math.max(0, Math.min(origH, Math.round((b[3] - padH) / scale)));
    if (x2 > x1 && y2 > y1) {
      raw.push({
        classId: cls.id,
        category: cls.name,
        color: cls.color,
        confidence: Number(candScores[k].toFixed(4)),
        bbox: [x1, y1, x2, y2],
      });
    }
  }
  return raw;
}

function applyThresholdAndRender() {
  const filtered = state.rawDetections
    .filter((d) => d.confidence >= state.confThresh)
    .map((d) => ({ ...d, bbox: [...d.bbox] }));
  const merged = mergeHorizontalStrips(filtered).map((d) => ({
    ...d,
    enabled: !state.disabledKeys.has(detKey(d)),
  }));
  state.detections = merged;

  if (state.lastInferMs !== null) {
    const manualPart = state.manualBoxes.length ? ` + ${state.manualBoxes.length} manual` : "";
    els.perfBar.textContent = `Local ${state.backend || "WASM"} inference: ${state.lastInferMs} ms · ${merged.length} region(s) detected${manualPart}.`;
  }
  render();
}

async function runInference() {
  if (!state.session || !state.sourceImage) {
    render();
    return;
  }
  const targetImage = state.sourceImage;
  els.perfBar.textContent = `Running local ${state.backend || "WASM"} inference...`;

  await enqueueSessionTask(async () => {
    if (state.sourceImage !== targetImage || !state.session) return;
    const t0 = performance.now();
    const { tensor, scale, padW, padH, origW, origH } = letterbox(targetImage, state.imgsz);
    const outputs = await state.session.run({ [state.inputName]: tensor });
    const outTensor = outputs[state.session.outputNames[0]];
    state.rawDetections = decodeOutput(outTensor, scale, padW, padH, origW, origH);
    state.lastInferMs = (performance.now() - t0).toFixed(1);
    applyThresholdAndRender();
  });
}

function getAllVisibleRegions() {
  const auto = state.detections.filter((d) => state.enabledCats.has(d.category));
  return [...auto, ...state.manualBoxes];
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

  const visible = getAllVisibleRegions();
  const active = visible.filter((d) => d.enabled);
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
    for (const d of visible) {
      const [x1, y1, x2, y2] = d.bbox;
      ctx.save();
      ctx.strokeStyle = d.color;
      ctx.lineWidth = d.enabled ? 3 : 2;
      if (!d.enabled) ctx.setLineDash([6, 6]);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const tag = d.manual
        ? `manual${d.enabled ? "" : " (OFF)"}`
        : `${d.category} ${d.confidence.toFixed(2)}${d.enabled ? "" : " (OFF)"}`;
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

  // Live rubber-band preview while dragging a manual mask
  if (includeOutlines && state.drag && state.drag.moved) {
    const x1 = Math.min(state.drag.x0, state.drag.x1);
    const y1 = Math.min(state.drag.y0, state.drag.y1);
    const rw = Math.abs(state.drag.x1 - state.drag.x0);
    const rh = Math.abs(state.drag.y1 - state.drag.y0);
    ctx.save();
    ctx.strokeStyle = MANUAL_COLOR;
    ctx.fillStyle = "rgba(192, 132, 252, 0.18)";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.fillRect(x1, y1, rw, rh);
    ctx.strokeRect(x1, y1, rw, rh);
    ctx.restore();
  }

  // Update sidebar detection list
  els.detList.innerHTML = "";
  const allItems = [...state.detections, ...state.manualBoxes];
  if (allItems.length === 0) {
    els.detList.innerHTML = '<span class="hint">No privacy regions detected.</span>';
  } else {
    state.detections.forEach((d) => {
      const item = document.createElement("div");
      item.className = `det-pill${d.enabled ? "" : " disabled"}`;
      item.innerHTML = `<span><span class="swatch" style="display:inline-block;background:${d.color};margin-right:6px"></span>${d.category}</span><span>${d.confidence.toFixed(2)}</span>`;
      item.addEventListener("click", () => {
        toggleAutoDetection(d);
      });
      els.detList.appendChild(item);
    });
    state.manualBoxes.forEach((m) => {
      const item = document.createElement("div");
      item.className = `det-pill${m.enabled ? "" : " disabled"}`;
      item.innerHTML = `<span><span class="swatch" style="display:inline-block;background:${m.color};margin-right:6px"></span>manual #${m.manualId}</span>`;
      const del = document.createElement("button");
      del.className = "pill-del";
      del.title = "Remove manual mask";
      del.textContent = "×";
      del.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.manualBoxes = state.manualBoxes.filter((b) => b.manualId !== m.manualId);
        applyThresholdAndRender();
      });
      item.appendChild(del);
      item.addEventListener("click", () => {
        m.enabled = !m.enabled;
        render();
      });
      els.detList.appendChild(item);
    });
  }

  els.clearManualBtn.disabled = state.manualBoxes.length === 0;
  els.downloadBtn.disabled = false;
  els.copyBtn.disabled = false;
}

function toggleAutoDetection(d) {
  d.enabled = !d.enabled;
  const key = detKey(d);
  if (d.enabled) state.disabledKeys.delete(key);
  else state.disabledKeys.add(key);
  render();
}

function setSourceImage(img) {
  state.sourceImage = img;
  state.rawDetections = [];
  state.detections = [];
  state.manualBoxes = [];
  state.disabledKeys.clear();
  state.lastInferMs = null;
  if (!state.session) {
    els.perfBar.textContent = "Image loaded. Load a model to auto-detect, or drag on image to add manual masks.";
    render();
    return;
  }
  runInference();
}

function loadImageFile(file) {
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    setSourceImage(img);
    URL.revokeObjectURL(url);
  };
  img.src = url;
}

function loadImageUrl(url) {
  const img = new Image();
  img.onload = () => setSourceImage(img);
  img.onerror = () => {
    els.perfBar.textContent = `Failed to load sample image: ${url}`;
  };
  img.src = url;
}

function canvasPoint(e) {
  const rect = els.canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(els.canvas.width, ((e.clientX - rect.left) / rect.width) * els.canvas.width)),
    y: Math.max(0, Math.min(els.canvas.height, ((e.clientY - rect.top) / rect.height) * els.canvas.height)),
  };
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

document.querySelectorAll(".sample-btn").forEach((btn) => {
  btn.addEventListener("click", () => loadImageUrl(btn.dataset.sample));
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

// Canvas pointer interaction: click toggles existing box, drag adds a manual mask
els.canvas.addEventListener("pointerdown", (e) => {
  if (!state.sourceImage || e.button !== 0) return;
  els.canvas.setPointerCapture(e.pointerId);
  const pt = canvasPoint(e);
  state.drag = { x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y, moved: false };
});

els.canvas.addEventListener("pointermove", (e) => {
  if (!state.drag) return;
  const pt = canvasPoint(e);
  state.drag.x1 = pt.x;
  state.drag.y1 = pt.y;
  if (Math.hypot(pt.x - state.drag.x0, pt.y - state.drag.y0) >= 10) {
    state.drag.moved = true;
    render();
  }
});

els.canvas.addEventListener("pointerup", (e) => {
  if (!state.drag) return;
  const drag = state.drag;
  state.drag = null;
  if (els.canvas.hasPointerCapture(e.pointerId)) {
    els.canvas.releasePointerCapture(e.pointerId);
  }

  if (drag.moved) {
    const x1 = Math.round(Math.min(drag.x0, drag.x1));
    const y1 = Math.round(Math.min(drag.y0, drag.y1));
    const x2 = Math.round(Math.max(drag.x0, drag.x1));
    const y2 = Math.round(Math.max(drag.y0, drag.y1));
    if (x2 - x1 >= 8 && y2 - y1 >= 8) {
      state.manualBoxes.push({
        manual: true,
        manualId: state.nextManualId++,
        category: "manual",
        color: MANUAL_COLOR,
        confidence: 1.0,
        enabled: true,
        bbox: [x1, y1, x2, y2],
      });
    }
    applyThresholdAndRender();
    return;
  }

  // Click: toggle topmost matching region
  const pt = canvasPoint(e);
  const regions = getAllVisibleRegions().slice().reverse();
  for (const r of regions) {
    const [x1, y1, x2, y2] = r.bbox;
    if (pt.x >= x1 && pt.x <= x2 && pt.y >= y1 && pt.y <= y2) {
      if (r.manual) {
        r.enabled = !r.enabled;
        render();
      } else {
        toggleAutoDetection(r);
      }
      break;
    }
  }
});

els.clearManualBtn.addEventListener("click", () => {
  state.manualBoxes = [];
  applyThresholdAndRender();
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
els.confRange.addEventListener("input", (e) => {
  state.confThresh = Number(e.target.value);
  els.confVal.textContent = state.confThresh.toFixed(2);
  applyThresholdAndRender();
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

els.copyBtn.addEventListener("click", async () => {
  if (!navigator.clipboard || typeof ClipboardItem === "undefined") {
    els.perfBar.textContent = "Clipboard image copy requires a secure (HTTPS / localhost) browser context.";
    return;
  }
  render(false);
  try {
    const blob = await new Promise((resolve) => els.canvas.toBlob(resolve, "image/png"));
    await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
    const prev = els.copyBtn.textContent;
    els.copyBtn.textContent = "Copied!";
    setTimeout(() => {
      els.copyBtn.textContent = prev;
    }, 1500);
  } catch (err) {
    els.perfBar.textContent = `Copy failed: ${err.message}`;
  } finally {
    render(state.showBoxes);
  }
});

initCategoryToggles();

// Auto-load model from ?model=... or hosted demo-config.json (e.g. GitHub Pages)
(async function bootstrapModel() {
  const presetModel = new URLSearchParams(window.location.search).get("model");
  if (presetModel) {
    fetchModelWithProgress(presetModel, presetModel).catch((err) => {
      els.modelStatus.textContent = `Failed to load ${presetModel}: ${err.message}`;
    });
    return;
  }
  try {
    const resp = await fetch("./demo-config.json", { cache: "no-store" });
    if (!resp.ok) return;
    const cfg = await resp.json();
    if (cfg && cfg.defaultModel) {
      await fetchModelWithProgress(cfg.defaultModel, cfg.modelLabel || cfg.defaultModel);
    }
  } catch {
    // Ignore when opened via file:// or without config
  }
})();
