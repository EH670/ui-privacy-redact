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
  wmLevel: "none",
  wmReveal: "off",
  wmCacheKey: null,
  wmCacheCanvas: null,
  wmRevealCacheCanvas: null,
  wmWorker: null,
  wmWorkerDisabled: false,
  wmWorkerSeq: 0,
  wmWorkerPending: new Map(),
  renderSeq: 0,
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
  wmLevelSelect: document.getElementById("wmLevelSelect"),
  wmRevealSelect: document.getElementById("wmRevealSelect"),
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

// --- Hidden Watermark Defense (100% local Canvas 2D) ---

function makeOffscreen(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

function estimateHybridBackgroundData(srcCanvas, downscale = 6, radius = 3) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const sw = Math.max(8, Math.floor(w / downscale));
  const sh = Math.max(8, Math.floor(h / downscale));

  const small = makeOffscreen(sw, sh);
  const sctx = small.getContext("2d");
  sctx.imageSmoothingEnabled = false;
  sctx.drawImage(srcCanvas, 0, 0, sw, sh);
  const sdata = sctx.getImageData(0, 0, sw, sh);
  const src = sdata.data;
  const dst = new Uint8ClampedArray(src.length);

  const winCap = (radius * 2 + 1) * (radius * 2 + 1);
  const rs = new Uint8Array(winCap);
  const gs = new Uint8Array(winCap);
  const bs = new Uint8Array(winCap);

  for (let y = 0; y < sh; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(sh - 1, y + radius);
    for (let x = 0; x < sw; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(sw - 1, x + radius);
      let n = 0;
      for (let yy = y0; yy <= y1; yy++) {
        const rowOff = yy * sw;
        for (let xx = x0; xx <= x1; xx++) {
          const p = (rowOff + xx) << 2;
          rs[n] = src[p];
          gs[n] = src[p + 1];
          bs[n] = src[p + 2];
          n++;
        }
      }
      const rSub = rs.subarray(0, n).sort();
      const gSub = gs.subarray(0, n).sort();
      const bSub = bs.subarray(0, n).sort();
      const mid = n >> 1;
      const outP = (y * sw + x) << 2;
      dst[outP] = rSub[mid];
      dst[outP + 1] = gSub[mid];
      dst[outP + 2] = bSub[mid];
      dst[outP + 3] = 255;
    }
  }

  // Compute small-scale luminance gradient to distinguish smooth gradients from hard UI panel edges
  const sy = new Float32Array(sw * sh);
  for (let i = 0; i < sw * sh; i++) {
    const p = i << 2;
    sy[i] = 0.299 * dst[p] + 0.587 * dst[p + 1] + 0.114 * dst[p + 2];
  }
  const sgImg = new Uint8ClampedArray(sw * sh * 4);
  for (let y = 0; y < sh; y++) {
    const row = y * sw;
    for (let x = 0; x < sw; x++) {
      const cur = sy[row + x];
      let g = 0;
      if (x + 1 < sw) g = Math.max(g, Math.abs(cur - sy[row + x + 1]));
      if (x > 0) g = Math.max(g, Math.abs(cur - sy[row + x - 1]));
      if (y + 1 < sh) g = Math.max(g, Math.abs(cur - sy[row + sw + x]));
      if (y > 0) g = Math.max(g, Math.abs(cur - sy[row - sw + x]));
      const p = (row + x) << 2;
      const gv = Math.min(255, Math.round(g));
      sgImg[p] = gv;
      sgImg[p + 1] = gv;
      sgImg[p + 2] = gv;
      sgImg[p + 3] = 255;
    }
  }

  sctx.putImageData(new ImageData(dst, sw, sh), 0, 0);
  const upNear = makeOffscreen(w, h);
  const nctx = upNear.getContext("2d");
  nctx.imageSmoothingEnabled = false;
  nctx.drawImage(small, 0, 0, w, h);
  const bgNear = nctx.getImageData(0, 0, w, h).data;

  const upLin = makeOffscreen(w, h);
  const lctx = upLin.getContext("2d");
  lctx.imageSmoothingEnabled = true;
  lctx.imageSmoothingQuality = "medium";
  lctx.drawImage(small, 0, 0, w, h);
  const bgLin = lctx.getImageData(0, 0, w, h).data;

  const sgSmall = makeOffscreen(sw, sh);
  sgSmall.getContext("2d").putImageData(new ImageData(sgImg, sw, sh), 0, 0);
  const sgUpC = makeOffscreen(w, h);
  const gctx = sgUpC.getContext("2d");
  gctx.imageSmoothingEnabled = false;
  gctx.drawImage(sgSmall, 0, 0, w, h);
  const sgUp = gctx.getImageData(0, 0, w, h).data;

  return { bgNear, bgLin, sgUp };
}

function flattenLowOpacityAndLsbCanvas(
  srcCanvas,
  yHard,
  yDelta,
  cDelta,
  edgeThresh,
  lsbBits,
  medianRadius = 3,
  chromaOnly = false,
) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const out = makeOffscreen(w, h);
  const ctx = out.getContext("2d");
  ctx.drawImage(srcCanvas, 0, 0);
  const imgData = ctx.getImageData(0, 0, w, h);
  const px = imgData.data;
  const { bgNear, bgLin, sgUp } = estimateHybridBackgroundData(srcCanvas, 6, medianRadius);

  const lsbMask = ~((1 << lsbBits) - 1) & 0xff;
  const lsbSpan = 1 << lsbBits;
  const outPx = new Uint8ClampedArray(px.length);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = (row + x) << 2;
      const r = px[idx];
      const g = px[idx + 1];
      const b = px[idx + 2];

      const sg = sgUp[idx];
      const hardJump = sg > 14;
      const bgSrc = hardJump ? bgNear : bgLin;
      const br = bgSrc[idx];
      const bgG = bgSrc[idx + 1];
      const bb = bgSrc[idx + 2];

      const dr = r - br;
      const dg = g - bgG;
      const db = b - bb;
      const dy = Math.abs(0.299 * dr + 0.587 * dg + 0.114 * db);
      const dcb = Math.abs(-0.168736 * dr - 0.331264 * dg + 0.5 * db);
      const dcr = Math.abs(0.5 * dr - 0.418688 * dg - 0.081312 * db);
      const dc = dcb > dcr ? dcb : dcr;

      const texScale = hardJump ? 1.0 : Math.max(0.2, Math.min(1.0, 1.0 - Math.max(sg - 2.5, 0) / 4.0));
      const effYHard = yHard * texScale;
      const effYDelta = yDelta * texScale;

      let grad = 0;
      if (dc <= cDelta && dy > effYHard && dy <= effYDelta) {
        const y0 = 0.299 * r + 0.587 * g + 0.114 * b;
        if (x + 1 < w) {
          const rx = idx + 4;
          grad = Math.max(grad, Math.abs(y0 - (0.299 * px[rx] + 0.587 * px[rx + 1] + 0.114 * px[rx + 2])));
        }
        if (x > 0) {
          const lx = idx - 4;
          grad = Math.max(grad, Math.abs(y0 - (0.299 * px[lx] + 0.587 * px[lx + 1] + 0.114 * px[lx + 2])));
        }
        if (y + 1 < h) {
          const dyi = idx + (w << 2);
          grad = Math.max(grad, Math.abs(y0 - (0.299 * px[dyi] + 0.587 * px[dyi + 1] + 0.114 * px[dyi + 2])));
        }
        if (y > 0) {
          const uyi = idx - (w << 2);
          grad = Math.max(grad, Math.abs(y0 - (0.299 * px[uyi] + 0.587 * px[uyi + 1] + 0.114 * px[uyi + 2])));
        }
      }

      const isFlat = dc <= cDelta && (dy <= effYHard || (dy <= effYDelta && grad < edgeThresh));
      if (chromaOnly) {
        if (isFlat && (sg <= 2 || hardJump)) {
          const y0 = 0.299 * r + 0.587 * g + 0.114 * b;
          const bgCb = -0.168736 * br - 0.331264 * bgG + 0.5 * bb;
          const bgCr = 0.5 * br - 0.418688 * bgG - 0.081312 * bb;
          outPx[idx] = Math.round(y0 + 1.402 * bgCr);
          outPx[idx + 1] = Math.round(y0 - 0.344136 * bgCb - 0.714136 * bgCr);
          outPx[idx + 2] = Math.round(y0 + 1.772 * bgCb);
        } else {
          outPx[idx] = r;
          outPx[idx + 1] = g;
          outPx[idx + 2] = b;
        }
      } else if (isFlat) {
        if (sg > 0 && !hardJump) {
          // Sub-pixel dither on smooth gradients prevents 8-bit banding and keeps natural LSB parity
          outPx[idx] = Math.round(br + (Math.random() - 0.5));
          outPx[idx + 1] = Math.round(bgG + (Math.random() - 0.5));
          outPx[idx + 2] = Math.round(bb + (Math.random() - 0.5));
        } else {
          outPx[idx] = br;
          outPx[idx + 1] = bgG;
          outPx[idx + 2] = bb;
        }
      } else if (lsbBits > 0) {
        outPx[idx] = (r & lsbMask) | ((Math.random() * lsbSpan) | 0);
        outPx[idx + 1] = (g & lsbMask) | ((Math.random() * lsbSpan) | 0);
        outPx[idx + 2] = (b & lsbMask) | ((Math.random() * lsbSpan) | 0);
      } else {
        outPx[idx] = r;
        outPx[idx + 1] = g;
        outPx[idx + 2] = b;
      }
      outPx[idx + 3] = 255;
    }
  }

  ctx.putImageData(new ImageData(outPx, w, h), 0, 0);
  return out;
}

function applySmoothDaylightDriftCanvas(srcCanvas, rampAmp, broadAmp) {
  if (rampAmp <= 0 && broadAmp <= 0) return srcCanvas;
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  if (w < 32 || h < 32) return srcCanvas;
  const src = srcCanvas.getContext("2d").getImageData(0, 0, w, h).data;
  const dst = new Uint8ClampedArray(src.length);

  const theta = Math.random() * Math.PI * 2;
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);

  const wx = Math.max(420, w * 0.55) + Math.random() * (Math.max(680, w * 0.95) - Math.max(420, w * 0.55));
  const hy = Math.max(360, h * 0.55) + Math.random() * (Math.max(600, h * 0.95) - Math.max(360, h * 0.55));
  const p0 = Math.random() * Math.PI * 2;
  const p1 = Math.random() * Math.PI * 2;
  const p2 = Math.random() * Math.PI * 2;
  const kx = (2 * Math.PI) / wx;
  const ky = (2 * Math.PI) / hy;
  const kx2 = (2 * Math.PI) / (wx * 0.72);
  const ky2 = (2 * Math.PI) / (hy * 0.72);
  const invW = w > 1 ? 2 / (w - 1) : 0;
  const invH = h > 1 ? 2 / (h - 1) : 0;

  for (let y = 0; y < h; y++) {
    const yn = y * invH - 1;
    const cy1 = Math.cos(ky * y + p1);
    const y2 = ky2 * y;
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const xn = x * invW - 1;
      const ramp = rampAmp > 0 ? (rampAmp * (xn * cosT + yn * sinT)) / 1.15 : 0;
      const broad =
        broadAmp > 0
          ? broadAmp * (0.6 * Math.sin(kx * x + p0) * cy1 + 0.4 * Math.cos(kx2 * x + y2 + p2))
          : 0;
      const i = (rowOff + x) << 2;
      const yVal = 0.299 * src[i] + 0.587 * src[i + 1] + 0.114 * src[i + 2];
      const taper = Math.max(0, Math.min(1, Math.min(yVal / 10, (255 - yVal) / 14)));
      const d = Math.round((ramp + broad) * taper);
      dst[i] = src[i] + d;
      dst[i + 1] = src[i + 1] + d;
      dst[i + 2] = src[i + 2] + d;
      dst[i + 3] = 255;
    }
  }
  const out = makeOffscreen(w, h);
  out.getContext("2d").putImageData(new ImageData(dst, w, h), 0, 0);
  return out;
}

function applyLightUnsharpCanvas(srcCanvas, amount = 0.35, threshold = 8) {
  if (amount <= 0) return srcCanvas;
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  if (w < 8 || h < 8) return srcCanvas;
  const src = srcCanvas.getContext("2d").getImageData(0, 0, w, h).data;
  const dst = new Uint8ClampedArray(src);
  const stride = w << 2;
  for (let y = 1; y < h - 1; y++) {
    const row = y * stride;
    for (let x = 1; x < w - 1; x++) {
      const i = row + (x << 2);
      for (let c = 0; c < 3; c++) {
        const cur = src[i + c];
        const avg = (src[i - 4 + c] + src[i + 4 + c] + src[i - stride + c] + src[i + stride + c]) * 0.25;
        const diff = cur - avg;
        if (Math.abs(diff) >= threshold) {
          dst[i + c] = Math.round(cur + diff * amount);
        }
      }
    }
  }
  const out = makeOffscreen(w, h);
  out.getContext("2d").putImageData(new ImageData(dst, w, h), 0, 0);
  return out;
}

function desyncCropAndScaleCanvas(srcCanvas, cropLo, cropHi, scaleLo, scaleHi, maxAspectDelta = 0.002, unsharpAmt = 0) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  let cl = 0, ct = 0, cr = 0, cb = 0;
  if (cropHi > 0 && w > cropHi * 4 + 64 && h > cropHi * 4 + 64) {
    const randInt = (a, b) => a + Math.floor(Math.random() * (b - a + 1));
    ct = randInt(cropLo, cropHi);
    cb = randInt(cropLo, cropHi);
    const ar = w / h;
    const targetH = Math.round((ct + cb) * ar);
    const minH = Math.max(2 * cropLo, Math.min(targetH, 2 * cropHi + 4));
    const maxH = Math.max(minH, Math.min(Math.round(cropHi * 2 * Math.max(1, ar)), Math.floor(w / 20)));
    const totH = Math.max(minH, Math.min(targetH, maxH));
    const clLo = Math.max(cropLo, totH - Math.max(cropHi, totH - cropLo));
    const clHi = Math.max(clLo, Math.min(totH - cropLo, Math.max(cropHi, totH - cropLo)));
    cl = randInt(clLo, clHi);
    cr = Math.max(cropLo, totH - cl);
    if (cl === cr && cr + 1 < w - cl - 32) cr += 1;
  }
  const cw = w - cl - cr;
  const ch = h - ct - cb;
  const s = scaleLo + Math.random() * (scaleHi - scaleLo);
  let ds = 0;
  if (maxAspectDelta > 0) {
    const sign = Math.random() > 0.5 ? 1 : -1;
    ds = (maxAspectDelta * 0.4 + Math.random() * maxAspectDelta * 0.6) * sign;
  }
  const nw = Math.max(32, Math.round(cw * s));
  const nh = Math.max(32, Math.round(ch * s * (1 + ds)));
  const out = makeOffscreen(nw, nh);
  const ctx = out.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(srcCanvas, cl, ct, cw, ch, 0, 0, nw, nh);
  return unsharpAmt > 0 ? applyLightUnsharpCanvas(out, unsharpAmt, 8) : out;
}

async function jpegChromaRoundtripCanvas(srcCanvas, quality) {
  const blob = await new Promise((resolve) => srcCanvas.toBlob(resolve, "image/jpeg", quality));
  if (!blob) return srcCanvas;
  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = reject;
      el.src = url;
    });
    const out = makeOffscreen(srcCanvas.width, srcCanvas.height);
    out.getContext("2d").drawImage(img, 0, 0);
    return out;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function getWatermarkWorker() {
  if (state.wmWorkerDisabled || typeof Worker === "undefined") return null;
  if (state.wmWorker) return state.wmWorker;
  try {
    const worker = new Worker("./wm-worker.js");
    worker.onmessage = (e) => {
      const { id, ok, buffer, width, height, error } = e.data;
      const pending = state.wmWorkerPending.get(id);
      if (!pending) return;
      state.wmWorkerPending.delete(id);
      if (ok) pending.resolve({ buffer, width, height });
      else pending.reject(new Error(error || "Worker watermark failure"));
    };
    worker.onerror = (err) => {
      state.wmWorkerDisabled = true;
      state.wmWorker = null;
      for (const [, p] of state.wmWorkerPending) {
        p.reject(new Error(err?.message || "Worker load failed"));
      }
      state.wmWorkerPending.clear();
    };
    state.wmWorker = worker;
    return worker;
  } catch {
    state.wmWorkerDisabled = true;
    return null;
  }
}

async function runWatermarkWorkerOp(srcCanvas, payload) {
  const worker = getWatermarkWorker();
  if (!worker) return null;
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const imgData = srcCanvas.getContext("2d").getImageData(0, 0, w, h);
  const buf = imgData.data.buffer;
  const id = ++state.wmWorkerSeq;
  try {
    const res = await new Promise((resolve, reject) => {
      state.wmWorkerPending.set(id, { resolve, reject });
      worker.postMessage({ id, buffer: buf, width: w, height: h, ...payload }, [buf]);
    });
    const out = makeOffscreen(res.width, res.height);
    out.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(res.buffer), res.width, res.height), 0, 0);
    return out;
  } catch {
    return null;
  }
}

async function applyWatermarkStripPipelineInline(srcCanvas, level, preserveSize = false) {
  if (level === "none") return srcCanvas;
  if (level === "light") {
    return flattenLowOpacityAndLsbCanvas(srcCanvas, 5, 6, 14, 18, 1, 3, false);
  }
  if (level === "medium") {
    let cur = flattenLowOpacityAndLsbCanvas(srcCanvas, 6, 8, 18, 20, 2, 3, false);
    cur = applySmoothDaylightDriftCanvas(cur, 4.8, 3.0);
    if (!preserveSize) cur = desyncCropAndScaleCanvas(cur, 2, 5, 0.978, 0.990, 0.002, 0.25);
    cur = await jpegChromaRoundtripCanvas(cur, 0.88);
    return flattenLowOpacityAndLsbCanvas(cur, 5, 6, 16, 18, 0, 3, true);
  }
  // strong (zero wavy line distortion, aspect-locked)
  let cur = flattenLowOpacityAndLsbCanvas(srcCanvas, 7, 9, 22, 20, 2, 3, false);
  cur = applySmoothDaylightDriftCanvas(cur, 6.0, 3.8);
  if (!preserveSize) cur = desyncCropAndScaleCanvas(cur, 3, 7, 0.970, 0.986, 0.0022, 0.35);
  cur = await jpegChromaRoundtripCanvas(cur, 0.84);
  return flattenLowOpacityAndLsbCanvas(cur, 6, 7, 20, 18, 0, 3, true);
}

async function applyWatermarkStripPipeline(srcCanvas, level, preserveSize = false) {
  if (level === "none") return srcCanvas;
  const workerOut = await runWatermarkWorkerOp(srcCanvas, { op: "strip", level, preserveSize });
  if (workerOut) return workerOut;
  return applyWatermarkStripPipelineInline(srcCanvas, level, preserveSize);
}

function buildRevealCanvasInline(srcCanvas, mode) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const px = srcCanvas.getContext("2d").getImageData(0, 0, w, h).data;
  const dst = new Uint8ClampedArray(px.length);

  if (mode === "bitplane") {
    for (let i = 0; i < px.length; i += 4) {
      dst[i] = (px[i] & 3) * 85;
      dst[i + 1] = (px[i + 1] & 3) * 85;
      dst[i + 2] = (px[i + 2] & 3) * 85;
      dst[i + 3] = 255;
    }
  } else {
    const { bgNear, bgLin, sgUp } = estimateHybridBackgroundData(srcCanvas, 6, 3);
    for (let i = 0; i < px.length; i += 4) {
      const bg = sgUp[i] > 14 ? bgNear : bgLin;
      dst[i] = Math.max(0, Math.min(255, Math.round(128 + (px[i] - bg[i]) * 24)));
      dst[i + 1] = Math.max(0, Math.min(255, Math.round(128 + (px[i + 1] - bg[i + 1]) * 24)));
      dst[i + 2] = Math.max(0, Math.min(255, Math.round(128 + (px[i + 2] - bg[i + 2]) * 24)));
      dst[i + 3] = 255;
    }
  }
  const out = makeOffscreen(w, h);
  out.getContext("2d").putImageData(new ImageData(dst, w, h), 0, 0);
  return out;
}

async function buildRevealCanvas(srcCanvas, mode) {
  const workerOut = await runWatermarkWorkerOp(srcCanvas, { op: "reveal", mode });
  if (workerOut) return workerOut;
  return buildRevealCanvasInline(srcCanvas, mode);
}

function buildRedactedBaseCanvas(baseSource) {
  const w = baseSource.naturalWidth || baseSource.width;
  const h = baseSource.naturalHeight || baseSource.height;
  const off = makeOffscreen(w, h);
  const ctx = off.getContext("2d");
  ctx.drawImage(baseSource, 0, 0, w, h);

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
      const tmp = makeOffscreen(sw, sh);
      tmp.getContext("2d").drawImage(baseSource, x1, y1, rw, rh, 0, 0, sw, sh);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(tmp, 0, 0, sw, sh, x1, y1, rw, rh);
      ctx.imageSmoothingEnabled = true;
    } else {
      ctx.filter = `blur(${state.strength}px)`;
      ctx.drawImage(baseSource, 0, 0, w, h);
    }
    ctx.restore();
  }
  return off;
}

function invalidateWatermarkCache() {
  state.wmCacheKey = null;
  state.wmCacheCanvas = null;
  state.wmRevealCacheCanvas = null;
}

async function ensurePreviewBaseCanvas() {
  const img = state.sourceImage;
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  if (state.wmLevel === "none") return img;

  const key = `${w}x${h}:${state.wmLevel}`;
  if (state.wmCacheKey === key && state.wmCacheCanvas) return state.wmCacheCanvas;

  const src = makeOffscreen(w, h);
  src.getContext("2d").drawImage(img, 0, 0, w, h);
  const t0 = performance.now();
  const cleaned = await applyWatermarkStripPipeline(src, state.wmLevel, true);
  const wmMs = (performance.now() - t0).toFixed(0);
  state.wmCacheKey = key;
  state.wmCacheCanvas = cleaned;
  state.wmRevealCacheCanvas = null;
  if (els.perfBar && state.sourceImage === img) {
    const modeTag = state.wmWorker && !state.wmWorkerDisabled ? "Worker" : "Main";
    els.perfBar.textContent = `Watermark strip (${state.wmLevel}, ${modeTag}): ${wmMs} ms · ${w}×${h}`;
  }
  return cleaned;
}

function paintCanvasFinal(displayCanvas, includeOutlines) {
  const w = displayCanvas.width;
  const h = displayCanvas.height;
  els.canvas.width = w;
  els.canvas.height = h;
  els.canvas.style.display = "block";
  els.placeholder.style.display = "none";
  els.dropzone.classList.add("has-image");

  const ctx = els.canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(displayCanvas, 0, 0, w, h);

  const visible = getAllVisibleRegions();
  if (includeOutlines && state.wmReveal === "off") {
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
  if (includeOutlines && state.wmReveal === "off" && state.drag && state.drag.moved) {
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

function render(includeOutlines = state.showBoxes) {
  if (!state.sourceImage) return;
  const seq = ++state.renderSeq;

  // Fast synchronous path when watermark stripping & reveal are both off
  if (state.wmLevel === "none" && state.wmReveal === "off") {
    const redacted = buildRedactedBaseCanvas(state.sourceImage);
    paintCanvasFinal(redacted, includeOutlines);
    return;
  }

  // Fast cached paint while actively dragging a manual box (keeps 60fps even on 4K)
  if (state.drag && state.drag.moved) {
    const baseSrc = state.wmLevel === "none" ? state.sourceImage : (state.wmCacheCanvas || state.sourceImage);
    const display = state.wmReveal !== "off" && state.wmRevealCacheCanvas
      ? state.wmRevealCacheCanvas
      : buildRedactedBaseCanvas(baseSrc);
    paintCanvasFinal(display, includeOutlines);
    return;
  }

  ensurePreviewBaseCanvas().then(async (baseSource) => {
    if (seq !== state.renderSeq || !state.sourceImage) return;
    let display = buildRedactedBaseCanvas(baseSource);
    if (state.wmReveal !== "off") {
      display = await buildRevealCanvas(display, state.wmReveal);
      if (seq !== state.renderSeq || !state.sourceImage) return;
      state.wmRevealCacheCanvas = display;
    } else {
      state.wmRevealCacheCanvas = null;
    }
    paintCanvasFinal(display, includeOutlines);
  });
}

async function buildExportCanvas() {
  const redacted = buildRedactedBaseCanvas(state.sourceImage);
  if (state.wmLevel === "none") return redacted;
  return await applyWatermarkStripPipeline(redacted, state.wmLevel, false);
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
  invalidateWatermarkCache();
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
els.wmLevelSelect.addEventListener("change", (e) => {
  state.wmLevel = e.target.value;
  invalidateWatermarkCache();
  render();
});
els.wmRevealSelect.addEventListener("change", (e) => {
  state.wmReveal = e.target.value;
  render();
});

els.downloadBtn.addEventListener("click", async () => {
  if (!state.sourceImage) return;
  const outCanvas = await buildExportCanvas();
  const a = document.createElement("a");
  a.download = "redacted.png";
  a.href = outCanvas.toDataURL("image/png");
  a.click();
});

els.copyBtn.addEventListener("click", async () => {
  if (!state.sourceImage) return;
  if (!navigator.clipboard || typeof ClipboardItem === "undefined") {
    els.perfBar.textContent = "Clipboard image copy requires a secure (HTTPS / localhost) browser context.";
    return;
  }
  try {
    const outCanvas = await buildExportCanvas();
    const blob = await new Promise((resolve) => outCanvas.toBlob(resolve, "image/png"));
    await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
    const prev = els.copyBtn.textContent;
    els.copyBtn.textContent = "Copied!";
    setTimeout(() => {
      els.copyBtn.textContent = prev;
    }, 1500);
  } catch (err) {
    els.perfBar.textContent = `Copy failed: ${err.message}`;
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
