/* Dedicated Web Worker for non-blocking 4K hidden-watermark stripping & reveal.
 * Zero full-resolution intermediate background allocations: downsamples to ~1/6 res
 * and evaluates hybrid NEAREST (hard UI edges) / BILINEAR (smooth gradients) inline.
 */

function computeSmallMedianAndGrad(px, w, h, downscale, radius) {
  const sw = Math.max(8, Math.floor(w / downscale));
  const sh = Math.max(8, Math.floor(h / downscale));
  const sLen = sw * sh;
  const sR = new Uint8Array(sLen);
  const sG = new Uint8Array(sLen);
  const sB = new Uint8Array(sLen);

  // Nearest-neighbor subsampling avoids bleeding crisp 1px UI text into background estimate
  for (let y = 0; y < sh; y++) {
    const sy = Math.min(h - 1, Math.floor((y + 0.5) * (h / sh)));
    const sRow = sy * w;
    const dRow = y * sw;
    for (let x = 0; x < sw; x++) {
      const sx = Math.min(w - 1, Math.floor((x + 0.5) * (w / sw)));
      const p = (sRow + sx) << 2;
      const di = dRow + x;
      sR[di] = px[p];
      sG[di] = px[p + 1];
      sB[di] = px[p + 2];
    }
  }

  const mR = new Uint8Array(sLen);
  const mG = new Uint8Array(sLen);
  const mB = new Uint8Array(sLen);
  const winCap = (radius * 2 + 1) * (radius * 2 + 1);
  const rs = new Uint8Array(winCap);
  const gs = new Uint8Array(winCap);
  const bs = new Uint8Array(winCap);

  for (let y = 0; y < sh; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(sh - 1, y + radius);
    const dRow = y * sw;
    for (let x = 0; x < sw; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(sw - 1, x + radius);
      let n = 0;
      for (let yy = y0; yy <= y1; yy++) {
        const rOff = yy * sw;
        for (let xx = x0; xx <= x1; xx++) {
          const i = rOff + xx;
          rs[n] = sR[i];
          gs[n] = sG[i];
          bs[n] = sB[i];
          n++;
        }
      }
      const rSub = rs.subarray(0, n).sort();
      const gSub = gs.subarray(0, n).sort();
      const bSub = bs.subarray(0, n).sort();
      const mid = n >> 1;
      const di = dRow + x;
      mR[di] = rSub[mid];
      mG[di] = gSub[mid];
      mB[di] = bSub[mid];
    }
  }

  const syLuma = new Float32Array(sLen);
  for (let i = 0; i < sLen; i++) {
    syLuma[i] = 0.299 * mR[i] + 0.587 * mG[i] + 0.114 * mB[i];
  }
  const sg = new Uint8Array(sLen);
  for (let y = 0; y < sh; y++) {
    const row = y * sw;
    for (let x = 0; x < sw; x++) {
      const cur = syLuma[row + x];
      let g = 0;
      if (x + 1 < sw) g = Math.max(g, Math.abs(cur - syLuma[row + x + 1]));
      if (x > 0) g = Math.max(g, Math.abs(cur - syLuma[row + x - 1]));
      if (y + 1 < sh) g = Math.max(g, Math.abs(cur - syLuma[row + sw + x]));
      if (y > 0) g = Math.max(g, Math.abs(cur - syLuma[row - sw + x]));
      sg[row + x] = Math.min(255, Math.round(g));
    }
  }

  return { sw, sh, mR, mG, mB, sg };
}

function flattenYcbcrAndLsbPixels(px, w, h, yHard, yDelta, cDelta, edgeThresh, lsbBits, medianRadius, chromaOnly) {
  const { sw, sh, mR, mG, mB, sg } = computeSmallMedianAndGrad(px, w, h, 6, medianRadius);
  const outPx = new Uint8ClampedArray(px.length);
  const lsbMask = ~((1 << lsbBits) - 1) & 0xff;
  const lsbSpan = 1 << lsbBits;

  const scaleX = sw / w;
  const scaleY = sh / h;

  for (let y = 0; y < h; y++) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const ny = Math.max(0, Math.min(sh - 1, Math.floor((y + 0.5) * scaleY)));
    const y0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = Math.max(0, Math.min(1, fy - y0));
    const nRow = ny * sw;
    const r0 = y0 * sw;
    const r1 = y1 * sw;
    const row = y * w;

    for (let x = 0; x < w; x++) {
      const idx = (row + x) << 2;
      const r = px[idx];
      const g = px[idx + 1];
      const b = px[idx + 2];

      const nx = Math.max(0, Math.min(sw - 1, Math.floor((x + 0.5) * scaleX)));
      const sgVal = sg[nRow + nx];
      const hardJump = sgVal > 14;

      let br, bgG, bb;
      if (hardJump) {
        const ni = nRow + nx;
        br = mR[ni];
        bgG = mG[ni];
        bb = mB[ni];
      } else {
        const fx = (x + 0.5) * scaleX - 0.5;
        const x0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
        const x1 = Math.min(sw - 1, x0 + 1);
        const wx = Math.max(0, Math.min(1, fx - x0));
        const i00 = r0 + x0;
        const i10 = r0 + x1;
        const i01 = r1 + x0;
        const i11 = r1 + x1;
        const w00 = (1 - wx) * (1 - wy);
        const w10 = wx * (1 - wy);
        const w01 = (1 - wx) * wy;
        const w11 = wx * wy;
        br = mR[i00] * w00 + mR[i10] * w10 + mR[i01] * w01 + mR[i11] * w11;
        bgG = mG[i00] * w00 + mG[i10] * w10 + mG[i01] * w01 + mG[i11] * w11;
        bb = mB[i00] * w00 + mB[i10] * w10 + mB[i01] * w01 + mB[i11] * w11;
      }

      const dr = r - br;
      const dg = g - bgG;
      const db = b - bb;
      const dy = Math.abs(0.299 * dr + 0.587 * dg + 0.114 * db);
      const dcb = Math.abs(-0.168736 * dr - 0.331264 * dg + 0.5 * db);
      const dcr = Math.abs(0.5 * dr - 0.418688 * dg - 0.081312 * db);
      const dc = dcb > dcr ? dcb : dcr;

      const texScale = hardJump ? 1.0 : Math.max(0.2, Math.min(1.0, 1.0 - Math.max(sgVal - 2.5, 0) / 4.0));
      const effYHard = yHard * texScale;
      const effYDelta = yDelta * texScale;

      let grad = 0;
      if (dc <= cDelta && dy > effYHard && dy <= effYDelta) {
        const y0L = 0.299 * r + 0.587 * g + 0.114 * b;
        if (x + 1 < w) {
          const rx = idx + 4;
          grad = Math.max(grad, Math.abs(y0L - (0.299 * px[rx] + 0.587 * px[rx + 1] + 0.114 * px[rx + 2])));
        }
        if (x > 0) {
          const lx = idx - 4;
          grad = Math.max(grad, Math.abs(y0L - (0.299 * px[lx] + 0.587 * px[lx + 1] + 0.114 * px[lx + 2])));
        }
        if (y + 1 < h) {
          const dyi = idx + (w << 2);
          grad = Math.max(grad, Math.abs(y0L - (0.299 * px[dyi] + 0.587 * px[dyi + 1] + 0.114 * px[dyi + 2])));
        }
        if (y > 0) {
          const uyi = idx - (w << 2);
          grad = Math.max(grad, Math.abs(y0L - (0.299 * px[uyi] + 0.587 * px[uyi + 1] + 0.114 * px[uyi + 2])));
        }
      }

      const isFlat = dc <= cDelta && (dy <= effYHard || (dy <= effYDelta && grad < edgeThresh));
      if (chromaOnly) {
        if (isFlat && (sgVal <= 2 || hardJump)) {
          const y0L = 0.299 * r + 0.587 * g + 0.114 * b;
          const bgCb = -0.168736 * br - 0.331264 * bgG + 0.5 * bb;
          const bgCr = 0.5 * br - 0.418688 * bgG - 0.081312 * bb;
          outPx[idx] = Math.round(y0L + 1.402 * bgCr);
          outPx[idx + 1] = Math.round(y0L - 0.344136 * bgCb - 0.714136 * bgCr);
          outPx[idx + 2] = Math.round(y0L + 1.772 * bgCb);
        } else {
          outPx[idx] = r;
          outPx[idx + 1] = g;
          outPx[idx + 2] = b;
        }
      } else if (isFlat) {
        if (sgVal > 0 && !hardJump) {
          outPx[idx] = Math.round(br + (Math.random() - 0.5));
          outPx[idx + 1] = Math.round(bgG + (Math.random() - 0.5));
          outPx[idx + 2] = Math.round(bb + (Math.random() - 0.5));
        } else {
          outPx[idx] = Math.round(br);
          outPx[idx + 1] = Math.round(bgG);
          outPx[idx + 2] = Math.round(bb);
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
  return outPx;
}

function applySmoothDaylightDriftPixels(src, w, h, rampAmp, broadAmp) {
  if ((rampAmp <= 0 && broadAmp <= 0) || w < 32 || h < 32) return src;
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
  return dst;
}

function applyLightUnsharpPixels(src, w, h, amount, threshold) {
  if (amount <= 0 || w < 8 || h < 8) return src;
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
  return dst;
}

async function desyncAndJpegOffscreen(px, w, h, cropLo, cropHi, scaleLo, scaleHi, maxAspectDelta, unsharpAmt, jpegQuality, preserveSize) {
  const srcCanvas = new OffscreenCanvas(w, h);
  srcCanvas.getContext("2d").putImageData(new ImageData(px, w, h), 0, 0);

  let curCanvas = srcCanvas;
  let nw = w;
  let nh = h;
  if (!preserveSize) {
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
    nw = Math.max(32, Math.round(cw * s));
    nh = Math.max(32, Math.round(ch * s * (1 + ds)));
    const scaled = new OffscreenCanvas(nw, nh);
    const sctx = scaled.getContext("2d");
    sctx.imageSmoothingEnabled = true;
    sctx.imageSmoothingQuality = "high";
    sctx.drawImage(srcCanvas, cl, ct, cw, ch, 0, 0, nw, nh);
    if (unsharpAmt > 0) {
      const spx = sctx.getImageData(0, 0, nw, nh).data;
      const sharp = applyLightUnsharpPixels(spx, nw, nh, unsharpAmt, 8);
      sctx.putImageData(new ImageData(sharp, nw, nh), 0, 0);
    }
    curCanvas = scaled;
  }

  const blob = await curCanvas.convertToBlob({ type: "image/jpeg", quality: jpegQuality });
  const bmp = await createImageBitmap(blob);
  const dec = new OffscreenCanvas(nw, nh);
  const dctx = dec.getContext("2d");
  dctx.drawImage(bmp, 0, 0);
  bmp.close();
  return { px: dctx.getImageData(0, 0, nw, nh).data, w: nw, h: nh };
}

function buildRevealPixels(px, w, h, mode) {
  const dst = new Uint8ClampedArray(px.length);
  if (mode === "bitplane") {
    for (let i = 0; i < px.length; i += 4) {
      dst[i] = (px[i] & 3) * 85;
      dst[i + 1] = (px[i + 1] & 3) * 85;
      dst[i + 2] = (px[i + 2] & 3) * 85;
      dst[i + 3] = 255;
    }
    return dst;
  }
  const { sw, sh, mR, mG, mB, sg } = computeSmallMedianAndGrad(px, w, h, 6, 3);
  const scaleX = sw / w;
  const scaleY = sh / h;
  for (let y = 0; y < h; y++) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const ny = Math.max(0, Math.min(sh - 1, Math.floor((y + 0.5) * scaleY)));
    const y0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = Math.max(0, Math.min(1, fy - y0));
    const nRow = ny * sw;
    const r0 = y0 * sw;
    const r1 = y1 * sw;
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = (row + x) << 2;
      const nx = Math.max(0, Math.min(sw - 1, Math.floor((x + 0.5) * scaleX)));
      let br, bgG, bb;
      if (sg[nRow + nx] > 14) {
        const ni = nRow + nx;
        br = mR[ni];
        bgG = mG[ni];
        bb = mB[ni];
      } else {
        const fx = (x + 0.5) * scaleX - 0.5;
        const x0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
        const x1 = Math.min(sw - 1, x0 + 1);
        const wx = Math.max(0, Math.min(1, fx - x0));
        const i00 = r0 + x0;
        const i10 = r0 + x1;
        const i01 = r1 + x0;
        const i11 = r1 + x1;
        const w00 = (1 - wx) * (1 - wy);
        const w10 = wx * (1 - wy);
        const w01 = (1 - wx) * wy;
        const w11 = wx * wy;
        br = mR[i00] * w00 + mR[i10] * w10 + mR[i01] * w01 + mR[i11] * w11;
        bgG = mG[i00] * w00 + mG[i10] * w10 + mG[i01] * w01 + mG[i11] * w11;
        bb = mB[i00] * w00 + mB[i10] * w10 + mB[i01] * w01 + mB[i11] * w11;
      }
      dst[idx] = Math.max(0, Math.min(255, Math.round(128 + (px[idx] - br) * 24)));
      dst[idx + 1] = Math.max(0, Math.min(255, Math.round(128 + (px[idx + 1] - bgG) * 24)));
      dst[idx + 2] = Math.max(0, Math.min(255, Math.round(128 + (px[idx + 2] - bb) * 24)));
      dst[idx + 3] = 255;
    }
  }
  return dst;
}

self.onmessage = async (e) => {
  const { id, op, buffer, width, height, level, preserveSize, mode } = e.data;
  try {
    const px = new Uint8ClampedArray(buffer);
    if (op === "reveal") {
      const out = buildRevealPixels(px, width, height, mode);
      self.postMessage({ id, ok: true, buffer: out.buffer, width, height }, [out.buffer]);
      return;
    }

    if (op === "strip") {
      if (level === "none") {
        self.postMessage({ id, ok: true, buffer: px.buffer, width, height }, [px.buffer]);
        return;
      }
      if (level === "light") {
        const out = flattenYcbcrAndLsbPixels(px, width, height, 5, 6, 14, 18, 1, 3, false);
        self.postMessage({ id, ok: true, buffer: out.buffer, width, height }, [out.buffer]);
        return;
      }
      if (typeof OffscreenCanvas === "undefined" || typeof createImageBitmap === "undefined") {
        throw new Error("OffscreenCanvas unavailable in worker");
      }
      if (level === "medium") {
        let cur = flattenYcbcrAndLsbPixels(px, width, height, 6, 8, 18, 20, 2, 3, false);
        cur = applySmoothDaylightDriftPixels(cur, width, height, 4.8, 3.0);
        const rt = await desyncAndJpegOffscreen(cur, width, height, 2, 5, 0.978, 0.990, 0.002, 0.25, 0.88, preserveSize);
        const out = flattenYcbcrAndLsbPixels(rt.px, rt.w, rt.h, 5, 6, 16, 18, 0, 3, true);
        self.postMessage({ id, ok: true, buffer: out.buffer, width: rt.w, height: rt.h }, [out.buffer]);
        return;
      }
      // strong
      let cur = flattenYcbcrAndLsbPixels(px, width, height, 7, 9, 22, 20, 2, 3, false);
      cur = applySmoothDaylightDriftPixels(cur, width, height, 6.0, 3.8);
      const rt = await desyncAndJpegOffscreen(cur, width, height, 3, 7, 0.970, 0.986, 0.0022, 0.35, 0.84, preserveSize);
      const out = flattenYcbcrAndLsbPixels(rt.px, rt.w, rt.h, 6, 7, 20, 18, 0, 3, true);
      self.postMessage({ id, ok: true, buffer: out.buffer, width: rt.w, height: rt.h }, [out.buffer]);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.message || String(err) });
  }
};
