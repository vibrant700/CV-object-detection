// 浏览器本地 Viola-Jones 级联检测 Web Worker（零后端，纯前端离线推理）
// 与 src/cpp/vj_scan.cpp 和 src/detect.py 保持一致的多尺度金字塔与群组 NMS 逻辑。

let model = null;
let detectorCfg = null;
let roiState = { boxes: [], width: 0, height: 0, framesSinceFull: 0, lastTime: 0 };

function loadModelData(data) {
  const weakCount = data.weak_count;
  const counts = Int32Array.from(data.counts);
  const rectStarts = new Int32Array(weakCount);
  let cursor = 0;
  for (let k = 0; k < weakCount; k++) {
    rectStarts[k] = cursor;
    cursor += counts[k];
  }
  model = {
    baseSize: data.base_size,
    stageCount: data.stage_count,
    weakCount,
    offsets: Int32Array.from(data.offsets),
    stageThr: Float64Array.from(data.stage_thresholds),
    counts,
    rectStarts,
    rects: Int32Array.from(data.rects),
    signs: Int32Array.from(data.signs),
    pol: Int32Array.from(data.polarities),
    thr: Float32Array.from(data.thresholds),
    alpha: Float32Array.from(data.alphas),
    totalRects: cursor,
  };
}

function rgbaToGray(rgba, width, height) {
  const n = width * height;
  const gray = new Uint8Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    // ITU-R BT.601，与 PIL Image.convert("L") / OpenCV 一致
    gray[i] = (rgba[j] * 299 + rgba[j + 1] * 587 + rgba[j + 2] * 114 + 500) / 1000 | 0;
  }
  return gray;
}

function resizeGrayBilinear(src, srcW, srcH, dstW, dstH) {
  if (srcW === dstW && srcH === dstH) return src;
  const dst = new Uint8Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;

  const x0Arr = new Int32Array(dstW);
  const x1Arr = new Int32Array(dstW);
  const fxArr = new Float32Array(dstW);
  for (let x = 0; x < dstW; x++) {
    const sx = (x + 0.5) * scaleX - 0.5;
    const clamped = sx < 0 ? 0 : sx > srcW - 1 ? srcW - 1 : sx;
    const x0 = clamped | 0;
    x0Arr[x] = x0;
    x1Arr[x] = x0 + 1 < srcW ? x0 + 1 : x0;
    fxArr[x] = clamped - x0;
  }

  for (let y = 0; y < dstH; y++) {
    const sy = (y + 0.5) * scaleY - 0.5;
    const clampedY = sy < 0 ? 0 : sy > srcH - 1 ? srcH - 1 : sy;
    const y0 = clampedY | 0;
    const y1 = y0 + 1 < srcH ? y0 + 1 : y0;
    const fy = clampedY - y0;
    const fy0 = 1 - fy;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    const dstRow = y * dstW;
    for (let x = 0; x < dstW; x++) {
      const x0 = x0Arr[x];
      const x1 = x1Arr[x];
      const fx = fxArr[x];
      const fx0 = 1 - fx;
      const top = src[row0 + x0] * fx0 + src[row0 + x1] * fx;
      const bot = src[row1 + x0] * fx0 + src[row1 + x1] * fx;
      dst[dstRow + x] = (top * fy0 + bot * fy + 0.5) | 0;
    }
  }
  return dst;
}

function computeIntegrals(gray, width, height) {
  const stride = width + 1;
  const size = (height + 1) * stride;
  const integral = new Int32Array(size);
  const squared = new Float64Array(size);
  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    let rowSq = 0;
    const gRow = y * width;
    const curRow = (y + 1) * stride;
    const prevRow = y * stride;
    for (let x = 0; x < width; x++) {
      const v = gray[gRow + x];
      rowSum += v;
      rowSq += v * v;
      integral[curRow + x + 1] = integral[prevRow + x + 1] + rowSum;
      squared[curRow + x + 1] = squared[prevRow + x + 1] + rowSq;
    }
  }
  return { integral, squared, stride };
}

function scanGray(gray, width, height, cfg) {
  const m = model;
  const baseSize = m.baseSize;
  const area = baseSize * baseSize;
  const dArea = area;
  const scaleStep = cfg.scale_step || 1.25;
  const step = Math.max(1, Math.round(cfg.step_base_pixels || 2.0));
  const minWindow = cfg.min_window_pixels || baseSize;
  const maxSide = Math.min(width, height, cfg.max_window_pixels || Math.min(width, height));

  const scales = [];
  let s = minWindow / baseSize;
  while (Math.round(baseSize * s) <= maxSide) {
    scales.push(s);
    s *= scaleStep;
  }

  const boxes = [];
  const rectOff = new Int32Array(m.totalRects * 4);
  const { offsets, stageThr, counts, rectStarts, rects, signs, pol, thr, alpha, stageCount } = m;

  for (let si = 0; si < scales.length; si++) {
    const scale = scales[si];
    const scaledW = Math.round(width / scale);
    const scaledH = Math.round(height / scale);
    if (scaledW < baseSize || scaledH < baseSize) continue;

    const pyr = resizeGrayBilinear(gray, width, height, scaledW, scaledH);
    const { integral, squared, stride } = computeIntegrals(pyr, scaledW, scaledH);
    const origWin = Math.round(baseSize * scale);

    // 预计算当前 stride 下所有特征矩形的 4 角点相对偏移
    for (let r = 0; r < m.totalRects; r++) {
      const ri = r * 4;
      const x1 = rects[ri];
      const y1 = rects[ri + 1] * stride;
      const x2 = rects[ri + 2];
      const y2 = rects[ri + 3] * stride;
      rectOff[ri] = y1 + x1;
      rectOff[ri + 1] = y1 + x2;
      rectOff[ri + 2] = y2 + x1;
      rectOff[ri + 3] = y2 + x2;
    }

    const winOff01 = baseSize;
    const winOff10 = baseSize * stride;
    const winOff11 = winOff10 + baseSize;
    const nY = ((scaledH - baseSize) / step | 0) + 1;
    const nX = ((scaledW - baseSize) / step | 0) + 1;

    for (let ty = 0; ty < nY; ty++) {
      const wy = ty * step;
      const rowBase = wy * stride;
      for (let tx = 0; tx < nX; tx++) {
        const wx = tx * step;
        const base = rowBase + wx;

        const sum = integral[base + winOff11] - integral[base + winOff01] - integral[base + winOff10] + integral[base];
        const sq = squared[base + winOff11] - squared[base + winOff01] - squared[base + winOff10] + squared[base];
        const variance = dArea * sq - sum * sum;
        if (variance <= 1e-6) continue;
        const invStdv = dArea / Math.sqrt(variance);

        let lastScore = 0;
        let rejected = false;
        for (let st = 0; st < stageCount; st++) {
          let stageScore = 0;
          const begin = offsets[st];
          const end = offsets[st + 1];
          for (let k = begin; k < end; k++) {
            const rc = counts[k];
            const rs = rectStarts[k];
            let val = 0;
            for (let r = 0; r < rc; r++) {
              const idx = rs + r;
              const oi = idx * 4;
              const rectSum =
                integral[base + rectOff[oi + 3]] -
                integral[base + rectOff[oi + 1]] -
                integral[base + rectOff[oi + 2]] +
                integral[base + rectOff[oi]];
              val += signs[idx] * rectSum;
            }
            const norm = val * invStdv;
            const p = pol[k];
            if (p * norm < p * thr[k]) stageScore += alpha[k];
          }
          if (stageScore < stageThr[st]) {
            rejected = true;
            break;
          }
          lastScore = stageScore;
        }
        if (!rejected) {
          boxes.push([
            Math.round(wx * scale),
            Math.round(wy * scale),
            origWin,
            origWin,
            lastScore,
          ]);
        }
      }
    }
  }
  return boxes;
}

function clusterNms(boxes, cfg) {
  if (!boxes.length) return [];
  const iouThr = cfg.nms_iou_threshold ?? 0.3;
  const nestedThr = cfg.nested_iou_threshold ?? 0.75;
  const minNeighbors = Math.max(1, cfg.min_neighbors ?? 2);
  const boxScale = cfg.box_scale ?? 1.0;

  boxes.sort((a, b) => b[4] - a[4]);
  const used = new Uint8Array(boxes.length);
  const keep = [];

  for (let i = 0; i < boxes.length; i++) {
    if (used[i]) continue;
    const bi = boxes[i];
    const x1i = bi[0], y1i = bi[1], x2i = bi[0] + bi[2], y2i = bi[1] + bi[3];
    const areaI = bi[2] * bi[3];

    let sumX = 0, sumY = 0, sumW = 0, sumH = 0, count = 0;
    for (let j = i; j < boxes.length; j++) {
      if (used[j]) continue;
      const bj = boxes[j];
      const interW = Math.max(0, Math.min(x2i, bj[0] + bj[2]) - Math.max(x1i, bj[0]));
      const interH = Math.max(0, Math.min(y2i, bj[1] + bj[3]) - Math.max(y1i, bj[1]));
      const inter = interW * interH;
      if (inter <= 0) continue;
      const areaJ = bj[2] * bj[3];
      const iou = inter / (areaI + areaJ - inter);
      const contain = inter / Math.min(areaI, areaJ);
      if (iou > iouThr) {
        used[j] = 1;
        sumX += bj[0];
        sumY += bj[1];
        sumW += bj[2];
        sumH += bj[3];
        count += 1;
      } else if (contain > nestedThr) {
        used[j] = 1;
      }
    }
    if (count < minNeighbors) continue;
    let mx = sumX / count;
    let my = sumY / count;
    let mw = sumW / count;
    let mh = sumH / count;
    if (boxScale !== 1.0) {
      const nw = mw * boxScale;
      const nh = mh * boxScale;
      mx += (mw - nw) * 0.5;
      my += (mh - nh) * 0.5;
      mw = nw;
      mh = nh;
    }
    keep.push([Math.round(mx), Math.round(my), Math.round(mw), Math.round(mh), bi[4]]);
  }
  return keep;
}

function mergeRois(boxes, width, height, padScale = 1.45) {
  const rois = [];
  for (const [x, y, bw, bh] of boxes) {
    const cx = x + bw * 0.5;
    const cy = y + bh * 0.5;
    const nw = bw * padScale;
    const nh = bh * padScale;
    const x1 = Math.max(0, Math.floor(cx - nw * 0.5));
    const y1 = Math.max(0, Math.floor(cy - nh * 0.5));
    const x2 = Math.min(width, Math.ceil(cx + nw * 0.5));
    const y2 = Math.min(height, Math.ceil(cy + nh * 0.5));
    if (x2 > x1 && y2 > y1) rois.push([x1, y1, x2, y2]);
  }
  const merged = [];
  for (const r of rois) {
    let placed = false;
    for (const c of merged) {
      if (r[0] <= c[2] && r[2] >= c[0] && r[1] <= c[3] && r[3] >= c[1]) {
        c[0] = Math.min(c[0], r[0]);
        c[1] = Math.min(c[1], r[1]);
        c[2] = Math.max(c[2], r[2]);
        c[3] = Math.max(c[3], r[3]);
        placed = true;
        break;
      }
    }
    if (!placed) merged.push(r);
  }
  return merged;
}

function cropGray(gray, width, x1, y1, x2, y2) {
  const rw = x2 - x1;
  const rh = y2 - y1;
  const out = new Uint8Array(rw * rh);
  for (let y = 0; y < rh; y++) {
    const srcOff = (y1 + y) * width + x1;
    out.set(gray.subarray(srcOff, srcOff + rw), y * rw);
  }
  return out;
}

function detectWithRoi(gray, width, height) {
  const refresh = Math.max(1, detectorCfg.roi_refresh_interval || 1);
  const now = performance.now();
  const needFull =
    refresh <= 1 ||
    roiState.boxes.length === 0 ||
    roiState.width !== width ||
    roiState.height !== height ||
    roiState.framesSinceFull >= refresh - 1 ||
    now - roiState.lastTime > 1000;

  if (needFull) {
    const boxes = clusterNms(scanGray(gray, width, height, detectorCfg), detectorCfg);
    roiState = { boxes, width, height, framesSinceFull: 0, lastTime: now };
    return boxes;
  }

  const prevCount = roiState.boxes.length;
  const boxes = [];
  for (const [x1, y1, x2, y2] of mergeRois(roiState.boxes, width, height)) {
    const sub = cropGray(gray, width, x1, y1, x2, y2);
    const subBoxes = clusterNms(scanGray(sub, x2 - x1, y2 - y1, detectorCfg), detectorCfg);
    for (const [bx, by, bw, bh, score] of subBoxes) {
      boxes.push([bx + x1, by + y1, bw, bh, score]);
    }
  }
  roiState.boxes = boxes;
  roiState.lastTime = now;
  roiState.framesSinceFull = boxes.length < prevCount ? refresh : roiState.framesSinceFull + 1;
  return boxes;
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (msg.type === "init") {
    try {
      const resp = await fetch(msg.modelUrl);
      if (!resp.ok) throw new Error(`模型加载失败（HTTP ${resp.status}）`);
      const data = await resp.json();
      loadModelData(data);
      detectorCfg = msg.detector;
      self.postMessage({
        type: "ready",
        model: data.model,
        stages: data.stage_count,
      });
    } catch (error) {
      self.postMessage({ type: "error", message: error.message || "模型初始化失败" });
    }
    return;
  }

  if (msg.type === "reset") {
    roiState = { boxes: [], width: 0, height: 0, framesSinceFull: 0, lastTime: 0 };
    return;
  }

  if (msg.type === "detect" && model) {
    const start = performance.now();
    const rgba = new Uint8ClampedArray(msg.buffer);
    const gray = rgbaToGray(rgba, msg.width, msg.height);
    const raw = detectWithRoi(gray, msg.width, msg.height);
    const normalized = [];
    for (const [x, y, bw, bh, score] of raw) {
      const left = Math.max(0, x);
      const top = Math.max(0, y);
      const right = Math.min(msg.width, x + bw);
      const bottom = Math.min(msg.height, y + bh);
      if (right > left && bottom > top && Number.isFinite(score)) {
        normalized.push({
          x: left / msg.width,
          y: top / msg.height,
          width: (right - left) / msg.width,
          height: (bottom - top) / msg.height,
          score,
        });
      }
    }
    self.postMessage({
      type: "result",
      id: msg.id,
      boxes: normalized,
      latencyMs: Math.round((performance.now() - start) * 10) / 10,
    });
  }
};
