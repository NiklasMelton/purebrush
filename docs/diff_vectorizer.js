/**
 * PureBrush Stage-2 Differentiable Pure-Brushstroke Vectorizer (Browser JS / ES Module)
 *
 * Exact mathematical port of purebrush/diff_vectorizer.py + purebrush/_diff_raster_cpu.cpp
 * using zero external dependencies and Float32Array typed buffers for fast JIT execution
 * inside a browser Web Worker (or Node.js).
 *
 * Emits native renderer/drawing.js (version: 1) JSON.
 */

const DISCRETE_WEIGHTS = [1.0, 3.0, 7.0, 20.0];
const SOFT_MAX = { broad: 0.9, mid: 0.65, fine: 0.45, micro: 0.0 };
const TILE_SZ = 16;

// Deterministic Mulberry32 PRNG
function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-x));
}

function logit(p) {
  const q = clamp(p, 1e-6, 1.0 - 1e-6);
  return Math.log(q / (1.0 - q));
}

function rgbToHex(r, g, b) {
  const ri = clamp(Math.round(r * 255), 0, 255);
  const gi = clamp(Math.round(g * 255), 0, 255);
  const bi = clamp(Math.round(b * 255), 0, 255);
  return (
    "#" +
    ri.toString(16).padStart(2, "0") +
    gi.toString(16).padStart(2, "0") +
    bi.toString(16).padStart(2, "0")
  );
}

function hexToRgb(h) {
  const s = h.startsWith("#") ? h.slice(1) : h;
  return [
    parseInt(s.slice(0, 2), 16) / 255,
    parseInt(s.slice(2, 4), 16) / 255,
    parseInt(s.slice(4, 6), 16) / 255,
  ];
}

function medianOf(arr) {
  if (arr.length === 0) return 0;
  const copy = Float32Array.from(arr);
  copy.sort();
  const mid = copy.length >> 1;
  return copy.length & 1 ? copy[mid] : 0.5 * (copy[mid - 1] + copy[mid]);
}

function quantileOf(arr, q) {
  const copy = Float32Array.from(arr);
  copy.sort();
  const pos = clamp(q, 0, 1) * (copy.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(copy.length - 1, lo + 1);
  const frac = pos - lo;
  return copy[lo] * (1 - frac) + copy[hi] * frac;
}

// Area-average downsample for RGB Float32Array [H0*W0*3] -> [H1*W1*3]
function resizeAreaRGB(src, H0, W0, H1, W1) {
  const dst = new Float32Array(H1 * W1 * 3);
  const sy = H0 / H1;
  const sx = W0 / W1;
  for (let y = 0; y < H1; y++) {
    const y0 = y * sy;
    const y1 = (y + 1) * sy;
    const iy0 = Math.floor(y0);
    const iy1 = Math.min(H0 - 1, Math.ceil(y1) - 1);
    for (let x = 0; x < W1; x++) {
      const x0 = x * sx;
      const x1 = (x + 1) * sx;
      const ix0 = Math.floor(x0);
      const ix1 = Math.min(W0 - 1, Math.ceil(x1) - 1);
      let r = 0, g = 0, b = 0, wsum = 0;
      for (let py = iy0; py <= iy1; py++) {
        const wy = Math.min(y1, py + 1) - Math.max(y0, py);
        for (let px = ix0; px <= ix1; px++) {
          const wx = Math.min(x1, px + 1) - Math.max(x0, px);
          const w = wx * wy;
          const off = (py * W0 + px) * 3;
          r += src[off] * w;
          g += src[off + 1] * w;
          b += src[off + 2] * w;
          wsum += w;
        }
      }
      const inv = wsum > 0 ? 1.0 / wsum : 0;
      const doff = (y * W1 + x) * 3;
      dst[doff] = r * inv;
      dst[doff + 1] = g * inv;
      dst[doff + 2] = b * inv;
    }
  }
  return dst;
}

// Bilinear resize for RGB Float32Array [H0*W0*3] -> [H1*W1*3]
function resizeBilinearRGB(src, H0, W0, H1, W1) {
  const dst = new Float32Array(H1 * W1 * 3);
  for (let y = 0; y < H1; y++) {
    const fy = ((y + 0.5) * H0) / H1 - 0.5;
    const y0 = clamp(Math.floor(fy), 0, H0 - 1);
    const y1 = clamp(y0 + 1, 0, H0 - 1);
    const wy = clamp(fy - y0, 0, 1);
    for (let x = 0; x < W1; x++) {
      const fx = ((x + 0.5) * W0) / W1 - 0.5;
      const x0 = clamp(Math.floor(fx), 0, W0 - 1);
      const x1 = clamp(x0 + 1, 0, W0 - 1);
      const wx = clamp(fx - x0, 0, 1);
      const o00 = (y0 * W0 + x0) * 3;
      const o01 = (y0 * W0 + x1) * 3;
      const o10 = (y1 * W0 + x0) * 3;
      const o11 = (y1 * W0 + x1) * 3;
      const w00 = (1 - wy) * (1 - wx);
      const w01 = (1 - wy) * wx;
      const w10 = wy * (1 - wx);
      const w11 = wy * wx;
      const doff = (y * W1 + x) * 3;
      dst[doff] = src[o00] * w00 + src[o01] * w01 + src[o10] * w10 + src[o11] * w11;
      dst[doff + 1] = src[o00 + 1] * w00 + src[o01 + 1] * w01 + src[o10 + 1] * w10 + src[o11 + 1] * w11;
      dst[doff + 2] = src[o00 + 2] * w00 + src[o01 + 2] * w01 + src[o10 + 2] * w10 + src[o11 + 2] * w11;
    }
  }
  return dst;
}

// Separable 1D Gaussian blur for 2D scalar Float32Array [H*W]
function gaussianBlur2D(src, H, W, radius = 7, sigma = 2.6) {
  const ksize = radius * 2 + 1;
  const kernel = new Float32Array(ksize);
  let ksum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + radius] = v;
    ksum += v;
  }
  for (let i = 0; i < ksize; i++) kernel[i] /= ksum;

  const tmp = new Float32Array(H * W);
  const out = new Float32Array(H * W);

  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const xx = clamp(x + k, 0, W - 1);
        acc += src[row + xx] * kernel[k + radius];
      }
      tmp[row + x] = acc;
    }
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const yy = clamp(y + k, 0, H - 1);
        acc += tmp[yy * W + x] * kernel[k + radius];
      }
      out[y * W + x] = acc;
    }
  }
  return out;
}

function sobelGray(gray, H, W) {
  const gx = new Float32Array(H * W);
  const gy = new Float32Array(H * W);
  for (let y = 0; y < H; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y < H - 1 ? y + 1 : H - 1;
    for (let x = 0; x < W; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x < W - 1 ? x + 1 : W - 1;
      const tl = gray[ym * W + xm], tc = gray[ym * W + x], tr = gray[ym * W + xp];
      const ml = gray[y * W + xm], mr = gray[y * W + xp];
      const bl = gray[yp * W + xm], bc = gray[yp * W + x], br = gray[yp * W + xp];
      gx[y * W + x] = -tl + tr - 2 * ml + 2 * mr - bl + br;
      gy[y * W + x] = -tl - 2 * tc - tr + bl + 2 * bc + br;
    }
  }
  return { gx, gy };
}

function rgbToGray(rgb, H, W) {
  const gray = new Float32Array(H * W);
  for (let i = 0; i < H * W; i++) {
    const o = i * 3;
    gray[i] = 0.299 * rgb[o] + 0.587 * rgb[o + 1] + 0.114 * rgb[o + 2];
  }
  return gray;
}

function computePseudoDepth(rgb, H, W) {
  const gray = rgbToGray(rgb, H, W);
  const { gx, gy } = sobelGray(gray, H, W);
  const gmagRaw = new Float32Array(H * W);
  for (let i = 0; i < H * W; i++) {
    gmagRaw[i] = Math.hypot(gx[i], gy[i]);
  }
  const gmag = gaussianBlur2D(gmagRaw, H, W, 7, 2.6);
  let gmax = 1e-6;
  for (let i = 0; i < H * W; i++) if (gmag[i] > gmax) gmax = gmag[i];

  const depth = new Float32Array(H * W);
  for (let y = 0; y < H; y++) {
    const yg = H > 1 ? y / (H - 1) : 0;
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const o = i * 3;
      const r = rgb[o], g = rgb[o + 1], b = rgb[o + 2];
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      const sat = mx > 1e-6 ? (mx - mn) / mx : 0;
      depth[i] = clamp(0.6 * yg + 0.2 * sat + 0.2 * (gmag[i] / gmax), 0, 1);
    }
  }
  return depth;
}

// Fast sRGB -> CIE LAB (normalized to [0,1]-like scale matching OpenCV RGB2LAB / 255)
function rgbToLabPixel(r, g, b) {
  const lin = (c) => (c > 0.04045 ? Math.pow((c + 0.055) / 1.055, 2.4) : c / 12.92);
  const rl = lin(r), gl = lin(g), bl = lin(b);
  const X = (0.412453 * rl + 0.35758 * gl + 0.180423 * bl) / 0.950456;
  const Y = 0.212671 * rl + 0.71516 * gl + 0.072169 * bl;
  const Z = (0.019334 * rl + 0.119193 * gl + 0.950227 * bl) / 1.088754;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(X), fy = f(Y), fz = f(Z);
  const L = (116 * fy - 16) / 100.0;
  const A = (500 * (fx - fy) + 128) / 255.0;
  const B = (200 * (fy - fz) + 128) / 255.0;
  return [L, A, B];
}

function computeFocalWeight(rgb, H, W, boost = 1.6) {
  const out = new Float32Array(H * W);
  if (boost <= 0) {
    out.fill(1.0);
    return out;
  }
  const lab = new Float32Array(H * W * 3);
  for (let i = 0; i < H * W; i++) {
    const o = i * 3;
    const [L, A, B] = rgbToLabPixel(rgb[o], rgb[o + 1], rgb[o + 2]);
    lab[o] = L;
    lab[o + 1] = A;
    lab[o + 2] = B;
  }
  const bw = Math.max(4, Math.floor(Math.min(H, W) / 16));
  const bL = [], bA = [], bB = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (y < bw || y >= H - bw || x < bw || x >= W - bw) {
        const o = (y * W + x) * 3;
        bL.push(lab[o]);
        bA.push(lab[o + 1]);
        bB.push(lab[o + 2]);
      }
    }
  }
  const medL = medianOf(bL), medA = medianOf(bA), medB = medianOf(bB);
  const colDistRaw = new Float32Array(H * W);
  for (let i = 0; i < H * W; i++) {
    const o = i * 3;
    const dL = lab[o] - medL;
    const dA = lab[o + 1] - medA;
    const dB = lab[o + 2] - medB;
    colDistRaw[i] = Math.sqrt(dL * dL + dA * dA + dB * dB);
  }
  const colDist = gaussianBlur2D(colDistRaw, H, W, 7, 2.6);
  const p98 = quantileOf(colDist, 0.98) + 1e-6;

  const inv2sig2 = 1.0 / (2.0 * 0.58 * 0.58);
  for (let y = 0; y < H; y++) {
    const yy = H > 1 ? -1.0 + (2.0 * y) / (H - 1) : 0;
    for (let x = 0; x < W; x++) {
      const xx = W > 1 ? -1.0 + (2.0 * x) / (W - 1) : 0;
      const i = y * W + x;
      const cd = clamp(colDist[i] / p98, 0, 1);
      const center = Math.exp(-(xx * xx + yy * yy) * inv2sig2);
      out[i] = 1.0 + boost * (0.55 * cd + 0.45 * center);
    }
  }
  return out;
}

function fitLayer0Background(rgb, depth, H, W) {
  const bgThresh = quantileOf(depth, 0.55);
  const rowCols = new Float32Array(H * 3);
  for (let r = 0; r < H; r++) {
    const rs = [], gs = [], bs = [];
    const rsAll = [], gsAll = [], bsAll = [];
    for (let c = 0; c < W; c++) {
      const i = r * W + c;
      const o = i * 3;
      rsAll.push(rgb[o]); gsAll.push(rgb[o + 1]); bsAll.push(rgb[o + 2]);
      if (depth[i] <= bgThresh) {
        rs.push(rgb[o]); gs.push(rgb[o + 1]); bs.push(rgb[o + 2]);
      }
    }
    const useSel = rs.length >= Math.floor(W / 6);
    rowCols[r * 3] = medianOf(useSel ? rs : rsAll);
    rowCols[r * 3 + 1] = medianOf(useSel ? gs : gsAll);
    rowCols[r * 3 + 2] = medianOf(useSel ? bs : bsAll);
  }

  let bestSplit = H >> 1;
  let bestScore = -1;
  const rStart = Math.floor(H / 5);
  const rEnd = Math.floor((4 * H) / 5);
  for (let r = rStart; r < rEnd; r++) {
    let tr = 0, tg = 0, tb = 0, br = 0, bg = 0, bb = 0;
    for (let i = 0; i < r; i++) {
      tr += rowCols[i * 3]; tg += rowCols[i * 3 + 1]; tb += rowCols[i * 3 + 2];
    }
    for (let i = r; i < H; i++) {
      br += rowCols[i * 3]; bg += rowCols[i * 3 + 1]; bb += rowCols[i * 3 + 2];
    }
    const nTop = r, nBot = H - r;
    const dr = tr / nTop - br / nBot;
    const dg = tg / nTop - bg / nBot;
    const db = tb / nTop - bb / nBot;
    const score = nTop * nBot * (dr * dr + dg * dg + db * db);
    if (score > bestScore) {
      bestScore = score;
      bestSplit = r;
    }
  }

  const fills = [];
  for (const [r0, r1] of [[0, bestSplit], [bestSplit, H]]) {
    const hb = Math.max(1, Math.floor((r1 - r0) / 4));
    const medSlice = (a, b) => {
      const rs = [], gs = [], bs = [];
      for (let i = a; i < b; i++) {
        rs.push(rowCols[i * 3]); gs.push(rowCols[i * 3 + 1]); bs.push(rowCols[i * 3 + 2]);
      }
      return [medianOf(rs), medianOf(gs), medianOf(bs)];
    };
    const cTop = medSlice(r0, r0 + hb);
    const cBot = medSlice(r1 - hb, r1);
    const y0 = Math.round(((r0 * 100) / H) * 100) / 100;
    const y1 = Math.round(((r1 * 100) / H) * 100) / 100;
    const f = {
      brush: "fill",
      color: rgbToHex(cTop[0], cTop[1], cTop[2]),
      points: [[0, y0], [100, y0], [100, y1], [0, y1]],
      layer: 0,
    };
    const dist = Math.hypot(cTop[0] - cBot[0], cTop[1] - cBot[1], cTop[2] - cBot[2]);
    if (dist > 0.035) {
      f.gradient = { to: rgbToHex(cBot[0], cBot[1], cBot[2]), dir: "down" };
    }
    fills.push(f);
  }

  // Portrait-safe check: only keep a sharp 2-rect horizon split if it clearly beats
  // a single smooth vertical gradient in 2D L1 error (avoids cutting across portraits).
  const canvasSplit = new Float32Array(H * W * 3);
  for (const f of fills) rasterizeHorizonFillInplace(canvasSplit, H, W, f);
  let errSplit = 0;
  for (let i = 0; i < rgb.length; i++) errSplit += Math.abs(rgb[i] - canvasSplit[i]);

  const bw = Math.max(4, Math.floor(H / 8));
  const medBand = (yStart, yEnd) => {
    const rs = [], gs = [], bs = [];
    for (let y = yStart; y < yEnd; y++) {
      for (let x = 0; x < W; x++) {
        const o = (y * W + x) * 3;
        rs.push(rgb[o]); gs.push(rgb[o + 1]); bs.push(rgb[o + 2]);
      }
    }
    return [medianOf(rs), medianOf(gs), medianOf(bs)];
  };
  const sTop = medBand(0, bw);
  const sBot = medBand(H - bw, H);
  const fSingle = {
    brush: "fill",
    color: rgbToHex(sTop[0], sTop[1], sTop[2]),
    points: [[0, 0], [100, 0], [100, 100], [0, 100]],
    layer: 0,
  };
  if (Math.hypot(sTop[0] - sBot[0], sTop[1] - sBot[1], sTop[2] - sBot[2]) > 0.035) {
    fSingle.gradient = { to: rgbToHex(sBot[0], sBot[1], sBot[2]), dir: "down" };
  }
  const canvasSingle = new Float32Array(H * W * 3);
  rasterizeHorizonFillInplace(canvasSingle, H, W, fSingle);
  let errSingle = 0;
  for (let i = 0; i < rgb.length; i++) errSingle += Math.abs(rgb[i] - canvasSingle[i]);

  return errSplit < 0.88 * errSingle ? fills : [fSingle];
}

function rasterizeHorizonFillInplace(canvas, H, W, stroke) {
  const pts = stroke.points;
  const y0 = clamp(Math.floor((pts[0][1] * H) / 100), 0, H);
  const y1 = clamp(Math.ceil((pts[2][1] * H) / 100), 0, H);
  if (y1 <= y0) return;
  const c0 = hexToRgb(stroke.color);
  const c1 = stroke.gradient ? hexToRgb(stroke.gradient.to) : c0;
  const bh = y1 - y0;
  for (let y = y0; y < y1; y++) {
    const t = bh > 1 ? (y - y0) / (bh - 1) : 0;
    const r = c0[0] * (1 - t) + c1[0] * t;
    const g = c0[1] * (1 - t) + c1[1] * t;
    const b = c0[2] * (1 - t) + c1[2] * t;
    for (let x = 0; x < W; x++) {
      const o = (y * W + x) * 3;
      canvas[o] = r;
      canvas[o + 1] = g;
      canvas[o + 2] = b;
    }
  }
}

// Catmull-Rom forward: ctrl [N*4*2] -> pts [N*10*2], plus cached weights for backward
function catmullRomForward(ctrl, N, pts, wmArr, wnArr) {
  const S = 10;
  const ts = [1 / 3, 2 / 3, 1.0];
  for (let s = 0; s < N; s++) {
    const co = s * 8;
    const po = s * S * 2;
    pts[po] = ctrl[co];
    pts[po + 1] = ctrl[co + 1];
    let pIdx = 1;
    for (let i = 0; i < 3; i++) {
      const ia = i > 0 ? i - 1 : 0;
      const ib = i;
      const ic = i + 1;
      const id = i + 2 < 4 ? i + 2 : 3;
      const ax = ctrl[co + ia * 2], ay = ctrl[co + ia * 2 + 1];
      const bx = ctrl[co + ib * 2], by = ctrl[co + ib * 2 + 1];
      const cx = ctrl[co + ic * 2], cy = ctrl[co + ic * 2 + 1];
      const dx = ctrl[co + id * 2], dy = ctrl[co + id * 2 + 1];

      const lbc = Math.max(Math.hypot(cx - bx, cy - by), 1e-4);
      const lba = Math.hypot(bx - ax, by - ay);
      const ldc = Math.hypot(dx - cx, dy - cy);
      const wm = lbc / Math.max(lbc + lba, 1e-4);
      const wn = lbc / Math.max(lbc + ldc, 1e-4);
      wmArr[s * 3 + i] = wm;
      wnArr[s * 3 + i] = wn;

      const mx = (cx - ax) * wm, my = (cy - ay) * wm;
      const nx = (dx - bx) * wn, ny = (dy - by) * wn;

      for (let k = 0; k < 3; k++) {
        const t = ts[k];
        const t2 = t * t;
        const t3 = t2 * t;
        const h00 = 1 - 3 * t2 + 2 * t3;
        const h10 = t - 2 * t2 + t3;
        const h01 = 3 * t2 - 2 * t3;
        const h11 = -t2 + t3;
        pts[po + pIdx * 2] = h00 * bx + h10 * mx + h01 * cx + h11 * nx;
        pts[po + pIdx * 2 + 1] = h00 * by + h10 * my + h01 * cy + h11 * ny;
        pIdx++;
      }
    }
  }
}

function catmullRomBackward(gradPts, wmArr, wnArr, N, gradCtrl) {
  gradCtrl.fill(0);
  const S = 10;
  const ts = [1 / 3, 2 / 3, 1.0];
  for (let s = 0; s < N; s++) {
    const co = s * 8;
    const po = s * S * 2;
    gradCtrl[co] += gradPts[po];
    gradCtrl[co + 1] += gradPts[po + 1];
    let pIdx = 1;
    for (let i = 0; i < 3; i++) {
      const ia = i > 0 ? i - 1 : 0;
      const ib = i;
      const ic = i + 1;
      const id = i + 2 < 4 ? i + 2 : 3;
      const wm = wmArr[s * 3 + i];
      const wn = wnArr[s * 3 + i];
      for (let k = 0; k < 3; k++) {
        const t = ts[k];
        const t2 = t * t;
        const t3 = t2 * t;
        const h00 = 1 - 3 * t2 + 2 * t3;
        const h10 = t - 2 * t2 + t3;
        const h01 = 3 * t2 - 2 * t3;
        const h11 = -t2 + t3;
        const gpx = gradPts[po + pIdx * 2];
        const gpy = gradPts[po + pIdx * 2 + 1];

        const h10w = h10 * wm;
        const h11w = h11 * wn;
        gradCtrl[co + ib * 2] += (h00 - h11w) * gpx;
        gradCtrl[co + ib * 2 + 1] += (h00 - h11w) * gpy;
        gradCtrl[co + ic * 2] += (h01 + h10w) * gpx;
        gradCtrl[co + ic * 2 + 1] += (h01 + h10w) * gpy;
        gradCtrl[co + ia * 2] -= h10w * gpx;
        gradCtrl[co + ia * 2 + 1] -= h10w * gpy;
        gradCtrl[co + id * 2] += h11w * gpx;
        gradCtrl[co + id * 2 + 1] += h11w * gpy;
        pIdx++;
      }
    }
  }
}

// Tile-culled differentiable rasterizer matching purebrush/_diff_raster_cpu.cpp
function precomputeStrokes(N, M, H, W, pts, rSeg, alphas, softness, sp, tileStrokes, nTilesX, nTilesY) {
  const S = M + 1;
  const invDx = W > 1 ? (W - 1) / 99.0 : 1.0;
  const invDy = H > 1 ? (H - 1) / 99.0 : 1.0;
  for (let t = 0; t < tileStrokes.length; t++) tileStrokes[t].length = 0;

  for (let i = 0; i < N; i++) {
    const soft = softness[i];
    const hw2 = 0.16 * 0.16 + 1.44 * soft * soft;
    const hw = Math.sqrt(hw2);
    const r0 = 1.0 - 0.11 * soft;
    const sharp = 2.6 / hw;
    const dsharpDsoft = -sharp * (1.44 * soft) / hw2;
    const centerOp = 1.0 - 0.55 * soft;
    const effAlpha = alphas[i] * centerOp;
    const s = sp[i];
    s.r0 = r0;
    s.sharp = sharp;
    s.dsharpDsoft = dsharpDsoft;
    s.centerOp = centerOp;
    s.effAlpha = effAlpha;

    let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9, maxRs = 0.14;
    const pBase = i * S * 2;
    for (let m = 0; m < M; m++) {
      const ax = pts[pBase + m * 2];
      const ay = pts[pBase + m * 2 + 1];
      const bx = pts[pBase + (m + 1) * 2];
      const by = pts[pBase + (m + 1) * 2 + 1];
      const abx = bx - ax;
      const aby = by - ay;
      const ab2Raw = abx * abx + aby * aby;
      const ab2 = ab2Raw > 1e-5 ? ab2Raw : 1e-5;
      const rsRaw = rSeg[i * M + m];
      const rs = rsRaw > 0.14 ? rsRaw : 0.14;

      s.ax[m] = ax;
      s.ay[m] = ay;
      s.abx[m] = abx;
      s.aby[m] = aby;
      s.ab2Raw[m] = ab2Raw;
      s.invAb2[m] = 1.0 / ab2;
      s.rsRaw[m] = rsRaw;
      s.invRs[m] = 1.0 / rs;

      if (ax < minX) minX = ax;
      if (ax > maxX) maxX = ax;
      if (bx < minX) minX = bx;
      if (bx > maxX) maxX = bx;
      if (ay < minY) minY = ay;
      if (ay > maxY) maxY = ay;
      if (by < minY) minY = by;
      if (by > maxY) maxY = by;
      if (rs > maxRs) maxRs = rs;
    }

    const pad = maxRs * (r0 + 10.0 / Math.max(sharp, 0.5));
    const ix0 = Math.floor((minX - pad - 0.5) * invDx);
    const ix1 = Math.ceil((maxX + pad - 0.5) * invDx);
    const iy0 = Math.floor((minY - pad - 0.5) * invDy);
    const iy1 = Math.ceil((maxY + pad - 0.5) * invDy);

    if (ix1 < 0 || ix0 >= W || iy1 < 0 || iy0 >= H) {
      s.ix0 = 1;
      s.ix1 = 0;
      continue;
    }
    s.ix0 = clamp(ix0, 0, W - 1);
    s.ix1 = clamp(ix1, 0, W - 1);
    s.iy0 = clamp(iy0, 0, H - 1);
    s.iy1 = clamp(iy1, 0, H - 1);

    const tx0 = (s.ix0 / TILE_SZ) | 0;
    const tx1 = (s.ix1 / TILE_SZ) | 0;
    const ty0 = (s.iy0 / TILE_SZ) | 0;
    const ty1 = (s.iy1 / TILE_SZ) | 0;
    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) {
        tileStrokes[ty * nTilesX + tx].push(i);
      }
    }
  }
}

function renderStrokesForward(N, M, H, W, pts, rSeg, colors, alphas, softness, bg, outCanvas, sp, tileStrokes, nTilesX, nTilesY) {
  precomputeStrokes(N, M, H, W, pts, rSeg, alphas, softness, sp, tileStrokes, nTilesX, nTilesY);
  const stepX = W > 1 ? 99.0 / (W - 1) : 0.0;
  const stepY = H > 1 ? 99.0 / (H - 1) : 0.0;

  for (let ty = 0; ty < nTilesY; ty++) {
    const y0 = ty * TILE_SZ;
    const y1 = Math.min(H, y0 + TILE_SZ);
    for (let tx = 0; tx < nTilesX; tx++) {
      const x0 = tx * TILE_SZ;
      const x1 = Math.min(W, x0 + TILE_SZ);
      const slist = tileStrokes[ty * nTilesX + tx];
      const sLen = slist.length;
      if (sLen === 0) {
        for (let y = y0; y < y1; y++) {
          const off = (y * W + x0) * 3;
          outCanvas.set(bg.subarray(off, off + (x1 - x0) * 3), off);
        }
        continue;
      }

      for (let y = y0; y < y1; y++) {
        const py = 0.5 + y * stepY;
        for (let x = x0; x < x1; x++) {
          const px = 0.5 + x * stepX;
          const pOff = (y * W + x) * 3;
          let cr = bg[pOff];
          let cg = bg[pOff + 1];
          let cb = bg[pOff + 2];

          for (let j = 0; j < sLen; j++) {
            const si = slist[j];
            const s = sp[si];
            if (x < s.ix0 || x > s.ix1 || y < s.iy0 || y > s.iy1) continue;

            let minNd = 1e9;
            const axA = s.ax, ayA = s.ay, abxA = s.abx, abyA = s.aby, invAb2A = s.invAb2, invRsA = s.invRs;
            for (let m = 0; m < M; m++) {
              const pax = px - axA[m];
              const pay = py - ayA[m];
              let t = (pax * abxA[m] + pay * abyA[m]) * invAb2A[m];
              if (t < 0) t = 0;
              else if (t > 1) t = 1;
              const dx = pax - t * abxA[m];
              const dy = pay - t * abyA[m];
              const nd = Math.sqrt(dx * dx + dy * dy) * invRsA[m];
              if (nd < minNd) minNd = nd;
            }
            const z = s.sharp * (s.r0 - minNd);
            if (z < -10.5) continue;
            const cov = 1.0 / (1.0 + Math.exp(-z));
            const ak = s.effAlpha * cov;
            const oma = 1.0 - ak;
            const cOff = si * 3;
            cr = cr * oma + colors[cOff] * ak;
            cg = cg * oma + colors[cOff + 1] * ak;
            cb = cb * oma + colors[cOff + 2] * ak;
          }
          outCanvas[pOff] = cr;
          outCanvas[pOff + 1] = cg;
          outCanvas[pOff + 2] = cb;
        }
      }
    }
  }
}

function renderStrokesBackward(
  N, M, H, W, pts, rSeg, colors, alphas, softness, bg, gradCanvas,
  gradPts, gradRSeg, gradColors, gradAlphas, gradSoftness,
  sp, tileStrokes, nTilesX, nTilesY
) {
  const S = M + 1;
  gradPts.fill(0);
  gradRSeg.fill(0);
  gradColors.fill(0);
  gradAlphas.fill(0);
  gradSoftness.fill(0);

  const stepX = W > 1 ? 99.0 / (W - 1) : 0.0;
  const stepY = H > 1 ? 99.0 / (H - 1) : 0.0;

  // Reusable flat typed hit-record buffers (max 128 hits per pixel, grows if needed)
  let cap = 128;
  let hSi = new Int32Array(cap);
  let hBm = new Int32Array(cap);
  let hPreR = new Float32Array(cap);
  let hPreG = new Float32Array(cap);
  let hPreB = new Float32Array(cap);
  let hAk = new Float32Array(cap);
  let hCov = new Float32Array(cap);
  let hMinNd = new Float32Array(cap);
  let hDx = new Float32Array(cap);
  let hDy = new Float32Array(cap);
  let hDist = new Float32Array(cap);
  let hT = new Float32Array(cap);
  let hTRaw = new Float32Array(cap);

  const ensureCap = (need) => {
    if (need <= cap) return;
    cap = need * 2;
    const growI = (a) => { const b = new Int32Array(cap); b.set(a); return b; };
    const growF = (a) => { const b = new Float32Array(cap); b.set(a); return b; };
    hSi = growI(hSi); hBm = growI(hBm);
    hPreR = growF(hPreR); hPreG = growF(hPreG); hPreB = growF(hPreB);
    hAk = growF(hAk); hCov = growF(hCov); hMinNd = growF(hMinNd);
    hDx = growF(hDx); hDy = growF(hDy); hDist = growF(hDist);
    hT = growF(hT); hTRaw = growF(hTRaw);
  };

  for (let ty = 0; ty < nTilesY; ty++) {
    const y0 = ty * TILE_SZ;
    const y1 = Math.min(H, y0 + TILE_SZ);
    for (let tx = 0; tx < nTilesX; tx++) {
      const x0 = tx * TILE_SZ;
      const x1 = Math.min(W, x0 + TILE_SZ);
      const slist = tileStrokes[ty * nTilesX + tx];
      const sLen = slist.length;
      if (sLen === 0) continue;

      for (let y = y0; y < y1; y++) {
        const py = 0.5 + y * stepY;
        for (let x = x0; x < x1; x++) {
          const px = 0.5 + x * stepX;
          const pOff = (y * W + x) * 3;
          let cr = bg[pOff];
          let cg = bg[pOff + 1];
          let cb = bg[pOff + 2];
          let nHits = 0;

          for (let j = 0; j < sLen; j++) {
            const si = slist[j];
            const s = sp[si];
            if (x < s.ix0 || x > s.ix1 || y < s.iy0 || y > s.iy1) continue;

            let minNd = 1e9, bestM = 0;
            let bestDx = 0, bestDy = 0, bestDist = 0, bestT = 0, bestTRaw = 0;
            const axA = s.ax, ayA = s.ay, abxA = s.abx, abyA = s.aby, invAb2A = s.invAb2, invRsA = s.invRs;
            for (let m = 0; m < M; m++) {
              const pax = px - axA[m];
              const pay = py - ayA[m];
              const tRaw = (pax * abxA[m] + pay * abyA[m]) * invAb2A[m];
              const t = tRaw < 0 ? 0 : tRaw > 1 ? 1 : tRaw;
              const dx = pax - t * abxA[m];
              const dy = pay - t * abyA[m];
              const dist = Math.sqrt(dx * dx + dy * dy);
              const nd = dist * invRsA[m];
              if (nd < minNd) {
                minNd = nd; bestM = m;
                bestDx = dx; bestDy = dy; bestDist = dist; bestT = t; bestTRaw = tRaw;
              }
            }
            const z = s.sharp * (s.r0 - minNd);
            if (z < -10.5) continue;
            const cov = 1.0 / (1.0 + Math.exp(-z));
            const ak = s.effAlpha * cov;

            if (nHits >= cap) ensureCap(nHits + 1);
            hSi[nHits] = si; hBm[nHits] = bestM;
            hPreR[nHits] = cr; hPreG[nHits] = cg; hPreB[nHits] = cb;
            hAk[nHits] = ak; hCov[nHits] = cov; hMinNd[nHits] = minNd;
            hDx[nHits] = bestDx; hDy[nHits] = bestDy; hDist[nHits] = bestDist;
            hT[nHits] = bestT; hTRaw[nHits] = bestTRaw;
            nHits++;

            const oma = 1.0 - ak;
            const cOff = si * 3;
            cr = cr * oma + colors[cOff] * ak;
            cg = cg * oma + colors[cOff + 1] * ak;
            cb = cb * oma + colors[cOff + 2] * ak;
          }

          let gr = gradCanvas[pOff];
          let gg = gradCanvas[pOff + 1];
          let gb = gradCanvas[pOff + 2];

          for (let k = nHits - 1; k >= 0; k--) {
            const si = hSi[k];
            const s = sp[si];
            const cOff = si * 3;
            const ak = hAk[k];
            const cov = hCov[k];
            const minNd = hMinNd[k];

            gradColors[cOff] += gr * ak;
            gradColors[cOff + 1] += gg * ak;
            gradColors[cOff + 2] += gb * ak;

            const dL_dak =
              gr * (colors[cOff] - hPreR[k]) +
              gg * (colors[cOff + 1] - hPreG[k]) +
              gb * (colors[cOff + 2] - hPreB[k]);

            const oma = 1.0 - ak;
            gr *= oma; gg *= oma; gb *= oma;

            gradAlphas[si] += dL_dak * s.centerOp * cov;
            let dL_dsoft = dL_dak * alphas[si] * -0.55 * cov;

            const dL_dcov = dL_dak * s.effAlpha;
            const dL_dz = dL_dcov * cov * (1.0 - cov);
            dL_dsoft += dL_dz * (s.dsharpDsoft * (s.r0 - minNd) + s.sharp * -0.11);

            const dL_dminNd = dL_dz * -s.sharp;
            const m = hBm[k];
            const invRs = s.invRs[m];

            if (s.rsRaw[m] > 0.14) {
              const dL_drs = dL_dminNd * (-minNd * invRs);
              gradRSeg[si * M + m] += dL_drs;
            }
            gradSoftness[si] += dL_dsoft;

            const dist = hDist[k];
            if (dist > 1e-8) {
              const dL_ddist = dL_dminNd * invRs;
              const invD = 1.0 / dist;
              const dL_dqx = -dL_ddist * hDx[k] * invD;
              const dL_dqy = -dL_ddist * hDy[k] * invD;

              const t = hT[k];
              const omt = 1.0 - t;
              let dL_dax = omt * dL_dqx;
              let dL_day = omt * dL_dqy;
              let dL_dbx = t * dL_dqx;
              let dL_dby = t * dL_dqy;

              const tRaw = hTRaw[k];
              if (tRaw > 0.0 && tRaw < 1.0) {
                const abx = s.abx[m], aby = s.aby[m];
                const dL_dt = dL_dqx * abx + dL_dqy * aby;
                if (Math.abs(dL_dt) > 1e-12) {
                  const pax = px - s.ax[m], pay = py - s.ay[m];
                  const invAb2 = s.invAb2[m];
                  const scaleDen = s.ab2Raw[m] > 1e-5 ? 2.0 * tRaw * invAb2 : 0.0;
                  dL_dax += dL_dt * ((-abx - pax) * invAb2 + scaleDen * abx);
                  dL_day += dL_dt * ((-aby - pay) * invAb2 + scaleDen * aby);
                  dL_dbx += dL_dt * (pax * invAb2 - scaleDen * abx);
                  dL_dby += dL_dt * (pay * invAb2 - scaleDen * aby);
                }
              }
              const pBase = si * S * 2;
              gradPts[pBase + m * 2] += dL_dax;
              gradPts[pBase + m * 2 + 1] += dL_day;
              gradPts[pBase + (m + 1) * 2] += dL_dbx;
              gradPts[pBase + (m + 1) * 2 + 1] += dL_dby;
            }
          }
        }
      }
    }
  }
}

// Sobel RGB gradients & transpose-Sobel backward
function sobelRGB(img, H, W, gxOut, gyOut) {
  for (let y = 0; y < H; y++) {
    const ym = y - 1, yp = y + 1;
    for (let x = 0; x < W; x++) {
      const xm = x - 1, xp = x + 1;
      const o = (y * W + x) * 3;
      for (let c = 0; c < 3; c++) {
        const tl = ym >= 0 && xm >= 0 ? img[(ym * W + xm) * 3 + c] : 0;
        const tc = ym >= 0 ? img[(ym * W + x) * 3 + c] : 0;
        const tr = ym >= 0 && xp < W ? img[(ym * W + xp) * 3 + c] : 0;
        const ml = xm >= 0 ? img[(y * W + xm) * 3 + c] : 0;
        const mr = xp < W ? img[(y * W + xp) * 3 + c] : 0;
        const bl = yp < H && xm >= 0 ? img[(yp * W + xm) * 3 + c] : 0;
        const bc = yp < H ? img[(yp * W + x) * 3 + c] : 0;
        const br = yp < H && xp < W ? img[(yp * W + xp) * 3 + c] : 0;
        gxOut[o + c] = -tl + tr - 2 * ml + 2 * mr - bl + br;
        gyOut[o + c] = -tl - 2 * tc - tr + bl + 2 * bc + br;
      }
    }
  }
}

function addSobelL1Grad(pred, tgx, tgy, H, W, weight, gradOut, pgx, pgy) {
  sobelRGB(pred, H, W, pgx, pgy);
  const scale = (weight * 0.25) / (H * W * 3);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const o = (y * W + x) * 3;
      for (let c = 0; c < 3; c++) {
        const dx = pgx[o + c] - tgx[o + c];
        const dy = pgy[o + c] - tgy[o + c];
        const sx = dx > 0 ? scale : dx < 0 ? -scale : 0;
        const sy = dy > 0 ? scale : dy < 0 ? -scale : 0;
        if (sx === 0 && sy === 0) continue;
        // Scatter adjoint of 3x3 Sobel kernels
        const ym = y - 1, yp = y + 1, xm = x - 1, xp = x + 1;
        if (ym >= 0) {
          if (xm >= 0) gradOut[(ym * W + xm) * 3 + c] += -sx - sy;
          gradOut[(ym * W + x) * 3 + c] += -2 * sy;
          if (xp < W) gradOut[(ym * W + xp) * 3 + c] += sx - sy;
        }
        if (xm >= 0) gradOut[(y * W + xm) * 3 + c] += -2 * sx;
        if (xp < W) gradOut[(y * W + xp) * 3 + c] += 2 * sx;
        if (yp < H) {
          if (xm >= 0) gradOut[(yp * W + xm) * 3 + c] += -sx + sy;
          gradOut[(yp * W + x) * 3 + c] += 2 * sy;
          if (xp < W) gradOut[(yp * W + xp) * 3 + c] += sx + sy;
        }
      }
    }
  }
}

function avgPoolRGB(src, H, W, k, dst) {
  const H2 = (H / k) | 0;
  const W2 = (W / k) | 0;
  const inv = 1.0 / (k * k);
  for (let y = 0; y < H2; y++) {
    for (let x = 0; x < W2; x++) {
      let r = 0, g = 0, b = 0;
      for (let dy = 0; dy < k; dy++) {
        const py = y * k + dy;
        for (let dx = 0; dx < k; dx++) {
          const o = (py * W + (x * k + dx)) * 3;
          r += src[o]; g += src[o + 1]; b += src[o + 2];
        }
      }
      const doff = (y * W2 + x) * 3;
      dst[doff] = r * inv;
      dst[doff + 1] = g * inv;
      dst[doff + 2] = b * inv;
    }
  }
}

class AdamParam {
  constructor(data, lr) {
    this.data = data;
    this.grad = new Float32Array(data.length);
    this.m = new Float32Array(data.length);
    this.v = new Float32Array(data.length);
    this.lr = lr;
    this.t = 0;
  }
  step() {
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const bc1 = 1.0 - Math.pow(b1, this.t);
    const bc2 = 1.0 - Math.pow(b2, this.t);
    const stepSize = this.lr / bc1;
    const invSqrtBc2 = 1.0 / Math.sqrt(bc2);
    const d = this.data, g = this.grad, m = this.m, v = this.v;
    for (let i = 0; i < d.length; i++) {
      const gi = g[i];
      const mi = b1 * m[i] + (1 - b1) * gi;
      const vi = b2 * v[i] + (1 - b2) * gi * gi;
      m[i] = mi;
      v[i] = vi;
      d[i] -= stepSize * mi / (Math.sqrt(vi) * invSqrtBc2 + eps);
    }
  }
}

function initStageStrokes(target, base, H, W, nStrokes, stageName, seed, weightMap) {
  const errWork = new Float32Array(H * W);
  for (let i = 0; i < H * W; i++) {
    const o = i * 3;
    const e = (Math.abs(target[o] - base[o]) + Math.abs(target[o + 1] - base[o + 1]) + Math.abs(target[o + 2] - base[o + 2])) / 3.0;
    errWork[i] = weightMap ? e * weightMap[i] : e;
  }

  const gray = rgbToGray(target, H, W);
  const { gx, gy } = sobelGray(gray, H, W);
  const edgeMag = new Float32Array(H * W);
  let emax = 1e-4;
  for (let i = 0; i < H * W; i++) {
    const m = Math.hypot(gx[i], gy[i]);
    edgeMag[i] = m;
    if (m > emax) emax = m;
  }
  const edgeBoost = new Float32Array(H * W);
  for (let i = 0; i < H * W; i++) edgeBoost[i] = 0.2 + 2.5 * (edgeMag[i] / emax);

  const rng = makeRng(seed);
  const radMap = { broad: 9.0, mid: 4.5, fine: 2.4, micro: 1.2 };
  const rad = radMap[stageName];
  const rWin = Math.ceil(3.5 * rad);
  const ksz = 2 * rWin + 1;
  const gaussDamp = new Float32Array(ksz * ksz);
  for (let dy = -rWin; dy <= rWin; dy++) {
    for (let dx = -rWin; dx <= rWin; dx++) {
      gaussDamp[(dy + rWin) * ksz + (dx + rWin)] = 1.0 - 0.72 * Math.exp(-(dy * dy + dx * dx) / (2 * rad * rad));
    }
  }

  const ctrl = new Float32Array(nStrokes * 8);
  const colLogit = new Float32Array(nStrokes * 3);
  const wLogit = new Float32Array(nStrokes * 4);
  const alphaLogit = new Float32Array(nStrokes);
  const softLogit = stageName !== "micro" ? new Float32Array(nStrokes) : null;
  const pressLogit = stageName === "micro" ? new Float32Array(nStrokes) : null;

  const cdf = new Float64Array(H * W);
  const edgeCutoff = Math.floor(0.65 * nStrokes);

  for (let s = 0; s < nStrokes; s++) {
    const useEdge = (stageName === "fine" || stageName === "micro") && s < edgeCutoff;
    let total = 0;
    for (let i = 0; i < H * W; i++) {
      const v = useEdge ? errWork[i] * edgeBoost[i] : errWork[i];
      total += v * v;
      cdf[i] = total;
    }
    let yi, xi;
    if (total < 1e-8) {
      yi = Math.floor(rng() * H);
      xi = Math.floor(rng() * W);
    } else {
      const u = rng() * total;
      let lo = 0, hi = H * W - 1;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (cdf[mid] <= u) lo = mid + 1;
        else hi = mid;
      }
      yi = (lo / W) | 0;
      xi = lo - yi * W;
    }

    const x = ((xi + 0.5) * 100.0) / W;
    const y = ((yi + 0.5) * 100.0) / H;
    const ang = Math.atan2(gx[yi * W + xi], -gy[yi * W + xi]);

    let span, wl, sf, al, pr;
    if (stageName === "broad") {
      span = 12.0 + rng() * 14.0;
      wl = [-5.0, -3.0, 1.5, 1.0]; sf = 0.45; al = 0.68; pr = 1.0;
    } else if (stageName === "mid") {
      span = 4.5 + rng() * 6.5;
      wl = [-4.0, 1.5, 1.0, -5.0]; sf = 0.24; al = 0.72; pr = 1.0;
    } else if (stageName === "fine") {
      span = 1.8 + rng() * 3.4;
      wl = [1.5, 1.0, -5.0, -6.0]; sf = 0.10; al = 0.85; pr = 1.0;
    } else {
      span = 0.35 + rng() * 1.45;
      wl = [4.0, -5.0, -6.0, -6.0]; sf = 0.0; al = 0.95; pr = 0.25;
    }

    const dx = Math.cos(ang) * span * 0.5;
    const dy = Math.sin(ang) * span * 0.5;
    const co = s * 8;
    ctrl[co] = x - dx; ctrl[co + 1] = y - dy;
    ctrl[co + 2] = x - dx * 0.33; ctrl[co + 3] = y - dy * 0.33;
    ctrl[co + 4] = x + dx * 0.33; ctrl[co + 5] = y + dy * 0.33;
    ctrl[co + 6] = x + dx; ctrl[co + 7] = y + dy;

    const to = (yi * W + xi) * 3;
    colLogit[s * 3] = logit(clamp(target[to], 0.03, 0.97));
    colLogit[s * 3 + 1] = logit(clamp(target[to + 1], 0.03, 0.97));
    colLogit[s * 3 + 2] = logit(clamp(target[to + 2], 0.03, 0.97));

    wLogit[s * 4] = wl[0]; wLogit[s * 4 + 1] = wl[1]; wLogit[s * 4 + 2] = wl[2]; wLogit[s * 4 + 3] = wl[3];
    alphaLogit[s] = logit(clamp(al, 0.05, 0.97));
    if (softLogit) {
      const sCap = SOFT_MAX[stageName];
      const sfInit = stageName === "fine" ? (s < edgeCutoff ? 0.04 : 0.20) : sf;
      softLogit[s] = logit(clamp(sfInit / sCap, 0.04, 0.95));
    }
    if (pressLogit) pressLogit[s] = logit(clamp(pr, 0.10, 0.95));

    const y0 = Math.max(0, yi - rWin), y1 = Math.min(H, yi + rWin + 1);
    const x0 = Math.max(0, xi - rWin), x1 = Math.min(W, xi + rWin + 1);
    for (let py = y0; py < y1; py++) {
      const ky = py - yi + rWin;
      for (let px = x0; px < x1; px++) {
        errWork[py * W + px] *= gaussDamp[ky * ksz + (px - xi + rWin)];
      }
    }
  }

  return { ctrl, colLogit, wLogit, alphaLogit, softLogit, pressLogit };
}

function computeArcTaperSeg(pts, N, S, M, usePressure, taperSeg) {
  if (usePressure) {
    taperSeg.fill(1.0);
    return;
  }
  const dists = new Float32Array(S);
  const rFactor = new Float32Array(S);
  for (let s = 0; s < N; s++) {
    const pBase = s * S * 2;
    dists[0] = 0;
    let total = 0;
    for (let i = 0; i < M; i++) {
      const dx = pts[pBase + (i + 1) * 2] - pts[pBase + i * 2];
      const dy = pts[pBase + (i + 1) * 2 + 1] - pts[pBase + i * 2 + 1];
      total += Math.hypot(dx, dy);
      dists[i + 1] = total;
    }
    const denom = Math.max(Math.min(8.0, total / 3.0), 1e-4);
    for (let i = 0; i < S; i++) {
      const edge = Math.min(dists[i], total - dists[i]);
      const tap = 0.3 + 0.7 * clamp(edge / denom, 0.0, 1.0);
      rFactor[i] = 0.2 + 0.8 * tap;
    }
    for (let m = 0; m < M; m++) {
      taperSeg[s * M + m] = 0.5 * (rFactor[m] + rFactor[m + 1]);
    }
  }
}

function optimizeStage(target, base, H, W, nStrokes, steps, stageName, layerIdx, seed, weightMap, chromaCap = 1.0) {
  if (nStrokes <= 0 || steps <= 0) return { strokes: [], canvas: base };
  const S = 10, M = 9;
  const sCap = SOFT_MAX[stageName];
  const init = initStageStrokes(target, base, H, W, nStrokes, stageName, seed, weightMap);
  const lrC = { broad: 1.2, mid: 0.9, fine: 0.65, micro: 0.4 }[stageName];

  const pCtrl = new AdamParam(init.ctrl, lrC);
  const pCol = new AdamParam(init.colLogit, 0.14);
  const pAlp = new AdamParam(init.alphaLogit, 0.14);
  const pW = stageName !== "micro" ? new AdamParam(init.wLogit, 0.15) : null;
  const pSoft = init.softLogit ? new AdamParam(init.softLogit, 0.12) : null;
  const pPress = init.pressLogit ? new AdamParam(init.pressLogit, 0.15) : null;

  const wMasks = {
    broad: [-1e4, -1e4, 0, 0],
    mid: [-1e4, 0, 0, -1e4],
    fine: [0, 0, -1e4, -1e4],
    micro: [0, -1e4, -1e4, -1e4],
  }[stageName];
  const wTable = [0.5, 1.5, 3.5, 10.0];

  const usePressure = stageName === "micro";
  const taperSeg = new Float32Array(nStrokes * M);

  // Precompute pooled target & Sobel target gradients
  const H4 = (H / 4) | 0, W4 = (W / 4) | 0;
  const tPool = new Float32Array(H4 * W4 * 3);
  const pPool = new Float32Array(H4 * W4 * 3);
  avgPoolRGB(target, H, W, 4, tPool);

  const useEdgeLoss = stageName === "fine" || stageName === "micro";
  const H2 = (H / 2) | 0, W2 = (W / 2) | 0;
  let tgx1, tgy1, pgx1, pgy1, tHalf, pHalf, tgx2, tgy2, pgx2, pgy2, gradHalf, edgeMagFine;
  if (useEdgeLoss) {
    tgx1 = new Float32Array(H * W * 3); tgy1 = new Float32Array(H * W * 3);
    pgx1 = new Float32Array(H * W * 3); pgy1 = new Float32Array(H * W * 3);
    sobelRGB(target, H, W, tgx1, tgy1);
    tHalf = new Float32Array(H2 * W2 * 3); pHalf = new Float32Array(H2 * W2 * 3);
    avgPoolRGB(target, H, W, 2, tHalf);
    tgx2 = new Float32Array(H2 * W2 * 3); tgy2 = new Float32Array(H2 * W2 * 3);
    pgx2 = new Float32Array(H2 * W2 * 3); pgy2 = new Float32Array(H2 * W2 * 3);
    sobelRGB(tHalf, H2, W2, tgx2, tgy2);
    gradHalf = new Float32Array(H2 * W2 * 3);
    if (stageName === "fine") {
      edgeMagFine = new Float32Array(H * W);
      let emMax = 1e-4;
      for (let i = 0; i < H * W; i++) {
        const o = i * 3;
        const m = (
          Math.hypot(tgx1[o], tgy1[o]) +
          Math.hypot(tgx1[o + 1], tgy1[o + 1]) +
          Math.hypot(tgx1[o + 2], tgy1[o + 2])
        ) / 3.0;
        edgeMagFine[i] = m;
        if (m > emMax) emMax = m;
      }
      const invEm = 1.0 / emMax;
      for (let i = 0; i < H * W; i++) edgeMagFine[i] *= invEm;
    }
  }

  // Reusable working buffers
  const cPts = new Float32Array(nStrokes * 8);
  const pts = new Float32Array(nStrokes * S * 2);
  const wmArr = new Float32Array(nStrokes * 3);
  const wnArr = new Float32Array(nStrokes * 3);
  const colsRaw = new Float32Array(nStrokes * 3);
  const cols = new Float32Array(nStrokes * 3);
  const colScale = new Float32Array(nStrokes);
  const alps = new Float32Array(nStrokes);
  const softs = new Float32Array(nStrokes);
  const rads = new Float32Array(nStrokes);
  const probs = new Float32Array(nStrokes * 4);
  const rSeg = new Float32Array(nStrokes * M);

  const pred = new Float32Array(H * W * 3);
  const gradCanvas = new Float32Array(H * W * 3);
  const gradPts = new Float32Array(nStrokes * S * 2);
  const gradRSeg = new Float32Array(nStrokes * M);
  const gradColors = new Float32Array(nStrokes * 3);
  const gradAlphas = new Float32Array(nStrokes);
  const gradSofts = new Float32Array(nStrokes);

  const nTilesX = Math.ceil(W / TILE_SZ);
  const nTilesY = Math.ceil(H / TILE_SZ);
  const tileStrokes = Array.from({ length: nTilesX * nTilesY }, () => []);
  const sp = Array.from({ length: nStrokes }, () => ({
    r0: 1, sharp: 16, dsharpDsoft: 0, centerOp: 1, effAlpha: 1,
    ix0: 0, ix1: 0, iy0: 0, iy1: 0,
    ax: new Float32Array(M), ay: new Float32Array(M),
    abx: new Float32Array(M), aby: new Float32Array(M),
    ab2Raw: new Float32Array(M), invAb2: new Float32Array(M),
    rsRaw: new Float32Array(M), invRs: new Float32Array(M),
  }));

  const coarseW = useEdgeLoss ? 0.12 : 0.25;
  const edgeW = stageName === "micro" ? 0.6 : 0.45;
  const foldW = useEdgeLoss ? 0.006 : 0.008;
  const clampChroma = chromaCap < 0.20;
  const invPix3 = 1.0 / (H * W * 3);
  const invPool3 = coarseW / (16.0 * H4 * W4 * 3);

  for (let step = 0; step < steps; step++) {
    // 1. Parameter transforms
    for (let i = 0; i < nStrokes * 8; i++) cPts[i] = clamp(pCtrl.data[i], 0.5, 99.5);
    for (let i = 0; i < nStrokes; i++) {
      const o = i * 3;
      const r = sigmoid(pCol.data[o]);
      const g = sigmoid(pCol.data[o + 1]);
      const b = sigmoid(pCol.data[o + 2]);
      colsRaw[o] = r; colsRaw[o + 1] = g; colsRaw[o + 2] = b;
      if (clampChroma) {
        const mx = Math.max(r, g, b);
        const mn = Math.min(r, g, b);
        const ch = mx - mn;
        if (ch > chromaCap && ch > 1e-6) {
          const sc = chromaCap / ch;
          const lum = (r + g + b) / 3.0;
          cols[o] = clamp(lum + (r - lum) * sc, 0, 1);
          cols[o + 1] = clamp(lum + (g - lum) * sc, 0, 1);
          cols[o + 2] = clamp(lum + (b - lum) * sc, 0, 1);
          colScale[i] = sc;
        } else {
          cols[o] = r; cols[o + 1] = g; cols[o + 2] = b;
          colScale[i] = 1.0;
        }
      } else {
        cols[o] = r; cols[o + 1] = g; cols[o + 2] = b;
        colScale[i] = 1.0;
      }

      alps[i] = sigmoid(pAlp.data[i]);
      softs[i] = pSoft ? sCap * sigmoid(pSoft.data[i]) : 0.0;
      if (usePressure) {
        const pv = 0.08 + 0.85 * sigmoid(pPress.data[i]);
        rads[i] = 0.5 * (0.2 + 0.8 * pv);
      } else {
        let mx = -1e9, argm = 0;
        for (let k = 0; k < 4; k++) {
          const v = pW.data[i * 4 + k] + wMasks[k];
          if (v > mx) { mx = v; argm = k; }
        }
        let esum = 0;
        for (let k = 0; k < 4; k++) {
          const e = Math.exp(pW.data[i * 4 + k] + wMasks[k] - mx);
          probs[i * 4 + k] = e;
          esum += e;
        }
        for (let k = 0; k < 4; k++) probs[i * 4 + k] /= esum;
        rads[i] = wTable[argm]; // STE forward uses hard argmax
      }
    }

    // 2. Catmull-Rom + Arc-length Taper + Differentiable Rasterizer Forward
    catmullRomForward(cPts, nStrokes, pts, wmArr, wnArr);
    computeArcTaperSeg(pts, nStrokes, S, M, usePressure, taperSeg);
    for (let i = 0; i < nStrokes; i++) {
      const ri = rads[i];
      for (let m = 0; m < M; m++) rSeg[i * M + m] = ri * taperSeg[i * M + m];
    }
    renderStrokesForward(nStrokes, M, H, W, pts, rSeg, cols, alps, softs, base, pred, sp, tileStrokes, nTilesX, nTilesY);

    // 3. Loss gradients w.r.t. pred -> gradCanvas
    for (let i = 0; i < H * W; i++) {
      const w = (weightMap ? weightMap[i] : 1.0) * invPix3;
      const o = i * 3;
      const d0 = pred[o] - target[o];
      const d1 = pred[o + 1] - target[o + 1];
      const d2 = pred[o + 2] - target[o + 2];
      gradCanvas[o] = d0 > 0 ? w : d0 < 0 ? -w : 0;
      gradCanvas[o + 1] = d1 > 0 ? w : d1 < 0 ? -w : 0;
      gradCanvas[o + 2] = d2 > 0 ? w : d2 < 0 ? -w : 0;
    }

    avgPoolRGB(pred, H, W, 4, pPool);
    for (let y = 0; y < H4; y++) {
      for (let x = 0; x < W4; x++) {
        const po = (y * W4 + x) * 3;
        const g0 = pPool[po] > tPool[po] ? invPool3 : pPool[po] < tPool[po] ? -invPool3 : 0;
        const g1 = pPool[po + 1] > tPool[po + 1] ? invPool3 : pPool[po + 1] < tPool[po + 1] ? -invPool3 : 0;
        const g2 = pPool[po + 2] > tPool[po + 2] ? invPool3 : pPool[po + 2] < tPool[po + 2] ? -invPool3 : 0;
        for (let dy = 0; dy < 4; dy++) {
          const py = y * 4 + dy;
          for (let dx = 0; dx < 4; dx++) {
            const o = (py * W + (x * 4 + dx)) * 3;
            gradCanvas[o] += g0;
            gradCanvas[o + 1] += g1;
            gradCanvas[o + 2] += g2;
          }
        }
      }
    }

    if (useEdgeLoss) {
      addSobelL1Grad(pred, tgx1, tgy1, H, W, edgeW * 0.65, gradCanvas, pgx1, pgy1);
      avgPoolRGB(pred, H, W, 2, pHalf);
      gradHalf.fill(0);
      addSobelL1Grad(pHalf, tgx2, tgy2, H2, W2, edgeW * 0.35, gradHalf, pgx2, pgy2);
      for (let y = 0; y < H2; y++) {
        for (let x = 0; x < W2; x++) {
          const ho = (y * W2 + x) * 3;
          const g0 = gradHalf[ho] * 0.25, g1 = gradHalf[ho + 1] * 0.25, g2 = gradHalf[ho + 2] * 0.25;
          for (let dy = 0; dy < 2; dy++) {
            const py = y * 2 + dy;
            for (let dx = 0; dx < 2; dx++) {
              const o = (py * W + (x * 2 + dx)) * 3;
              gradCanvas[o] += g0;
              gradCanvas[o + 1] += g1;
              gradCanvas[o + 2] += g2;
            }
          }
        }
      }
    }

    // 4. Backward through Rasterizer + Catmull-Rom
    renderStrokesBackward(
      nStrokes, M, H, W, pts, rSeg, cols, alps, softs, base, gradCanvas,
      gradPts, gradRSeg, gradColors, gradAlphas, gradSofts,
      sp, tileStrokes, nTilesX, nTilesY
    );
    catmullRomBackward(gradPts, wmArr, wnArr, nStrokes, pCtrl.grad);

    // Curvature regularization: 1e-4 * mean((p2 - 2*p1 + p0)^2)
    const curvScale = (2.0 * 1e-4) / (nStrokes * 4);
    const foldScale = (2.0 * foldW) / nStrokes;
    for (let s = 0; s < nStrokes; s++) {
      const co = s * 8;
      for (let k = 0; k < 2; k++) {
        for (let d = 0; d < 2; d++) {
          const i0 = co + k * 2 + d, i1 = co + (k + 1) * 2 + d, i2 = co + (k + 2) * 2 + d;
          const diff = cPts[i2] - 2 * cPts[i1] + cPts[i0];
          const g = diff * curvScale;
          pCtrl.grad[i0] += g;
          pCtrl.grad[i1] -= 2 * g;
          pCtrl.grad[i2] += g;
        }
      }
      // Anti-foldback penalty: foldW * (mean(relu(-cos01)^2) + mean(relu(-cos12)^2))
      for (let k = 0; k < 2; k++) {
        const i0 = co + k * 2, i1 = co + (k + 1) * 2, i2 = co + (k + 2) * 2;
        const ax = cPts[i1] - cPts[i0], ay = cPts[i1 + 1] - cPts[i0 + 1];
        const bx = cPts[i2] - cPts[i1], by = cPts[i2 + 1] - cPts[i1 + 1];
        const na = Math.max(Math.hypot(ax, ay), 1e-3);
        const nb = Math.max(Math.hypot(bx, by), 1e-3);
        const uax = ax / na, uay = ay / na;
        const ubx = bx / nb, uby = by / nb;
        const cos = uax * ubx + uay * uby;
        if (cos < 0) {
          const gCos = foldScale * cos; // negative
          const gax = gCos * (ubx - cos * uax) / na;
          const gay = gCos * (uby - cos * uay) / na;
          const gbx = gCos * (uax - cos * ubx) / nb;
          const gby = gCos * (uay - cos * uby) / nb;
          pCtrl.grad[i0] -= gax; pCtrl.grad[i0 + 1] -= gay;
          pCtrl.grad[i1] += gax - gbx; pCtrl.grad[i1 + 1] += gay - gby;
          pCtrl.grad[i2] += gbx; pCtrl.grad[i2 + 1] += gby;
        }
      }
    }
    // Zero grad where ctrl was clamped
    for (let i = 0; i < nStrokes * 8; i++) {
      if ((pCtrl.data[i] <= 0.5 && pCtrl.grad[i] > 0) || (pCtrl.data[i] >= 99.5 && pCtrl.grad[i] < 0)) {
        pCtrl.grad[i] = 0;
      }
    }

    // Edge-adaptive fine softness regularization: keep edge strokes crisp, shading strokes soft
    if (stageName === "fine" && edgeMagFine) {
      const fineSoftScale = 0.025 / nStrokes;
      for (let i = 0; i < nStrokes; i++) {
        const co = i * 8;
        const mx = 0.25 * (cPts[co] + cPts[co + 2] + cPts[co + 4] + cPts[co + 6]);
        const my = 0.25 * (cPts[co + 1] + cPts[co + 3] + cPts[co + 5] + cPts[co + 7]);
        const ix = clamp(Math.floor((mx * (W - 1)) / 99.5), 0, W - 1);
        const iy = clamp(Math.floor((my * (H - 1)) / 99.5), 0, H - 1);
        gradSofts[i] += fineSoftScale * edgeMagFine[iy * W + ix];
      }
    }

    // Chain rule through sigmoids / chroma clamp / STE softmax
    for (let i = 0; i < nStrokes; i++) {
      const o = i * 3;
      let g0 = gradColors[o], g1 = gradColors[o + 1], g2 = gradColors[o + 2];
      const sc = colScale[i];
      if (sc < 1.0) {
        const gMean = (g0 + g1 + g2) / 3.0;
        g0 = gMean + (g0 - gMean) * sc;
        g1 = gMean + (g1 - gMean) * sc;
        g2 = gMean + (g2 - gMean) * sc;
      }
      pCol.grad[o] = g0 * colsRaw[o] * (1.0 - colsRaw[o]);
      pCol.grad[o + 1] = g1 * colsRaw[o + 1] * (1.0 - colsRaw[o + 1]);
      pCol.grad[o + 2] = g2 * colsRaw[o + 2] * (1.0 - colsRaw[o + 2]);

      pAlp.grad[i] = gradAlphas[i] * alps[i] * (1.0 - alps[i]);
      if (pSoft) {
        const sigS = softs[i] / sCap;
        pSoft.grad[i] = gradSofts[i] * sCap * sigS * (1.0 - sigS);
      }

      let dL_drad = 0;
      for (let m = 0; m < M; m++) dL_drad += gradRSeg[i * M + m] * taperSeg[i * M + m];

      if (usePressure) {
        const spv = sigmoid(pPress.data[i]);
        pPress.grad[i] = dL_drad * 0.4 * 0.85 * spv * (1.0 - spv);
      } else {
        let dot = 0;
        for (let k = 0; k < 4; k++) dot += probs[i * 4 + k] * wTable[k];
        for (let k = 0; k < 4; k++) {
          pW.grad[i * 4 + k] = dL_drad * probs[i * 4 + k] * (wTable[k] - dot);
        }
      }
    }

    // 5. Adam step
    pCtrl.step();
    pCol.step();
    pAlp.step();
    if (pW) pW.step();
    if (pSoft) pSoft.step();
    if (pPress) pPress.step();
  }

  // Final forward pass & export strokes
  const wIdxOut = new Int32Array(nStrokes);
  for (let i = 0; i < nStrokes * 8; i++) cPts[i] = clamp(pCtrl.data[i], 0.5, 99.5);
  for (let i = 0; i < nStrokes; i++) {
    const o = i * 3;
    const r = sigmoid(pCol.data[o]);
    const g = sigmoid(pCol.data[o + 1]);
    const b = sigmoid(pCol.data[o + 2]);
    if (clampChroma) {
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b), ch = mx - mn;
      if (ch > chromaCap && ch > 1e-6) {
        const sc = chromaCap / ch;
        const lum = (r + g + b) / 3.0;
        cols[o] = clamp(lum + (r - lum) * sc, 0, 1);
        cols[o + 1] = clamp(lum + (g - lum) * sc, 0, 1);
        cols[o + 2] = clamp(lum + (b - lum) * sc, 0, 1);
      } else {
        cols[o] = r; cols[o + 1] = g; cols[o + 2] = b;
      }
    } else {
      cols[o] = r; cols[o + 1] = g; cols[o + 2] = b;
    }

    alps[i] = sigmoid(pAlp.data[i]);
    softs[i] = pSoft ? sCap * sigmoid(pSoft.data[i]) : 0.0;
    if (usePressure) {
      const pv = 0.08 + 0.85 * sigmoid(pPress.data[i]);
      rads[i] = 0.5 * (0.2 + 0.8 * pv);
      wIdxOut[i] = 0;
    } else {
      let mx = -1e9, argm = 0;
      for (let k = 0; k < 4; k++) {
        const v = pW.data[i * 4 + k] + wMasks[k];
        if (v > mx) { mx = v; argm = k; }
      }
      wIdxOut[i] = argm;
      rads[i] = wTable[argm];
    }
  }
  catmullRomForward(cPts, nStrokes, pts, wmArr, wnArr);
  computeArcTaperSeg(pts, nStrokes, S, M, usePressure, taperSeg);
  for (let i = 0; i < nStrokes; i++) {
    const ri = rads[i];
    for (let m = 0; m < M; m++) rSeg[i * M + m] = ri * taperSeg[i * M + m];
  }
  renderStrokesForward(nStrokes, M, H, W, pts, rSeg, cols, alps, softs, base, pred, sp, tileStrokes, nTilesX, nTilesY);
  for (let i = 0; i < pred.length; i++) pred[i] = clamp(pred[i], 0, 1);

  const strokes = [];
  const minLen = stageName === "micro" ? 0.12 : 0.4;
  for (let i = 0; i < nStrokes; i++) {
    const co = i * 8;
    const spPts = [
      [Math.round(cPts[co] * 100) / 100, Math.round(cPts[co + 1] * 100) / 100],
      [Math.round(cPts[co + 2] * 100) / 100, Math.round(cPts[co + 3] * 100) / 100],
      [Math.round(cPts[co + 4] * 100) / 100, Math.round(cPts[co + 5] * 100) / 100],
      [Math.round(cPts[co + 6] * 100) / 100, Math.round(cPts[co + 7] * 100) / 100],
    ];
    let length = 0;
    for (let k = 0; k < 3; k++) {
      length += Math.hypot(spPts[k + 1][0] - spPts[k][0], spPts[k + 1][1] - spPts[k][1]);
    }
    if (length < minLen || alps[i] < 0.08) continue;
    const st = {
      color: rgbToHex(cols[i * 3], cols[i * 3 + 1], cols[i * 3 + 2]),
      weight: stageName === "micro" ? 1 : DISCRETE_WEIGHTS[wIdxOut[i]],
      brush: "curved",
      points: spPts,
      layer: layerIdx,
    };
    if (usePressure) {
      const pv = Math.round((0.08 + 0.85 * sigmoid(pPress.data[i])) * 100) / 100;
      st.pressure = [pv, pv, pv, pv];
    }
    if (softs[i] >= 0.08) st.softness = Math.round(softs[i] * 100) / 100;
    if (alps[i] <= 0.95) st.opacity = Math.round(alps[i] * 100) / 100;
    strokes.push(st);
  }
  return { strokes, canvas: pred };
}

/**
 * Pure-brushstroke 4-stage differentiable vectorizer (browser/Node ES module).
 *
 * @param {Float32Array} rgbFloat - RGB image in [0, 1], shape [H * W * 3]
 * @param {number} H - image height (e.g. 384)
 * @param {number} W - image width (e.g. 384)
 * @param {object} opts - optional config & callbacks: { onStrokes, onProgress, seed, nBroad, broadSteps, ... }
 */
export function vectorizeImageDiff(rgbFloat, H, W, opts = {}) {
  const t0 = performance.now();
  const cfg = {
    nBroad: opts.nBroad ?? 100,
    broadSteps: opts.broadSteps ?? 50,
    nMid: opts.nMid ?? 180,
    midSteps: opts.midSteps ?? 55,
    nFine: opts.nFine ?? 240,
    fineSteps: opts.fineSteps ?? 55,
    nMicro: opts.nMicro ?? 380,
    microSteps: opts.microSteps ?? 65,
    microRes: opts.microRes ?? 256,
    focalBoost: opts.focalBoost ?? 1.8,
    seed: opts.seed ?? 42,
  };
  const onStrokes = opts.onStrokes || null;
  const onProgress = opts.onProgress || null;
  const mRes = cfg.microRes;

  const target128 = resizeAreaRGB(rgbFloat, H, W, 128, 128);
  const target192 = resizeAreaRGB(rgbFloat, H, W, 192, 192);
  const targetMicro = resizeAreaRGB(rgbFloat, H, W, mRes, mRes);

  const tgtChroma = new Float32Array(mRes * mRes);
  for (let i = 0; i < mRes * mRes; i++) {
    const o = i * 3;
    tgtChroma[i] = Math.max(targetMicro[o], targetMicro[o + 1], targetMicro[o + 2]) -
      Math.min(targetMicro[o], targetMicro[o + 1], targetMicro[o + 2]);
  }
  const chromaCap = quantileOf(tgtChroma, 0.995) * 1.10;

  const depth128 = computePseudoDepth(target128, 128, 128);
  const focal128 = computeFocalWeight(target128, 128, 128, Math.max(0, cfg.focalBoost - 0.4));
  const focal192 = computeFocalWeight(target192, 192, 192, cfg.focalBoost + 0.2);
  const focalMicro = computeFocalWeight(targetMicro, mRes, mRes, cfg.focalBoost);

  // Median background color
  const rs = new Float32Array(128 * 128);
  const gs = new Float32Array(128 * 128);
  const bs = new Float32Array(128 * 128);
  for (let i = 0; i < 128 * 128; i++) {
    rs[i] = target128[i * 3];
    gs[i] = target128[i * 3 + 1];
    bs[i] = target128[i * 3 + 2];
  }
  const bgR = medianOf(rs), bgG = medianOf(gs), bgB = medianOf(bs);
  const bgHex = rgbToHex(bgR, bgG, bgB);

  let cur128 = new Float32Array(128 * 128 * 3);
  for (let i = 0; i < 128 * 128; i++) {
    cur128[i * 3] = bgR; cur128[i * 3 + 1] = bgG; cur128[i * 3 + 2] = bgB;
  }

  const allStrokes = [];

  // Layer 0: Adaptive horizon/gradient base
  const l0 = fitLayer0Background(target128, depth128, 128, 128);
  for (const f of l0) {
    allStrokes.push(f);
    rasterizeHorizonFillInplace(cur128, 128, 128, f);
  }
  if (onStrokes && l0.length) onStrokes(l0, "Layer 0: Horizon base");

  // Stage 1: Broad soft washes @ 128
  if (onProgress) onProgress("Stage 1/4: Optimizing broad soft washes...");
  const r1 = optimizeStage(target128, cur128, 128, 128, cfg.nBroad, cfg.broadSteps, "broad", 0, cfg.seed + 10, focal128, chromaCap);
  cur128 = r1.canvas;
  allStrokes.push(...r1.strokes);
  if (onStrokes && r1.strokes.length) onStrokes(r1.strokes, "Stage 1/4: Broad soft washes");

  // Stage 2: Mid soft-blended brushwork @ 128
  if (onProgress) onProgress("Stage 2/4: Optimizing mid glazed brushwork...");
  const r2 = optimizeStage(target128, cur128, 128, 128, cfg.nMid, cfg.midSteps, "mid", 1, cfg.seed + 20, focal128, chromaCap);
  cur128 = r2.canvas;
  allStrokes.push(...r2.strokes);
  if (onStrokes && r2.strokes.length) onStrokes(r2.strokes, "Stage 2/4: Mid glazed brushwork");

  // Stage 3: Fine feathered brushwork @ 192
  if (onProgress) onProgress("Stage 3/4: Optimizing fine feathered brushwork...");
  let cur192 = resizeBilinearRGB(cur128, 128, 128, 192, 192);
  const r3 = optimizeStage(target192, cur192, 192, 192, cfg.nFine, cfg.fineSteps, "fine", 2, cfg.seed + 30, focal192, chromaCap);
  cur192 = r3.canvas;
  allStrokes.push(...r3.strokes);
  if (onStrokes && r3.strokes.length) onStrokes(r3.strokes, "Stage 3/4: Fine feathered brushwork");

  // Stage 4: Micro tiny-dab focal liner @ mRes
  if (onProgress) onProgress("Stage 4/4: Optimizing micro focal liner...");
  let curMicro = resizeBilinearRGB(cur192, 192, 192, mRes, mRes);
  const r4 = optimizeStage(targetMicro, curMicro, mRes, mRes, cfg.nMicro, cfg.microSteps, "micro", 2, cfg.seed + 40, focalMicro, chromaCap);
  curMicro = r4.canvas;
  allStrokes.push(...r4.strokes);
  if (onStrokes && r4.strokes.length) onStrokes(r4.strokes, "Stage 4/4: Micro focal liner");

  const dt = (performance.now() - t0) / 1000;
  let mse = 0;
  for (let i = 0; i < targetMicro.length; i++) {
    const d = targetMicro[i] - curMicro[i];
    mse += d * d;
  }
  mse /= targetMicro.length;
  const approxPsnr = -10 * Math.log10(mse + 1e-12);

  return {
    doc: { version: 1, background: bgHex, strokes: allStrokes },
    stats: {
      time_s: Math.round(dt * 100) / 100,
      n_strokes: allStrokes.length,
      n_broad: r1.strokes.length,
      n_mid: r2.strokes.length,
      n_fine: r3.strokes.length,
      n_micro: r4.strokes.length,
      approx_psnr: Math.round(approxPsnr * 100) / 100,
    },
  };
}
