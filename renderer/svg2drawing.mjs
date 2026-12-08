import fs from 'node:fs';
import { createRequire } from 'node:module';
import { createInterface } from 'node:readline';
import { validateDrawing, drawingSvg, weights, normalizeColor } from './drawing.js';

const sharp = createRequire(import.meta.url)('sharp');

const matMul = (m1, m2) => [
  m1[0] * m2[0] + m1[2] * m2[1],
  m1[1] * m2[0] + m1[3] * m2[1],
  m1[0] * m2[2] + m1[2] * m2[3],
  m1[1] * m2[2] + m1[3] * m2[3],
  m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
  m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
];
const applyMat = (m, [x, y]) => [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];

function parseTransform(str) {
  let m = [1, 0, 0, 1, 0, 0];
  if (!str) return m;
  const re = /(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)/g;
  for (const match of str.matchAll(re)) {
    const fn = match[1];
    const args = match[2].trim().split(/[\s,]+/).filter(Boolean).map(Number);
    let t = [1, 0, 0, 1, 0, 0];
    if (fn === 'matrix' && args.length >= 6) t = args.slice(0, 6);
    else if (fn === 'translate') t = [1, 0, 0, 1, args[0] ?? 0, args[1] ?? 0];
    else if (fn === 'scale') t = [args[0] ?? 1, 0, 0, args[1] ?? args[0] ?? 1, 0, 0];
    else if (fn === 'rotate') {
      const a = (args[0] ?? 0) * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
      const cx = args[1] ?? 0, cy = args[2] ?? 0;
      t = [c, s, -s, c, cx - c * cx + s * cy, cy - s * cx - c * cy];
    } else if (fn === 'skewX') t = [1, 0, Math.tan((args[0] ?? 0) * Math.PI / 180), 1, 0, 0];
    else if (fn === 'skewY') t = [1, Math.tan((args[0] ?? 0) * Math.PI / 180), 0, 1, 0, 0];
    m = matMul(m, t);
  }
  return m;
}

const CSS_COLORS = {
  black:'#000000', white:'#ffffff', red:'#ff0000', green:'#008000', blue:'#0000ff',
  yellow:'#ffff00', cyan:'#00ffff', magenta:'#ff00ff', gray:'#808080', grey:'#808080',
  orange:'#ffa500', purple:'#800080', pink:'#ffc0cb', brown:'#a52a2a', navy:'#000080',
  teal:'#008080', olive:'#808000', maroon:'#800000', gold:'#ffd700', silver:'#c0c0c0',
  skyblue:'#87ceeb', darkblue:'#00008b', lightblue:'#add8e6', coral:'#ff7f50',
  crimson:'#dc143c', indigo:'#4b0082', tan:'#d2b48c', wheat:'#f5deb3', ivory:'#fffff0',
  khaki:'#f0e68c', forestgreen:'#228b22', slategray:'#708090', midnightblue:'#191970',
  lime:'#00ff00', aqua:'#00ffff', fuchsia:'#ff00ff', darkgray:'#a9a9a9', lightgray:'#d3d3d3',
};

function parseCssColor(val) {
  if (!val || val === 'none' || val === 'transparent') return null;
  val = val.trim().toLowerCase();
  if (val.startsWith('#')) {
    if (val.length === 4) return '#' + [...val.slice(1)].map(c => c + c).join('');
    if (val.length === 9) return val.slice(0, 7);
    return /^#[0-9a-f]{6}$/.test(val) ? val : null;
  }
  const rgb = /^rgba?\(\s*([0-9.]+%?)\s*[, ]\s*([0-9.]+%?)\s*[, ]\s*([0-9.]+%?)/.exec(val);
  if (rgb) {
    const ch = s => s.endsWith('%') ? Math.round(parseFloat(s) * 2.55) : Math.round(parseFloat(s));
    return '#' + [1, 2, 3].map(i => Math.max(0, Math.min(255, ch(rgb[i]))).toString(16).padStart(2, '0')).join('');
  }
  if (CSS_COLORS[val]) return CSS_COLORS[val];
  if (normalizeColor(val)) return val;
  return null;
}

function parseAttributes(str) {
  const attrs = {};
  const re = /([:\w-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  for (const m of str.matchAll(re)) attrs[m[1]] = m[2] ?? m[3] ?? '';
  if (attrs.style) {
    for (const part of attrs.style.split(';')) {
      const idx = part.indexOf(':');
      if (idx > 0) {
        const k = part.slice(0, idx).trim(), v = part.slice(idx + 1).trim();
        if (k && v && attrs[k] === undefined) attrs[k] = v;
      }
    }
  }
  return attrs;
}

function parseXml(xml) {
  xml = xml.replace(/<!--[\s\S]*?-->/g, '').replace(/<\?[\s\S]*?\?>/g, '').replace(/<!DOCTYPE[\s\S]*?>/gi, '');
  const root = { tag: 'ROOT', attrs: {}, children: [] };
  const stack = [root];
  const tagRe = /<(\/?)([:\w-]+)([^>]*?)(\/?)>/g;
  for (const m of xml.matchAll(tagRe)) {
    const [, closing, rawTag, attrStr, selfClose] = m;
    const tag = rawTag.includes(':') ? rawTag.split(':').at(-1) : rawTag;
    if (closing) {
      if (stack.length > 1) stack.pop();
    } else {
      const node = { tag, attrs: parseAttributes(attrStr), children: [] };
      stack.at(-1).children.push(node);
      if (!selfClose) stack.push(node);
    }
  }
  return root.children.find(c => c.tag === 'svg') || root.children[0];
}

function arcToCubicBeziers(x1, y1, rx, ry, phiDeg, largeArc, sweep, x2, y2) {
  if (x1 === x2 && y1 === y2) return [];
  rx = Math.abs(rx); ry = Math.abs(ry);
  if (rx === 0 || ry === 0) return [[x2, y2]];
  const phi = phiDeg * Math.PI / 180;
  const cosP = Math.cos(phi), sinP = Math.sin(phi);
  const dx = (x1 - x2) / 2, dy = (y1 - y2) / 2;
  const x1p = cosP * dx + sinP * dy, y1p = -sinP * dx + cosP * dy;
  let rx2 = rx * rx, ry2 = ry * ry, x1p2 = x1p * x1p, y1p2 = y1p * y1p;
  const lam = x1p2 / rx2 + y1p2 / ry2;
  if (lam > 1) { const s = Math.sqrt(lam); rx *= s; ry *= s; rx2 = rx * rx; ry2 = ry * ry; }
  const sign = (largeArc === sweep) ? -1 : 1;
  const num = Math.max(0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2);
  const den = rx2 * y1p2 + ry2 * x1p2;
  const coef = sign * Math.sqrt(den ? num / den : 0);
  const cxp = coef * (rx * y1p / ry), cyp = coef * (-ry * x1p / rx);
  const cx = cosP * cxp - sinP * cyp + (x1 + x2) / 2;
  const cy = sinP * cxp + cosP * cyp + (y1 + y2) / 2;
  const vecAngle = (ux, uy, vx, vy) => {
    const dot = ux * vx + uy * vy;
    const len = Math.hypot(ux, uy) * Math.hypot(vx, vy) || 1;
    let ang = Math.acos(Math.max(-1, Math.min(1, dot / len)));
    if (ux * vy - uy * vx < 0) ang = -ang;
    return ang;
  };
  const theta1 = vecAngle(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry);
  let dTheta = vecAngle((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry);
  if (!sweep && dTheta > 0) dTheta -= 2 * Math.PI;
  if (sweep && dTheta < 0) dTheta += 2 * Math.PI;
  const segs = Math.min(16, Math.max(1, Math.ceil(Math.abs(dTheta) / (Math.PI / 2))));
  if (!Number.isFinite(segs)) return [];
  const delta = dTheta / segs;
  const out = [];
  for (let i = 0; i < segs; i++) {
    const t1 = theta1 + i * delta, t2 = t1 + delta;
    const alpha = Math.sin(delta) * (Math.sqrt(4 + 3 * Math.tan(delta / 2) ** 2) - 1) / 3;
    const p1 = [Math.cos(t1), Math.sin(t1)], p2 = [Math.cos(t2), Math.sin(t2)];
    const c1 = [p1[0] - alpha * p1[1], p1[1] + alpha * p1[0]];
    const c2 = [p2[0] + alpha * p2[1], p2[1] - alpha * p2[0]];
    const mapPt = ([ux, uy]) => [
      cx + cosP * (rx * ux) - sinP * (ry * uy),
      cy + sinP * (rx * ux) + cosP * (ry * uy),
    ];
    out.push([mapPt(c1), mapPt(c2), mapPt(p2)]);
  }
  return out;
}

function sampleCubic(p0, p1, p2, p3, steps = 8) {
  const pts = [];
  for (let i = 1; i <= steps; i++) {
    const t = i / steps, mt = 1 - t;
    pts.push([
      mt**3*p0[0] + 3*mt**2*t*p1[0] + 3*mt*t**2*p2[0] + t**3*p3[0],
      mt**3*p0[1] + 3*mt**2*t*p1[1] + 3*mt*t**2*p2[1] + t**3*p3[1],
    ]);
  }
  return pts;
}

function sampleQuad(p0, p1, p2, steps = 6) {
  const pts = [];
  for (let i = 1; i <= steps; i++) {
    const t = i / steps, mt = 1 - t;
    pts.push([mt*mt*p0[0] + 2*mt*t*p1[0] + t*t*p2[0], mt*mt*p0[1] + 2*mt*t*p1[1] + t*t*p2[1]]);
  }
  return pts;
}

function parsePathD(d) {
  const tokens = d.match(/[a-zA-Z]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/g) || [];
  let i = 0, cmd = '', cx = 0, cy = 0, sx = 0, sy = 0, lastCtrl = null, lastCmd = '';
  const subpaths = [];
  let cur = null;
  const nextNum = () => Number(tokens[i++]);
  const isCmd = t => /^[a-zA-Z]$/.test(t);

  let guard = 0;
  const maxGuard = tokens.length * 2 + 16;
  while (i < tokens.length && guard++ < maxGuard) {
    if (isCmd(tokens[i])) cmd = tokens[i++];
    else if (cmd === 'M') cmd = 'L';
    else if (cmd === 'm') cmd = 'l';
    if (!cmd) { i++; continue; }

    const rel = cmd === cmd.toLowerCase();
    const C = cmd.toUpperCase();
    if (C === 'M') {
      const x = nextNum() + (rel ? cx : 0), y = nextNum() + (rel ? cy : 0);
      cur = { points: [[x, y]], closed: false };
      subpaths.push(cur);
      cx = sx = x; cy = sy = y; lastCtrl = null;
    } else if (!cur) {
      i++;
    } else if (C === 'L') {
      const x = nextNum() + (rel ? cx : 0), y = nextNum() + (rel ? cy : 0);
      cur.points.push([x, y]); cx = x; cy = y; lastCtrl = null;
    } else if (C === 'H') {
      const x = nextNum() + (rel ? cx : 0);
      cur.points.push([x, cy]); cx = x; lastCtrl = null;
    } else if (C === 'V') {
      const y = nextNum() + (rel ? cy : 0);
      cur.points.push([cx, y]); cy = y; lastCtrl = null;
    } else if (C === 'C') {
      const x1 = nextNum() + (rel ? cx : 0), y1 = nextNum() + (rel ? cy : 0);
      const x2 = nextNum() + (rel ? cx : 0), y2 = nextNum() + (rel ? cy : 0);
      const x = nextNum() + (rel ? cx : 0), y = nextNum() + (rel ? cy : 0);
      cur.points.push(...sampleCubic([cx, cy], [x1, y1], [x2, y2], [x, y], 8));
      lastCtrl = [x2, y2]; cx = x; cy = y;
    } else if (C === 'S') {
      const [x1, y1] = (lastCmd === 'C' || lastCmd === 'S') && lastCtrl ? [2*cx - lastCtrl[0], 2*cy - lastCtrl[1]] : [cx, cy];
      const x2 = nextNum() + (rel ? cx : 0), y2 = nextNum() + (rel ? cy : 0);
      const x = nextNum() + (rel ? cx : 0), y = nextNum() + (rel ? cy : 0);
      cur.points.push(...sampleCubic([cx, cy], [x1, y1], [x2, y2], [x, y], 8));
      lastCtrl = [x2, y2]; cx = x; cy = y;
    } else if (C === 'Q') {
      const x1 = nextNum() + (rel ? cx : 0), y1 = nextNum() + (rel ? cy : 0);
      const x = nextNum() + (rel ? cx : 0), y = nextNum() + (rel ? cy : 0);
      cur.points.push(...sampleQuad([cx, cy], [x1, y1], [x, y], 6));
      lastCtrl = [x1, y1]; cx = x; cy = y;
    } else if (C === 'T') {
      const [x1, y1] = (lastCmd === 'Q' || lastCmd === 'T') && lastCtrl ? [2*cx - lastCtrl[0], 2*cy - lastCtrl[1]] : [cx, cy];
      const x = nextNum() + (rel ? cx : 0), y = nextNum() + (rel ? cy : 0);
      cur.points.push(...sampleQuad([cx, cy], [x1, y1], [x, y], 6));
      lastCtrl = [x1, y1]; cx = x; cy = y;
    } else if (C === 'A') {
      const rx = nextNum(), ry = nextNum(), rot = nextNum(), large = nextNum(), sweep = nextNum();
      const x = nextNum() + (rel ? cx : 0), y = nextNum() + (rel ? cy : 0);
      for (const seg of arcToCubicBeziers(cx, cy, rx, ry, rot, large, sweep, x, y)) {
        if (seg.length === 2) cur.points.push(seg);
        else cur.points.push(...sampleCubic(cur.points.at(-1), seg[0], seg[1], seg[2], 6));
      }
      cx = x; cy = y; lastCtrl = null;
    } else if (C === 'Z') {
      cur.closed = true;
      cx = sx; cy = sy; lastCtrl = null;
    } else {
      i++;
    }
    lastCmd = C;
  }
  return subpaths;
}

function rdp(pts, eps) {
  if (pts.length < 3) return pts;
  let maxD = 0, idx = 0;
  const [x1, y1] = pts[0], [x2, y2] = pts.at(-1);
  const dx = x2 - x1, dy = y2 - y1, len2 = dx * dx + dy * dy;
  for (let i = 1; i < pts.length - 1; i++) {
    const t = len2 ? Math.max(0, Math.min(1, ((pts[i][0] - x1) * dx + (pts[i][1] - y1) * dy) / len2)) : 0;
    const d = Math.hypot(pts[i][0] - (x1 + t * dx), pts[i][1] - (y1 + t * dy));
    if (d > maxD) { maxD = d; idx = i; }
  }
  if (maxD > eps) {
    return [...rdp(pts.slice(0, idx + 1), eps).slice(0, -1), ...rdp(pts.slice(idx), eps)];
  }
  return [pts[0], pts.at(-1)];
}

function polyArea(pts) {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % pts.length];
    a += x1 * y2 - x2 * y1;
  }
  return Math.abs(a) / 2;
}

export function transpileSvgToDrawing(svgXml, { rdpEps = 0.18, maxStrokes = 500 } = {}) {
  const svg = parseXml(svgXml);
  if (!svg || svg.tag !== 'svg') throw new Error('No root <svg>');
  const vb = (svg.attrs.viewBox || '').trim().split(/[\s,]+/).filter(Boolean).map(Number);
  const w = parseFloat(svg.attrs.width) || (vb.length === 4 ? vb[2] : 100);
  const h = parseFloat(svg.attrs.height) || (vb.length === 4 ? vb[3] : 100);
  const [vx, vy, vw, vh] = (vb.length === 4 && vb[2] > 0 && vb[3] > 0) ? vb : [0, 0, w || 100, h || 100];
  const scale = 100 / Math.max(vw, vh);
  const ox = (100 - vw * scale) / 2 - vx * scale;
  const oy = (100 - vh * scale) / 2 - vy * scale;
  const rootMat = [scale, 0, 0, scale, ox, oy];

  const gradients = {};
  const stats = { clipPath: 0, mask: 0, filter: 0, text: 0, image: 0, compoundHoles: 0 };

  function collectDefs(node) {
    if (node.tag === 'linearGradient' || node.tag === 'radialGradient') {
      const id = node.attrs.id;
      const stops = node.children.filter(c => c.tag === 'stop').map(s => ({
        color: parseCssColor(s.attrs['stop-color']),
      })).filter(s => s.color);
      if (id && stops.length >= 2) {
        if (node.tag === 'radialGradient') {
          gradients[id] = { from: stops[0].color, to: stops.at(-1).color, dir: 'out' };
        } else {
          const x1 = parseFloat(node.attrs.x1 ?? 0), y1 = parseFloat(node.attrs.y1 ?? 0);
          const x2 = parseFloat(node.attrs.x2 ?? 1), y2 = parseFloat(node.attrs.y2 ?? 0);
          const dx = x2 - x1, dy = y2 - y1;
          const dir = Math.abs(dy) >= Math.abs(dx) ? (dy >= 0 ? 'down' : 'up') : (dx >= 0 ? 'right' : 'left');
          gradients[id] = { from: stops[0].color, to: stops.at(-1).color, dir };
        }
      }
    }
    for (const c of node.children) collectDefs(c);
  }
  collectDefs(svg);

  const rawMarks = [];
  function walk(node, mat, style) {
    if (['defs', 'title', 'desc', 'metadata', 'style'].includes(node.tag)) return;
    if (node.tag === 'clipPath') { stats.clipPath++; return; }
    if (node.tag === 'mask') { stats.mask++; return; }
    if (node.tag === 'filter') { stats.filter++; return; }
    if (node.tag === 'text') { stats.text++; return; }
    if (node.tag === 'image') { stats.image++; return; }
    if (node.attrs['clip-path']) stats.clipPath++;
    if (node.attrs.mask) stats.mask++;
    if (node.attrs.filter) stats.filter++;

    const nextMat = matMul(mat, parseTransform(node.attrs.transform));
    const nextStyle = {
      fill: node.attrs.fill ?? style.fill,
      stroke: node.attrs.stroke ?? style.stroke,
      strokeWidth: node.attrs['stroke-width'] ?? style.strokeWidth,
      opacity: (style.opacity ?? 1) * (node.attrs.opacity !== undefined ? Number(node.attrs.opacity) : 1),
      fillOpacity: node.attrs['fill-opacity'] !== undefined ? Number(node.attrs['fill-opacity']) : style.fillOpacity,
      strokeOpacity: node.attrs['stroke-opacity'] !== undefined ? Number(node.attrs['stroke-opacity']) : style.strokeOpacity,
    };

    let subpaths = null;
    if (node.tag === 'path' && node.attrs.d) subpaths = parsePathD(node.attrs.d);
    else if (node.tag === 'rect') {
      const x = Number(node.attrs.x || 0), y = Number(node.attrs.y || 0);
      const rw = Number(node.attrs.width || 0), rh = Number(node.attrs.height || 0);
      if (rw > 0 && rh > 0) subpaths = [{ points: [[x, y], [x + rw, y], [x + rw, y + rh], [x, y + rh]], closed: true }];
    } else if (node.tag === 'polygon' || node.tag === 'polyline') {
      const nums = (node.attrs.points || '').trim().split(/[\s,]+/).filter(Boolean).map(Number);
      const pts = [];
      for (let i = 0; i + 1 < nums.length; i += 2) pts.push([nums[i], nums[i + 1]]);
      if (pts.length >= 2) subpaths = [{ points: pts, closed: node.tag === 'polygon' }];
    } else if (node.tag === 'line') {
      subpaths = [{ points: [[Number(node.attrs.x1 || 0), Number(node.attrs.y1 || 0)], [Number(node.attrs.x2 || 0), Number(node.attrs.y2 || 0)]], closed: false }];
    } else if (node.tag === 'circle' || node.tag === 'ellipse') {
      const cx = Number(node.attrs.cx || 0), cy = Number(node.attrs.cy || 0);
      const rx = Number(node.attrs.rx ?? node.attrs.r ?? 0), ry = Number(node.attrs.ry ?? node.attrs.r ?? 0);
      if (rx > 0 && ry > 0) {
        const pts = [];
        for (let k = 0; k < 28; k++) {
          const a = 2 * Math.PI * k / 28;
          pts.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a)]);
        }
        subpaths = [{ points: pts, closed: true }];
      }
    }

    if (subpaths && rawMarks.length < maxStrokes) {
      const mapClamp = p => {
        const [x, y] = applyMat(nextMat, p);
        return [Math.round(Math.max(0, Math.min(100, x)) * 100) / 100, Math.round(Math.max(0, Math.min(100, y)) * 100) / 100];
      };
      const fillVal = nextStyle.fill === undefined ? '#000000' : nextStyle.fill;
      const gradMatch = /^url\(#([^)]+)\)/.exec(fillVal || '');
      const grad = gradMatch ? gradients[gradMatch[1]] : null;
      const fillColor = grad ? grad.from : parseCssColor(fillVal);
      const fillOp = Math.max(0.05, Math.min(1, nextStyle.opacity * (nextStyle.fillOpacity ?? 1)));

      if (fillColor) {
        const closedSubs = subpaths.filter(s => s.points.length >= 3);
        if (closedSubs.length > 1) stats.compoundHoles += closedSubs.length - 1;
        for (const sub of closedSubs) {
          let pts = rdp(sub.points.map(mapClamp), rdpEps);
          if (pts.length > 3 && pts[0][0] === pts.at(-1)[0] && pts[0][1] === pts.at(-1)[1]) pts = pts.slice(0, -1);
          if (pts.length >= 3 && polyArea(pts) > 0.15) {
            rawMarks.push({
              brush: 'fill', color: fillColor, points: pts, area: polyArea(pts),
              ...(fillOp < 0.99 ? { opacity: Math.round(fillOp * 100) / 100 } : {}),
              ...(grad ? { gradient: { to: grad.to, dir: grad.dir } } : {}),
            });
          }
        }
      }

      const strokeColor = parseCssColor(nextStyle.stroke);
      if (strokeColor) {
        const matScale = Math.sqrt(Math.abs(nextMat[0] * nextMat[3] - nextMat[1] * nextMat[2]));
        const sw = (parseFloat(nextStyle.strokeWidth) || 1) * matScale;
        const weight = [...weights].sort((a, b) => Math.abs(a - sw) - Math.abs(b - sw))[0];
        const strokeOp = Math.max(0.05, Math.min(1, nextStyle.opacity * (nextStyle.strokeOpacity ?? 1)));
        for (const sub of subpaths) {
          let pts = sub.points.map(mapClamp);
          if (sub.closed && pts.length >= 3) pts.push(pts[0]);
          pts = rdp(pts, rdpEps);
          if (pts.length >= 2) {
            rawMarks.push({
              brush: pts.length <= 2 ? 'line' : 'curved',
              color: strokeColor, weight, points: pts, area: 0,
              ...(strokeOp < 0.99 ? { opacity: Math.round(strokeOp * 100) / 100 } : {}),
            });
          }
        }
      }
    }
    for (const c of node.children) walk(c, nextMat, nextStyle);
  }

  walk(svg, rootMat, { fill: '#000000', stroke: 'none', strokeWidth: 1, opacity: 1, fillOpacity: 1, strokeOpacity: 1 });
  if (rawMarks.length === 0) throw new Error('Zero drawable marks');

  let maxLayer = 0;
  const strokes = rawMarks.slice(0, maxStrokes).map((m, idx) => {
    const frac = idx / Math.max(1, rawMarks.length);
    let cand = 1;
    if (m.brush === 'fill' && m.area > 1800 && frac < 0.4) cand = 0;
    else if (m.brush !== 'fill' || (m.area < 120 && frac > 0.65)) cand = 2;
    maxLayer = Math.max(maxLayer, cand);
    const { area, ...clean } = m;
    return { ...clean, layer: maxLayer };
  });

  const doc = { version: 1, strokes };
  validateDrawing(doc);
  return { doc, stats };
}

// CLI modes:
//   --render-json IN.json OUT.png     (validate + render drawing.js JSON via sharp)
//   --render-worker                   (persistent JSONL stdin worker: {doc, out_png} -> {ok})
//   --batch-jsonl                     (read JSONL {id, orig_svg, flat_svg, out_orig_png, out_djs_png, out_json} from stdin)
if (process.argv.includes('--render-json')) {
  const i = process.argv.indexOf('--render-json');
  const doc = JSON.parse(fs.readFileSync(process.argv[i + 1], 'utf8'));
  const svg = drawingSvg(doc);
  await sharp(Buffer.from(svg)).resize(400, 400).png().toFile(process.argv[i + 2]);
} else if (process.argv.includes('--render-worker')) {
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.trim()) continue;
    try {
      const req = JSON.parse(line);
      const svg = drawingSvg(req.doc);
      await sharp(Buffer.from(svg)).resize(400, 400).png().toFile(req.out_png);
      console.log('{"ok":true}');
    } catch (err) {
      console.log(JSON.stringify({ ok: false, error: err.message }));
    }
  }
} else if (process.argv.includes('--batch-jsonl')) {
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.trim()) continue;
    const req = JSON.parse(line);
    const t0 = performance.now();
    try {
      const { doc, stats } = transpileSvgToDrawing(req.flat_svg || req.orig_svg);
      const djsSvg = drawingSvg(doc);
      if (req.out_json) fs.writeFileSync(req.out_json, JSON.stringify(doc));
      if (req.out_djs_png) {
        await sharp(Buffer.from(djsSvg)).resize(400, 400).png().toFile(req.out_djs_png);
      }
      if (req.out_orig_png && req.orig_svg) {
        await sharp(Buffer.from(req.orig_svg))
          .resize(400, 400, { fit: 'contain', background: { r: 255, g: 253, b: 246, alpha: 1 } })
          .flatten({ background: '#fffdf6' })
          .png()
          .toFile(req.out_orig_png);
      }
      const nPts = doc.strokes.reduce((a, s) => a + s.points.length, 0);
      const colors = new Set(doc.strokes.map(s => s.color)).size;
      console.log(JSON.stringify({
        id: req.id, ok: true,
        ms: Math.round((performance.now() - t0) * 10) / 10,
        strokes: doc.strokes.length, points: nPts, colors,
        est_tokens: doc.strokes.length * 5 + nPts * 2,
        stats,
      }));
    } catch (err) {
      console.log(JSON.stringify({ id: req.id, ok: false, error: err.message }));
    }
  }
}
