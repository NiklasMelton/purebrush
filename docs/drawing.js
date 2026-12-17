// The drawing document is independent of the DOM, the village, and model inference.
// The first eight entries are the original palette and keep their exact values.
export const colors = Object.freeze({
  ink: '#26342e', green: '#39975b', blue: '#397aca', yellow: '#f4c74c',
  red: '#d84943', pink: '#e18ba8', brown: '#925d3d', white: '#ffffff',
  black: '#111111', grey: '#8a8f8c', orange: '#ec8a33', purple: '#7b4fa8',
  teal: '#2f9a98', navy: '#20345e', sky: '#8cc4ec', olive: '#7d8a3a',
  tan: '#d3b48a', cream: '#f6ecd0', gold: '#d9a521', maroon: '#7c2733',
});
export const colorAliases = Object.freeze({
  gray: 'grey', violet: 'purple', cyan: 'teal', beige: 'tan', crimson: 'red', silver: 'grey', indigo: 'navy',
});
export const shades = Object.freeze({ light: ['#ffffff', 0.45], pale: ['#ffffff', 0.7], dark: ['#000000', 0.4] });
export const weights = Object.freeze([1, 3, 7, 20]);
export const paper = '#fffdf6';
export const brushes = Object.freeze(['line', 'curved']);
// Strokes may name a depth layer. Rendering draws every layer-0 stroke, then layer 1, then layer 2,
// each in painting order, so later work on a back layer never covers a layer in front of it.
export const layers = Object.freeze(['background', 'midground', 'foreground']);

export function layeredStrokes(strokes) {
  return strokes.map((stroke, i) => [stroke.layer ?? 0, i, stroke])
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(([, , stroke]) => stroke);
}

const hexPattern = /^#(?:[0-9a-f]{3}|[0-9a-f]{6})$/i;

function mix(hex, toward, amount) {
  const channel = (h, i) => parseInt(h.slice(1 + 2 * i, 3 + 2 * i), 16);
  return '#' + [0, 1, 2].map(i => Math.round(channel(hex, i) + (channel(toward, i) - channel(hex, i)) * amount)
    .toString(16).padStart(2, '0')).join('');
}

// Turns a color name such as "blue", "light-grey", "dark green" or "#7a8a99" into the
// canonical stored form, or returns undefined.
export function normalizeColor(value) {
  if (typeof value !== 'string') return undefined;
  const text = value.trim().toLowerCase();
  if (hexPattern.test(text)) {
    return text.length === 4 ? '#' + [...text.slice(1)].map(c => c + c).join('') : text;
  }
  const parts = text.split(/[\s_-]+/);
  if (parts.length > 2) return undefined;
  const base = colorAliases[parts.at(-1)] ?? parts.at(-1);
  if (!Object.hasOwn(colors, base)) return undefined;
  if (parts.length === 1) return base;
  return Object.hasOwn(shades, parts[0]) ? `${parts[0]}-${base}` : undefined;
}

export function colorHex(value) {
  const color = normalizeColor(value);
  if (color === undefined) throw new Error(`Unknown color "${value}".`);
  if (color.startsWith('#')) return color;
  const [shade, base] = color.includes('-') ? color.split('-') : [undefined, color];
  return shade ? mix(colors[base], ...shades[shade]) : colors[base];
}

export function colorHelp() {
  return `Colors: ${Object.keys(colors).join(', ')}. ` +
    `Prefix any color with light-, pale- or dark- (for example light-blue, dark-green), ` +
    `or give an exact hex color such as #7a8a99.`;
}

export function validateDrawing(doc) {
  if (doc?.version !== 1 || !Array.isArray(doc.strokes) || doc.strokes.length > 4096) {
    throw new Error('Expected a version 1 drawing with at most 4096 strokes.');
  }
  for (const [i, s] of doc.strokes.entries()) {
    const fail = message => {
      throw new Error(doc.strokes.length > 1 ? `Stroke ${i + 1}: ${message}` : message[0].toUpperCase() + message.slice(1));
    };
    if (!s || typeof s !== 'object') fail('expected a stroke object.');
    if (normalizeColor(s.color) === undefined) {
      fail(`unknown color "${s.color}". ${colorHelp()}`);
    }
    const isFill = s.brush === 'fill';
    if (isFill) {
      if (s.weight !== undefined) fail('a fill takes no width.');
      if (s.pressure !== undefined) fail('a fill takes no pressure.');
      if (!Array.isArray(s.points) || s.points.length < 3 || s.points.length > 8192) {
        fail('a fill needs at least 3 corner points.');
      }
    } else {
      if (!weights.includes(s.weight)) fail(`width ${s.weight} is not available. Use one of ${weights.join(', ')}.`);
      if (!Array.isArray(s.points) || s.points.length < 1 || s.points.length > 8192) {
        fail('expected between 1 and 8192 points.');
      }
    }
    const bad = s.points.find(p => !(Array.isArray(p) && p.length === 2 &&
      p.every(n => Number.isFinite(n) && n >= 0 && n <= 100)));
    if (bad) fail(`point ${JSON.stringify(bad)} is outside the paper. Use x and y from 0 to 100.`);
    if (s.brush !== undefined && !isFill && !brushes.includes(s.brush)) fail(`unknown brush "${s.brush}".`);
    if (s.layer !== undefined && !(Number.isInteger(s.layer) && s.layer >= 0 && s.layer < layers.length)) {
      fail(`layer must be 0, 1 or 2 (${layers.join(', ')}).`);
    }
    if (s.softness !== undefined && (!Number.isFinite(s.softness) || s.softness < 0 || s.softness > 1)) {
      fail('softness must be between 0 and 1.');
    }
    if (s.gradient !== undefined && (!isFill || normalizeColor(s.gradient?.to) === undefined ||
        !gradientDirections.includes(s.gradient?.dir))) {
      fail(`a gradient needs a fill, a known "to" color and a direction (${gradientDirections.join(', ')}).`);
    }
    if (s.opacity !== undefined && (!Number.isFinite(s.opacity) || s.opacity <= 0 || s.opacity > 1)) {
      fail('opacity must be above 0 and at most 1.');
    }
    if (s.pressure !== undefined && (s.brush !== 'curved' || !Array.isArray(s.pressure) ||
        s.pressure.length !== s.points.length ||
        !s.pressure.every(n => Number.isFinite(n) && n >= 0 && n <= 1))) {
      fail('pressure needs the curved brush and one value from 0 to 1 per point.');
    }
  }
  return doc;
}

const round = n => Math.round(n * 1000) / 1000;

function curvedStroke({ color, weight, points, pressure }) {
  const knots = [];
  for (const [i, [x, y]] of points.entries()) {
    const previous = knots.at(-1);
    const p = pressure?.[i] ?? 1;
    if (previous?.x === x && previous?.y === y) previous.p = p;
    else knots.push({ x, y, p });
  }
  const first = knots[0];
  const radius = p => weight * (0.2 + 0.8 * p) / 2;
  const circle = (x, y, r) => `<circle cx="${round(x)}" cy="${round(y)}" r="${round(r)}" fill="${colorHex(color)}"/>`;
  if (knots.length === 1) return circle(first.x, first.y, radius(first.p));

  const closed = first.x === knots.at(-1).x && first.y === knots.at(-1).y;
  const samples = [first];
  for (let i = 0; i + 1 < knots.length; i++) {
    const a = knots[i - 1] ?? (closed ? knots.at(-2) : first);
    const b = knots[i], c = knots[i + 1];
    const d = knots[i + 2] ?? (closed ? knots[1] : c);
    const length = Math.hypot(c.x - b.x, c.y - b.y);
    const steps = Math.ceil(length / 1.5);
    for (let j = 1; j <= steps; j++) {
      const t = j / steps;
      const interpolate = axis => {
        // Limit tangents to the local segment scale to handle unevenly spaced input.
        const m = (c[axis] - a[axis]) * length / (length + Math.hypot(b.x - a.x, b.y - a.y));
        const n = (d[axis] - b[axis]) * length / (length + Math.hypot(d.x - c.x, d.y - c.y));
        return b[axis] + t * (m + t * (3 * (c[axis] - b[axis]) - 2 * m - n +
          t * (2 * (b[axis] - c[axis]) + m + n)));
      };
      samples.push({ x:interpolate('x'), y:interpolate('y'), p:b.p + t * (c.p - b.p) });
    }
  }
  let distance = 0;
  const distances = samples.map((point, i) => {
    if (i) distance += Math.hypot(point.x - samples[i - 1].x, point.y - samples[i - 1].y);
    return distance;
  });
  const left = [], right = [];
  const radii = samples.map(({ p }, i) => {
    const edge = Math.min(distances[i], distance - distances[i]);
    const taper = closed || pressure ? 1 : 0.3 + 0.7 * Math.min(1, edge / Math.min(8, distance / 3));
    return radius(p * taper);
  });
  for (const [i, point] of samples.entries()) {
    const previous = samples[i - 1] ?? (closed ? samples.at(-2) : point);
    const next = samples[i + 1] ?? (closed ? samples[1] : point);
    const dx = next.x - previous.x, dy = next.y - previous.y;
    const scale = radii[i] / (Math.hypot(dx, dy) || 1);
    left.push(`${round(point.x - dy * scale)},${round(point.y + dx * scale)}`);
    right.push(`${round(point.x + dy * scale)},${round(point.y - dx * scale)}`);
  }
  const paint = `<polygon points="${left.concat(right.reverse()).join(' ')}" fill="${colorHex(color)}"/>`;
  if (closed) return paint;
  const last = samples.at(-1);
  return paint + circle(first.x, first.y, radii[0]) + circle(last.x, last.y, radii.at(-1));
}

function strokeShape({ color, weight, points, brush, pressure }) {
  if (brush === 'curved') return curvedStroke({ color, weight, points, pressure });
  if (points.length === 1) {
    const [x, y] = points[0];
    return `<circle cx="${x}" cy="${y}" r="${weight / 2}" fill="${colorHex(color)}"/>`;
  }
  return `<polyline points="${points.map(p => p.join(',')).join(' ')}" fill="none" stroke="${colorHex(color)}" stroke-width="${weight}" stroke-linecap="round" stroke-linejoin="round"/>`;
}

// A fill may fade from its color to a second one across the shape: down, up, left, right, or out from the center.
export const gradientDirections = ['down', 'up', 'left', 'right', 'out'];
const gradientEnds = { down:[0, 0, 0, 1], up:[0, 1, 0, 0], right:[0, 0, 1, 0], left:[1, 0, 0, 0] };

function gradientPaint(color, { to, dir }) {
  const [from, end] = [colorHex(color), colorHex(to)];
  const id = `g${from}${end}${dir}`.replace(/#/g, '');
  const stops = `<stop offset="0" stop-color="${from}"/><stop offset="1" stop-color="${end}"/>`;
  const def = dir === 'out'
    ? `<radialGradient id="${id}" cx="0.5" cy="0.5" r="0.5">${stops}</radialGradient>`
    : `<linearGradient id="${id}" x1="${gradientEnds[dir][0]}" y1="${gradientEnds[dir][1]}" x2="${gradientEnds[dir][2]}" y2="${gradientEnds[dir][3]}">${stops}</linearGradient>`;
  return { defs:`<defs>${def}</defs>`, paint:`url(#${id})` };
}

// A filled polygon. Soft fills stack outlined copies whose outlines narrow
// layer by layer, so the interior keeps full coverage and the edge feathers outward.
function fillSvg({ color, points, softness = 0, gradient }) {
  const outline = points.map(([x, y]) => `${round(x)},${round(y)}`).join(' ');
  const { defs, paint } = gradient ? gradientPaint(color, gradient) : { defs:'', paint:colorHex(color) };
  const hex = paint;
  if (!softness) return `${defs}<polygon points="${outline}" fill="${hex}"/>`;
  const layers = 12;
  const feather = 2 + 10 * softness;
  const centerOpacity = 1 - 0.55 * softness;
  const layerOpacity = round(1 - (1 - centerOpacity) ** (1 / layers));
  let spray = '';
  for (let i = 0; i < layers; i++) {
    const width = round(2 * feather * (1 - i / layers));
    spray += `<polygon points="${outline}" fill="${hex}" stroke="${hex}" stroke-width="${width}" ` +
      `stroke-linejoin="round" opacity="${layerOpacity}"/>`;
  }
  return defs + spray;
}

// A stroke with opacity paints a flat, see-through layer: the whole mark is grouped so overlaps
// inside it do not darken.
export function strokeSvg(stroke) {
  if (stroke.opacity !== undefined && stroke.opacity < 1) {
    const { opacity, ...solid } = stroke;
    return `<g opacity="${round(opacity)}">${strokeSvg(solid)}</g>`;
  }
  if (stroke.brush === 'fill') return fillSvg(stroke);
  if (!stroke.softness) return strokeShape(stroke);
  // Build a spray from concentric outlines. At maximum softness, each pass
  // lays a translucent center with a gradual falloff well outside the core.
  const layers = 16;
  const centerOpacity = 1 - 0.55 * stroke.softness;
  let previousOpacity = 0;
  let spray = '';
  for (let i = 1; i <= layers; i++) {
    const distance = 1 - i / layers;
    const opacity = centerOpacity * (1 - distance * distance) ** 3;
    const layerOpacity = round((opacity - previousOpacity) / (1 - previousOpacity));
    previousOpacity = opacity;
    const spread = 1 + 1.2 * stroke.softness * (2 * distance - 1);
    const weight = stroke.weight * Math.max(0.08, spread);
    if (layerOpacity > 0) spray += `<g opacity="${layerOpacity}">${strokeShape({ ...stroke, weight })}</g>`;
  }
  return spray;
}

export function drawingSvg(doc, { brush } = {}) {
  validateDrawing(doc);
  const marks = layeredStrokes(doc.strokes).map(stroke =>
    strokeSvg(brush && stroke.brush !== 'fill' ? { ...stroke, brush } : stroke));
  return `<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400" viewBox="0 0 100 100"><rect width="100" height="100" fill="${paper}"/>${marks.join('')}</svg>`;
}
