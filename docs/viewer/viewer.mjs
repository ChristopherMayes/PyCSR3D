// ---------------------------------------------------------------------------------------------------------------
// The field of a point charge on a circle. All lengths are in units of the bending radius.
//
// This is the same calculation as sum_particles in csr3d/particles.py, and Eqs. 13 and 17-19 of docs/derivation.md.
// The equations are written such that nearly equal terms are not subtracted. tests/test_viewer.py compares the two.
// ---------------------------------------------------------------------------------------------------------------

/** 1 - sin(t)/t, 1 - (sin(t/2)/(t/2))^2, (1 - cos(t))/t, sin(t), 1 - cos(t) */
function trig(t) {
  const u = t * t;
  if (u < 0.25) {
    let g1 = 1 - (u / 42) * (1 - (u / 72) * (1 - u / 110));
    g1 = (u / 6) * (1 - (u / 20) * g1);
    let g2 = 1 - (u / 56) * (1 - (u / 90) * (1 - u / 132));
    g2 = (u / 12) * (1 - (u / 30) * g2);
    return [g1, g2, (t / 2) * (1 - g2), t * (1 - g1), (u / 2) * (1 - g2)];
  }
  const s = Math.sin(t / 2), c = Math.cos(t / 2);
  return [1 - (2 * s * c) / t, 1 - ((2 * s) / t) ** 2, (2 * s * s) / t, 2 * s * c, 2 * s * s];
}

/** Distance that the light has traveled, from s = |R(s)|. a is ahead of the source, and b outward. */
function retarded(a, b, y, ig2, beta) {
  const d2 = a * a + b * b + y * y;
  const f = (s) => {
    const [g1, g2, g3, sn, vc] = trig(beta * s);
    return [
      s * s * (ig2 + beta * beta * g2) - d2 - 2 * s * beta * (a * (1 - g1) + b * g3),
      s * (ig2 + beta * beta * g1) - beta * (a * (1 - vc) + b * sn),
    ];
  };
  const c4 = beta ** 4 / 12, c2 = ig2 - beta * beta * b, c1 = beta * a;
  let s = Math.sqrt(Math.sqrt((3 * d2) / c4));
  if (c1 > 0) s = Math.max(s, Math.cbrt((6 * c1) / c4));
  if (c2 < 0) s = Math.max(s, Math.sqrt((-3 * c2) / c4));
  else if (c2 > 0) {
    const root = Math.sqrt(c1 * c1 + c2 * d2);
    s = Math.min(s, c1 > 0 ? (c1 + root) / c2 : d2 / (root - c1));
  }
  for (let i = 0; i < 16; i++) {
    const [v, D] = f(s);
    let step = v / (2 * D);
    if (!(step < 0.75 * s)) step = 0.75 * s;
    s -= step;
    if (Math.abs(step) < 1e-8 * s) return s;
  }
  let low = Math.sqrt(d2) / (1 + beta), high = (Math.sqrt(d2) * (1 + beta)) / ig2;
  for (let i = 0; i < 60; i++) {
    s = Math.sqrt(low) * Math.sqrt(high);
    if (f(s)[0] < 0) low = s;
    else high = s;
  }
  return s;
}

/** Carlson's symmetric elliptic integrals RF(x, y, 1) and RD(x, y, 1) */
function carlson(x, y) {
  let z = 1, sum = 0, power = 1;
  let ax = x, ay = y, az = z;
  for (let i = 0; i < 40; i++) {
    const rx = Math.sqrt(ax), ry = Math.sqrt(ay), rz = Math.sqrt(az);
    const l = rx * (ry + rz) + ry * rz;
    sum += power / (rz * (az + l));
    power /= 4;
    ax = (ax + l) / 4; ay = (ay + l) / 4; az = (az + l) / 4;
    const mean = (ax + ay + az) / 3;
    if (Math.max(Math.abs(ax - mean), Math.abs(ay - mean), Math.abs(az - mean)) < 2e-3 * mean) break;
  }
  let mean = (ax + ay + az) / 3;
  let u = 1 - ax / mean, v = 1 - ay / mean, w = -u - v;
  let e2 = u * v - w * w, e3 = u * v * w;
  const rf = (1 - e2 / 10 + e3 / 14 + (e2 * e2) / 24 - (3 * e2 * e3) / 44) / Math.sqrt(mean);
  mean = (ax + ay + 3 * az) / 5;
  u = 1 - ax / mean; v = 1 - ay / mean; w = -(u + v) / 3;
  const ea = u * v, eb = w * w;
  const p2 = ea - 6 * eb, p3 = (3 * ea - 8 * eb) * w, p4 = 3 * (ea - eb) * eb, p5 = ea * eb * w;
  const series = 1 - (3 * p2) / 14 + p3 / 6 + (9 * p2 * p2) / 88 - (3 * p4) / 22 - (9 * p2 * p3) / 52 + (3 * p5) / 26;
  return [rf, 3 * sum + (power * series) / (mean * Math.sqrt(mean))];
}

/** Incomplete elliptic integrals F(phi|m) and E(phi|m) for m < 0 */
function elliptic(phi, m) {
  const turns = Math.round(phi / Math.PI);
  phi -= turns * Math.PI;
  const s = Math.sin(phi), c = Math.cos(phi);
  let [rf, rd] = carlson(c * c, 1 - m * s * s);
  let F = s * rf, E = F - (m * s * s * s * rd) / 3;
  if (turns) {
    [rf, rd] = carlson(0, 1 - m);
    F += 2 * turns * rf;
    E += 2 * turns * (rf - (m * rd) / 3);
  }
  return [F, E];
}

/**
 * The quantities at one point, for a source at the origin that moves with the relativistic factor gamma.
 *
 * x is outward from the orbit, y is up, and z is the distance ahead of the source along the orbit. The forces are per
 * unit charge in units of e/(4 pi epsilon_0 rho^2), and phi in units of e/(4 pi epsilon_0 rho).
 */
export function evaluate(x, y, z, gamma, want = "all") {
  const ig2 = 1 / (gamma * gamma), beta2 = 1 - ig2, beta = Math.sqrt(beta2);
  const q = 1 + x, r2 = x * x + y * y;
  const sz = Math.sin(z), hz = Math.sin(z / 2), vz = 2 * hz * hz, cz = 1 - vz;
  const a = q * sz, b = x - q * vz;
  const s = retarded(a, b, y, ig2, beta);
  const [g1, , g3, sth, vth] = trig(beta * s);
  const cth = 1 - vth;
  const D = s * (ig2 + beta2 * g1) - beta * (a * cth + b * sth);
  const out = { distance: s, angle: z + beta * s, phi: 1 / D };
  const all = want === "all";

  if (all || want === "Es" || want === "Fx" || want === "Fy" || want === "Fe") {
    const A = ig2 + beta2 * (a * sth - b * cth) + beta2 * vth;
    const iD = 1 / D, w = iD * iD * iD, acc = s * D * beta2;
    const Eu = w * ((a + beta * s * (vth - g1)) * A - acc * sth);
    const En = w * ((b + beta * s * (g3 - sth)) * A + acc * cth);
    const Ey = w * y * A;
    const nu = a / s + beta * (1 - g1), nn = b / s + beta * g3, ny = y / s;
    const tu = beta * cz, tn = -beta * sz;
    const du = tu > 0 ? (tn * tn) / (beta + tu) : beta - tu;
    const m = (2 * ig2 + du * du + tn * tn) / 2 + tu * beta * g1 - tn * beta * g3 - (tu * a + tn * b) / s;
    const power = tu * Eu + tn * En;
    const Fu = Eu * m + nu * power, Fn = En * m + nn * power;
    out.Es = Eu * cz - En * sz;
    out.Fx = q * (Fn * cz + Fu * sz);
    out.Fy = q * (Ey * m + ny * power);
    out.Fe = out.Fx - out.phi;
  }
  if (all || want[0] === "p") {
    const ha = Math.sin(out.angle / 2), v2 = 2 * ha * ha, s2 = Math.sin(out.angle); // 1 - cos and sin of 2 alpha
    const p = x * (2 + x), y2 = y * y, um = p - y2, up = p + y2, d = r2 + 4 * q;
    const h = ig2 + beta2 * v2; // 1 - beta^2 cos(2 alpha)
    out.ps = -(ig2 - beta2 * x + beta2 * q * v2) / (beta2 * q * D);
    if (all || want === "px" || want === "py" || want === "pe") {
      const r = Math.sqrt(r2), g = 2 * q * ig2 - beta2 * r2;
      const [F, E] = elliptic(out.angle / 2, (-4 * q) / r2);
      out.px =
        ((1 + beta2 * q) * F) / (beta2 * r) + ((um - beta2 * q * up) * E) / (beta2 * r * d) +
        (g * um * s2) / (beta2 * r2 * d * s) - (q * (x + v2) * h) / (beta * s * D) + (x * s2) / D;
      out.py =
        y * (F / r + (g * E) / (beta2 * r * d) + (2 * q * g * s2) / (beta2 * r2 * d * s) - (q * h) / (beta * s * D));
      out.pe = out.px - (2 * F) / (beta2 * r);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// The viewer
// ---------------------------------------------------------------------------------------------------------------

const QUANTITIES = {
  Fz: { group: "Force", label: "longitudinal, Es", key: "Es", unit: "e/4πε₀ρ²" },
  Fx: { group: "Force", label: "horizontal, Fx", key: "Fx", unit: "e/4πε₀ρ²" },
  Fy: { group: "Force", label: "vertical, Fy", key: "Fy", unit: "e/4πε₀ρ²", odd: true },
  Fe: { group: "Force", label: "effective horizontal, Fx − φ", key: "Fe", unit: "e/4πε₀ρ²" },
  phi: { group: "Potential", label: "scalar potential, φ", key: "phi", unit: "e/4πε₀ρ" },
  ps: { group: "Potential", label: "of the longitudinal force, ψs", key: "ps", unit: "" },
  px: { group: "Potential", label: "of the horizontal force, ψx", key: "px", unit: "", linear: true },
  py: { group: "Potential", label: "of the vertical force, ψy", key: "py", unit: "", linear: true, odd: true },
};

// h and v are the horizontal and vertical axis, and o is the third coordinate, which is set by the slider
const PLANES = {
  zx: { label: "z–x, along the orbit", h: "z", v: "x", o: "y", at: (h, v, o) => [v, o, h] },
  zy: { label: "z–y, from the side", h: "z", v: "y", o: "x", at: (h, v, o) => [o, v, h] },
  xy: { label: "x–y, across the motion", h: "x", v: "y", o: "z", at: (h, v, o) => [h, v, o] },
  top: {
    label: "from above, with the true shape of the orbit", h: "Z", v: "X", o: "y", equal: true,
    at: (h, v, o) => [Math.hypot(h, 1 + v) - 1, o, Math.atan2(h, 1 + v)],
  },
};

const LEFT = 70, RIGHT = 92, TOP = 28, BOTTOM = 48;

// Blue for negative, red for positive, and light gray in between
const STOPS = [
  [5, 48, 97], [33, 102, 172], [67, 147, 195], [146, 197, 222], [240, 240, 240],
  [244, 165, 130], [214, 96, 77], [178, 24, 43], [103, 0, 31],
];
const COLORS = new Uint8Array(3 * 1025);
for (let i = 0; i <= 1024; i++) {
  const u = (i / 1024) * (STOPS.length - 1), k = Math.min(STOPS.length - 2, Math.floor(u));
  for (let c = 0; c < 3; c++) COLORS[3 * i + c] = STOPS[k][c] + (u - k) * (STOPS[k + 1][c] - STOPS[k][c]);
}

const superscript = (n) => String(n).replace(/./g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c] ?? "⁻");
function format(v, digits = 3) {
  if (v === 0) return "0";
  if (!Number.isFinite(v)) return "–";
  const e = Math.floor(Math.log10(Math.abs(v)) + 1e-12);
  const text = e >= -2 && e < 4 ? String(+v.toPrecision(digits)) : `${+(v / 10 ** e).toPrecision(digits)}×10${superscript(e)}`;
  return text.replace("-", "−");
}

/** Round numbers between low and high */
function ticks(low, high, count) {
  const raw = (high - low) / count, base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((k) => k * base).find((k) => k >= raw);
  const out = [];
  for (let i = Math.ceil(low / step); i <= Math.floor(high / step + 1e-9); i++) out.push(i * step);
  return out;
}

function quantile(sorted, f) {
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(f * (sorted.length - 1))))];
}

// ---------------------------------------------------------------------------------------------------------------
// The 3D view: the height is the position in the color scale. The lines of the map are the texture of the surface.
// The map is from -aspect to aspect and from -1 to 1. The projection is parallel, and from straight above it is the map.
// ---------------------------------------------------------------------------------------------------------------

const TALL = 0.6;

const VERTEX = `
attribute vec3 at; attribute vec2 slope; attribute float wall;
uniform vec2 turn, tilt, fit; uniform float middle, aspect;
varying vec2 where; varying float light, side, height, steep;
void main() {
  mat2 turned = mat2(turn.x, turn.y, -turn.y, turn.x);
  vec2 p = turned * at.xy;
  gl_Position = vec4(p.x * fit.x, (p.y * tilt.y + at.z * tilt.x - middle) * fit.y, 0.2 * (p.y * tilt.x - at.z * tilt.y), 1.0);
  vec3 normal = normalize(vec3(turned * -slope, 1.0));
  light = 0.55 + 0.5 * max(0.0, dot(normal, normalize(vec3(-0.5, -0.4, 0.9))));
  where = vec2(0.5 + 0.5 * at.x / aspect, 0.5 - 0.5 * at.y);
  side = wall;
  steep = length(slope);
  height = at.z / ${TALL};
}`;

// The colors and the contours are from the height, such that they are smooth on a steep part of the surface
const FRAGMENT = `
#extension GL_OES_standard_derivatives : enable
precision highp float;
uniform sampler2D lines, colors; uniform vec2 contours;
varying vec2 where; varying float light, side, height, steep;
void main() {
  if (side > 0.0) { gl_FragColor = vec4(0.62, 0.66, 0.70, 1.0); return; }
  vec3 color = texture2D(colors, vec2(0.5 + 0.5 * height, 0.5)).rgb;
  float t = abs(height) * contours.x + contours.y, wide = fwidth(t);
  float contour = wide > 0.0 ? (1.0 - smoothstep(0.2, 0.9, abs(fract(t + 0.5) - 0.5) / wide)) * (1.0 - smoothstep(0.1, 0.3, wide)) : 0.0;
  // A line would be stretched on a steep part
  vec4 line = texture2D(lines, where) * (1.0 - smoothstep(6.0, 15.0, steep));
  gl_FragColor = vec4((color * (1.0 - 0.35 * contour) * (1.0 - line.a) + line.rgb) * light, 1.0);
}`;

/** Draws the surface on a canvas of its own. Returns null if the browser has no WebGL. */
function createSurface() {
  const canvas = document.createElement("canvas"), gl = canvas.getContext("webgl", { antialias: true });
  if (!gl || !gl.getExtension("OES_element_index_uint") || !gl.getExtension("OES_standard_derivatives")) return null;
  const program = gl.createProgram();
  for (const [kind, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  [["at", 3, 0], ["slope", 2, 12], ["wall", 1, 20]].forEach(([name, size, offset]) => {
    const place = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(place);
    gl.vertexAttribPointer(place, size, gl.FLOAT, false, 24, offset);
  });
  const uniform = (name) => gl.getUniformLocation(program, name);
  ["colors", "lines"].forEach((name, i) => {
    gl.uniform1i(uniform(name), i);
    gl.activeTexture(gl.TEXTURE0 + i);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    if (name === "colors") gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, COLORS.length / 3, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, COLORS);
  });
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  gl.enable(gl.DEPTH_TEST);
  let count = 0;

  return {
    canvas,
    /** The points of the image, and walls from its edges down to the floor */
    load({ width, height, heights }, aspect, floor) {
      const step = Math.max(1, Math.round(width / 800)), n = Math.floor((width - 1) / step) + 1, m = Math.floor((height - 1) / step) + 1;
      const dx = (2 * aspect * step) / width, dy = (2 * step) / height, edge = 2 * (n + m);
      const points = new Float32Array(6 * (n * m + 2 * edge)), order = new Uint32Array(6 * (n * m + edge));
      const H = (i, j) => heights[Math.min(m - 1, Math.max(0, j)) * step * width + Math.min(n - 1, Math.max(0, i)) * step];
      const slope = (a, b, d) => (Number.isFinite(a - b) ? (a - b) / (2 * d) : 0);
      let k = 0;
      const put = (...values) => { points.set(values, 6 * k); return k++; };
      const x = (i) => aspect * ((2 * (i * step + 0.5)) / width - 1), y = (j) => 1 - (2 * (j * step + 0.5)) / height;
      for (let j = 0; j < m; j++)
        for (let i = 0; i < n; i++, k++) {
          const q = 6 * k;
          points[q] = x(i); points[q + 1] = y(j); points[q + 2] = H(i, j);
          points[q + 3] = slope(H(i + 2, j), H(i - 2, j), 2 * dx);
          points[q + 4] = slope(H(i, j - 2), H(i, j + 2), 2 * dy);
        }
      count = 0;
      const quad = (a, b, c, d) => { for (const v of [a, b, c, b, d, c]) order[count++] = v; };
      for (let j = 0; j + 1 < m; j++)
        for (let i = 0; i + 1 < n; i++)
          if (Number.isFinite(H(i, j) + H(i + 1, j) + H(i, j + 1) + H(i + 1, j + 1))) quad(j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1);
      for (const [size, at] of [[n, (i) => [i, 0]], [n, (i) => [i, m - 1]], [m, (j) => [0, j]], [m, (j) => [n - 1, j]]])
        for (let i = 0, before = null; i < size; i++) {
          const [a, b] = at(i);
          if (!Number.isFinite(H(a, b))) { before = null; continue; }
          const now = put(x(a), y(b), H(a, b), 0, 0, 1);
          put(x(a), y(b), floor, 0, 0, 1);
          if (before !== null) quad(before, now, before + 1, now + 1);
          before = now;
        }
      gl.bufferData(gl.ARRAY_BUFFER, points, gl.DYNAMIC_DRAW);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, order.subarray(0, count), gl.DYNAMIC_DRAW);
    },
    draw(lines, width, height, aspect, { turn, tilt, fit, middle, contours }) {
      if (canvas.width !== width || canvas.height !== height) [canvas.width, canvas.height] = [width, height];
      gl.viewport(0, 0, width, height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, lines);
      gl.uniform2fv(uniform("turn"), turn);
      gl.uniform2fv(uniform("tilt"), tilt);
      gl.uniform2fv(uniform("fit"), fit);
      gl.uniform2fv(uniform("contours"), contours);
      gl.uniform1f(uniform("middle"), middle);
      gl.uniform1f(uniform("aspect"), aspect);
      gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_INT, 0);
    },
    remove: () => gl.getExtension("WEBGL_lose_context")?.loseContext(),
  };
}

const HTML = `
<style>
  .csr { font: 14px/1.4 system-ui, sans-serif; color: inherit; }
  .csr .row { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; margin: 6px 0; }
  .csr label { display: inline-flex; gap: 6px; align-items: center; }
  .csr select, .csr button, .csr input[type=number] {
    font: inherit; color: inherit; background: transparent; border: 1px solid #8a94a0; border-radius: 5px; padding: 3px 7px;
  }
  .csr select option, .csr select optgroup { color: #1f2933; background: #fff; }
  .csr button { cursor: pointer; }
  .csr button:hover { border-color: #257de0; }
  .csr input[type=number] { width: 6.5em; }
  .csr input[type=range] { width: 130px; }
  .csr canvas { display: block; width: 100%; touch-action: none; cursor: crosshair; }
  .csr canvas:focus-visible { outline: 2px solid #257de0; }
  .csr .out { min-height: 2.8em; font-variant-numeric: tabular-nums; }
  .csr .value { display: inline-block; min-width: 5em; font-variant-numeric: tabular-nums; }
</style>
<div class="csr">
  <div class="row">
    <label>Show <select name="quantity"></select></label>
    <label>Plane <select name="plane"></select></label>
  </div>
  <div class="row">
    <label>γ <input type="range" name="gamma" min="0" max="1" step="0.001" aria-label="Relativistic factor">
      <input type="number" name="gammaNumber" min="1.01" max="100000" step="any" aria-label="Relativistic factor"></label>
    <label><span class="oname"></span> <input type="range" name="offset" min="0" max="100" step="1" aria-label="Position of the plane">
      <span class="value"></span></label>
    <label>Colors <select name="scale"><option value="log">logarithmic</option><option value="linear">linear</option></select></label>
    <label><input type="checkbox" name="solid"> 3D</label>
    <label><input type="checkbox" name="equal"> Equal scales</label>
    <label><input type="checkbox" name="light" checked> Light emitted straight ahead</label>
  </div>
  <div class="row views">
    <button data-view="close">Close to the particle</button>
    <button data-view="radiation">Radiation</button>
    <button data-view="orbit">Whole orbit</button>
    <button data-zoom="0.5" aria-label="Zoom in">+</button>
    <button data-zoom="2" aria-label="Zoom out">−</button>
  </div>
  <canvas tabindex="0" role="img" aria-label="Map of the force or potential of a particle. Use the arrow keys to move, and plus and minus to zoom."></canvas>
  <div class="out" aria-live="off"></div>
</div>`;

function render({ model, el }) {
  const root = document.createElement("div");
  root.innerHTML = HTML;
  el.appendChild(root);
  const find = (s) => root.querySelector(s);
  const canvas = find("canvas"), context = canvas.getContext("2d"), out = find(".out");
  const input = Object.fromEntries([...root.querySelectorAll("[name]")].map((e) => [e.getAttribute("name"), e]));

  const option = (name, fallback) => model?.get?.(name) ?? fallback;
  const state = {
    quantity: option("quantity", "Fx"), plane: option("plane", "zx"), gamma: option("gamma", 3),
    offset: option("offset", 0), scale: option("scale", null), equal: option("equal", true), h: 0, v: 0, wh: 1, wv: 1, // center and half width
    solid: option("solid", false), turn: option("turn", -25), tilt: option("tilt", 40), // direction of the 3D view, in degrees
  };

  for (const group of ["Force", "Potential"]) {
    const e = document.createElement("optgroup");
    e.label = group;
    for (const [k, q] of Object.entries(QUANTITIES)) if (q.group === group) e.append(new Option(q.label, k));
    input.quantity.append(e);
  }
  for (const [k, p] of Object.entries(PLANES)) input.plane.append(new Option(p.label, k));

  // ------------------------------------------- State

  const scale = () => state.scale ?? (QUANTITIES[state.quantity].linear ? "linear" : "log");
  const GAMMA = [Math.log(1.05), Math.log(1e5)];

  const equal = () => state.equal || Boolean(PLANES[state.plane].equal);

  /** The natural size of the field is rho/gamma^2 across the motion, and rho/gamma^3 along it */
  function view(name) {
    if (name === "orbit") [state.plane, state.offset] = ["top", 0];
    const g = state.gamma, P = PLANES[state.plane];
    let across = 5 / g ** 2, along = 5 / g ** 3;
    // With equal scales the bend can be seen along the motion down to a distance of rho/gamma^4
    if (name === "close") [across, along] = equal() ? [0.02 / g ** 4, 0] : [2e-3 / g ** 2, 2e-3 / g ** 3];
    state.wh = P.h === "z" ? along : across;
    state.wv = name === "orbit" ? 4 : across;
    [state.h, state.v] = [0, name === "orbit" ? -1 : 0];
    update();
  }

  function sync() {
    const P = PLANES[state.plane];
    input.quantity.value = state.quantity;
    input.plane.value = state.plane;
    input.scale.value = scale();
    input.solid.checked = state.solid;
    input.equal.checked = equal();
    input.equal.disabled = Boolean(P.equal);
    input.gamma.value = (Math.log(state.gamma) - GAMMA[0]) / (GAMMA[1] - GAMMA[0]);
    if (document.activeElement !== input.gammaNumber && root.getRootNode().activeElement !== input.gammaNumber)
      input.gammaNumber.value = +state.gamma.toPrecision(4);
    input.offset.value = state.offset ? 1 + ((Math.log10(state.offset) + 12) / 12) * 99 : 0;
    find(".oname").textContent = `at ${P.o} =`;
    find(".value").textContent = state.offset ? `${format(state.offset)} ρ` : "0";
  }

  // ------------------------------------------- Calculation

  let image = null, levels = null, job = 0;
  const plotHeight = () => canvas.clientHeight - TOP - BOTTOM;
  const plotWidth = () => canvas.clientWidth - LEFT - RIGHT;

  /** The coordinates at a point of the canvas, or null if the surface is not there */
  function pointAt(px, py) {
    if (state.solid) return pick(px, py);
    return [state.h + ((2 * (px - LEFT)) / plotWidth() - 1) * state.wh, state.v - ((2 * (py - TOP)) / plotHeight() - 1) * state.wv];
  }

  function valueAt(h, v) {
    const [x, y, z] = PLANES[state.plane].at(h, v, state.offset);
    return x > -1 ? evaluate(x, y, z, state.gamma, QUANTITIES[state.quantity].key)[QUANTITIES[state.quantity].key] : NaN;
  }

  /** A coarse image immediately, and then finer ones in slices of time so that the page keeps responding */
  function update() {
    if (equal()) state.wh = (state.wv * plotWidth()) / plotHeight();
    sync();
    const id = ++job, steps = [5, 1 / Math.min(2, window.devicePixelRatio || 1)];
    let level = 0, row = 0, grid = null;
    const work = () => {
      if (id !== job || !root.isConnected) return;
      const start = performance.now();
      while (level < steps.length) {
        if (!grid) {
          const width = Math.max(2, Math.round(plotWidth() / steps[level])), height = Math.max(2, Math.round(plotHeight() / steps[level]));
          grid = { width, height, values: new Float64Array(width * height), box: [state.h, state.v, state.wh, state.wv] };
          row = 0;
        }
        for (; row < grid.height; row++) {
          if (level > 0 && performance.now() - start > 12) return void requestAnimationFrame(work);
          const v = state.v - ((2 * (row + 0.5)) / grid.height - 1) * state.wv;
          for (let i = 0; i < grid.width; i++)
            grid.values[row * grid.width + i] = valueAt(state.h + ((2 * (i + 0.5)) / grid.width - 1) * state.wh, v);
        }
        if (level === 0) levels = range(grid.values);
        image = paint(grid);
        draw();
        grid = null;
        level++;
      }
    };
    work();
  }

  /** Limits of the colors, from the values in the view */
  function range(values) {
    const finite = Array.from(values).filter(Number.isFinite);
    const sizes = finite.map(Math.abs).filter((v) => v > 0).sort((a, b) => a - b);
    if (!sizes.length) return { kind: "linear", limit: 1 };
    // Where the values hardly change, such as far from the particle, the colors are from the smallest to the largest
    const low = quantile(sizes, 0.005), high = quantile(sizes, 0.995);
    if (high < 4 * low && finite.every((v) => v > 0 === finite[0] > 0)) return { kind: "local", low, high, sign: Math.sign(finite[0]) };
    if (scale() === "linear") return { kind: "linear", limit: quantile(sizes, 0.96) };
    const top = Math.log10(quantile(sizes, 0.998)), bottom = Math.log10(quantile(sizes, 0.02));
    return { kind: "log", top, decades: Math.min(10, Math.max(2, Math.ceil(top - bottom))) };
  }

  /** From -1 to 1 */
  function position(v) {
    if (levels.kind === "linear") return Math.max(-1, Math.min(1, v / levels.limit));
    if (levels.kind === "local") {
      const { low, high, sign } = levels;
      return sign * Math.max(0, Math.min(1, high > low ? (Math.abs(v) - low) / (high - low) : 0.5));
    }
    const u = (Math.log10(Math.abs(v)) - levels.top) / levels.decades + 1;
    return Math.sign(v) * Math.max(0, Math.min(1, u));
  }

  /** The image, with a thin line at each power of ten, or at each tick for linear colors */
  function paint({ width, height, values, box }) {
    const marks = levels.kind === "log" ? [0, 1] : spots();
    const step = marks[1] - marks[0] || 1;
    const band = (v) => (levels.kind !== "log" ? Math.floor(v / step) : v === 0 ? 0 : 0 + Math.sign(v) * Math.max(0, Math.floor(Math.log10(Math.abs(v))) - lowest));
    const lowest = levels.kind === "log" ? Math.floor(levels.top - levels.decades) : 0;
    const pixels = new ImageData(width, height), data = pixels.data;
    for (let j = 0; j < height; j++)
      for (let i = 0; i < width; i++) {
        const n = j * width + i, v = values[n];
        if (!Number.isFinite(v)) continue;
        const c = 3 * Math.round((position(v) + 1) * 512);
        let shade = 1;
        if (width > 300) {
          const b = band(v);
          if ((i + 1 < width && Number.isFinite(values[n + 1]) && band(values[n + 1]) !== b) || (j + 1 < height && Number.isFinite(values[n + width]) && band(values[n + width]) !== b)) shade = 0.72;
        }
        for (let k = 0; k < 3; k++) data[4 * n + k] = COLORS[c + k] * shade;
        data[4 * n + 3] = 255;
      }
    const picture = document.createElement("canvas");
    [picture.width, picture.height] = [width, height];
    picture.getContext("2d").putImageData(pixels, 0, 0);
    return { picture, box, width, height, values, heights: null };
  }

  /** The heights of the surface, averaged over the neighbors because there can be a step where the sign changes */
  function relief(values, width, height) {
    const a = Float32Array.from(values, position);
    for (const [step, size] of [[1, width], [width, height], [1, width], [width, height]]) {
      const b = a.slice();
      for (let n = 0; n < a.length; n++) {
        const i = step === 1 ? n % width : Math.floor(n / width);
        if (i > 0 && i < size - 1 && Number.isFinite(b[n - step] + b[n + step])) a[n] = (b[n - step] + 2 * b[n] + b[n + step]) / 4;
      }
    }
    return a.map((v) => TALL * v);
  }

  // ------------------------------------------- 3D view

  let surface = null, loaded = null, floor = 0;
  const aspect = () => plotWidth() / plotHeight();

  /** The projection, which fits the surface and its labels in the canvas */
  function projection() {
    const a = (state.turn * Math.PI) / 180, b = (state.tilt * Math.PI) / 180, A = aspect();
    const [ca, sa, cb, sb] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b)];
    const wide = A * Math.abs(ca) + Math.abs(sa), deep = A * Math.abs(sa) + Math.abs(ca), top = floor < 0 && levels.sign < 0 ? 0 : TALL;
    const middle = (cb * (floor + top)) / 2, left = 75, right = canvas.clientWidth - RIGHT - 25, low = canvas.clientHeight - 48;
    const size = Math.min((right - left) / 2 / wide, (low - 12) / 2 / (deep * sb + (cb * (top - floor)) / 2));
    const center = [(left + right) / 2, (12 + low) / 2];
    return {
      size, center, ca, sa, cb, sb, middle, top,
      at: (p, q, height) => [center[0] + size * (p * ca - q * sa), center[1] - size * ((p * sa + q * ca) * sb + height * cb - middle)],
    };
  }

  /** The first point of the surface behind a point of the canvas */
  function pick(px, py) {
    if (!image?.heights || px > canvas.clientWidth - RIGHT) return null;
    const { size, center, ca, sa, cb, sb, middle, top } = projection(), A = aspect();
    const right = (px - center[0]) / size, up = (center[1] - py) / size + middle, { width, height, heights } = image;
    for (let i = 0; i <= 600; i++) {
      const level = top + ((floor - top) * i) / 600, away = (up - level * cb) / sb;
      const p = right * ca + away * sa, q = away * ca - right * sa;
      if (Math.abs(p) > A || Math.abs(q) > 1) continue;
      const n = Math.min(height - 1, Math.floor(((1 - q) / 2) * height)) * width + Math.min(width - 1, Math.floor(((p / A + 1) / 2) * width));
      if (heights[n] >= level) return [state.h + (p / A) * state.wh, state.v + q * state.wv];
    }
    return null;
  }

  /** Factor and offset from a height to the number of the contour, which are the same contours as in paint */
  function contours() {
    if (levels.kind === "log") return [levels.decades, (levels.top - levels.decades) % 1];
    const marks = spots(), step = marks[1] - marks[0] || 1;
    return levels.kind === "linear" ? [levels.limit / step, 0] : [(levels.high - levels.low) / step, (levels.low / step) % 1];
  }

  function drawSolid(c, ink, ratio) {
    if (!image) return;
    const A = aspect(), w = plotWidth(), h = plotHeight();
    image.heights ??= relief(image.values, image.width, image.height);
    if (loaded !== image) {
      floor = image.heights.some((v) => v < 0) ? -TALL : 0;
      surface.load(image, A, floor);
      loaded = image;
    }
    const picture = document.createElement("canvas"), t = picture.getContext("2d");
    [picture.width, picture.height] = [Math.round(w * ratio), Math.round(h * ratio)];
    t.setTransform(picture.width / w, 0, 0, picture.height / h, 0, 0);
    overlays(t, (v) => ((v - state.h) / state.wh + 1) * (w / 2), (v) => (1 - (v - state.v) / state.wv) * (h / 2));

    const P = projection(), W = canvas.clientWidth, H = canvas.clientHeight;
    const line = (...points) => { c.beginPath(); points.forEach((p) => c.lineTo(...P.at(...p))); c.stroke(); };
    c.strokeStyle = c.fillStyle = ink;
    c.lineWidth = 1;
    // The labels are along the two edges in front
    const near = P.ca >= 0 ? -1 : 1, side = P.sa >= 0 ? -A : A;
    for (const [center, half, name, edge] of [
      [state.h, state.wh, PLANES[state.plane].h, (u, out) => [A * u, near * (1 + out), floor]],
      [state.v, state.wv, PLANES[state.plane].v, (u, out) => [side + Math.sign(side) * out, u, floor]],
    ]) {
      const [a, b] = [P.at(...edge(-1, 0)), P.at(...edge(1, 0))], length = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (length < 40) continue;
      const { base, marks, e, title } = labels(center, half, name, Math.max(4, Math.min(7, length / 70)));
      // Outward on the canvas
      const [o, f] = [P.at(...edge(0, 0)), P.at(...edge(0, 0.1))], far = Math.hypot(f[0] - o[0], f[1] - o[1]) || 1, d = [(f[0] - o[0]) / far, (f[1] - o[1]) / far];
      c.textAlign = "center";
      c.textBaseline = "middle";
      for (const m of marks) {
        const p = P.at(...edge((base + m - center) / half, 0));
        c.beginPath();
        c.moveTo(...p);
        c.lineTo(p[0] + 5 * d[0], p[1] + 5 * d[1]);
        c.stroke();
        c.fillText(tick(m, e), p[0] + 18 * d[0], p[1] + 14 * d[1]);
      }
      c.save();
      const flat = Math.abs(d[0]) > 0.95;
      c.translate(o[0] + (flat ? 52 : 62) * d[0], Math.min(H - 8, o[1] + 34 * d[1]));
      if (flat) c.rotate(-Math.PI / 2);
      c.fillText(title, 0, 0);
      c.restore();
    }
    line([-A, -1, floor], [A, -1, floor], [A, 1, floor], [-A, 1, floor], [-A, -1, floor]);
    surface.draw(picture, Math.round(W * ratio), Math.round(H * ratio), A, {
      turn: [P.ca, P.sa], tilt: [P.cb, P.sb], fit: [(2 * P.size) / W, (2 * P.size) / H], middle: P.middle, contours: contours(),
    });
    // The canvas of the surface is centered on the middle of the projection
    c.drawImage(surface.canvas, P.center[0] - W / 2, P.center[1] - H / 2, W, H);
    // Always visible, at the height of zero
    const [p, q] = [(-state.h / state.wh) * A, -state.v / state.wv];
    if (Math.abs(p) <= A && Math.abs(q) <= 1) particle(c, ...P.at(p, q, 0));
  }

  // ------------------------------------------- Drawing

  let pointer = null;

  function draw() {
    const ratio = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight, w = plotWidth(), h = plotHeight();
    if (canvas.width !== Math.round(W * ratio) || canvas.height !== Math.round(H * ratio)) [canvas.width, canvas.height] = [Math.round(W * ratio), Math.round(H * ratio)];
    const c = context, ink = getComputedStyle(root).color;
    c.setTransform(ratio, 0, 0, ratio, 0, 0);
    c.clearRect(0, 0, W, H);
    c.font = "12px system-ui, sans-serif";
    if (state.solid) drawSolid(c, ink, ratio);
    else drawMap(c, ink, w, h);
    c.fillStyle = ink;
    if (levels) bar(c, W - RIGHT + 14, TOP, 14, h);
    const q = QUANTITIES[state.quantity], name = q.label.split(", ").at(-1);
    c.font = "14px system-ui, sans-serif";
    c.textAlign = "right";
    c.textBaseline = "alphabetic";
    c.fillText(q.unit ? `${name}  (${q.unit})` : name, W - 4, TOP - 10);
  }

  function drawMap(c, ink, w, h) {
    const X = (v) => LEFT + ((v - state.h) / state.wh + 1) * (w / 2), Y = (v) => TOP + (1 - (v - state.v) / state.wv) * (h / 2);
    c.save();
    c.beginPath();
    c.rect(LEFT, TOP, w, h);
    c.clip();
    if (image) {
      const [ih, iv, iwh, iwv] = image.box;
      c.imageSmoothingEnabled = image.picture.width < w / 2;
      c.drawImage(image.picture, X(ih - iwh), Y(iv + iwv), X(ih + iwh) - X(ih - iwh), Y(iv - iwv) - Y(iv + iwv));
    }
    overlays(c, X, Y);
    c.restore();

    c.strokeStyle = c.fillStyle = ink;
    c.lineWidth = 1;
    c.strokeRect(LEFT + 0.5, TOP + 0.5, w, h);
    axis(c, X, state.h, state.wh, PLANES[state.plane].h, true);
    axis(c, Y, state.v, state.wv, PLANES[state.plane].v, false);
  }

  function overlays(c, X, Y) {
    const name = state.plane, top = name === "top";
    // Only the part in the view, because a line that is much longer is drawn without its dashes
    const line = (points, dash, color) => {
      c.beginPath();
      for (let i = 1; i < points.length; i++) {
        const [[h0, v0], [h1, v1]] = [points[i - 1], points[i]];
        let from = 0, to = 1;
        for (const [p, d, center, half] of [[h0, h1 - h0, state.h, state.wh], [v0, v1 - v0, state.v, state.wv]]) {
          const ends = [(center - half - p) / d, (center + half - p) / d].sort((m, n) => m - n);
          if (d === 0) { if (Math.abs(p - center) > half) to = -1; }
          else { from = Math.max(from, ends[0]); to = Math.min(to, ends[1]); }
        }
        if (from >= to) continue;
        if (i === 1 || from > 0) c.moveTo(X(h0 + from * (h1 - h0)), Y(v0 + from * (v1 - v0)));
        c.lineTo(X(h0 + to * (h1 - h0)), Y(v0 + to * (v1 - v0)));
      }
      if (dash.length) {
        // To be visible on dark colors too
        c.strokeStyle = "rgba(255,255,255,.65)";
        c.lineWidth = 2.6;
        c.stroke();
      }
      c.setLineDash(dash);
      c.strokeStyle = color;
      c.lineWidth = 1.2;
      c.stroke();
      c.setLineDash([]);
    };
    const inBend = (name === "zx" || top) && state.offset === 0;
    const place = (x, angle) => (top ? [(1 + x) * Math.sin(angle), (1 + x) * Math.cos(angle) - 1] : [angle, x]);
    if (name !== "xy" && (name === "zy" || name === "zx" || top)) {
      const points = [];
      if (top) for (let i = 0; i <= 720; i++) points.push(place(0, (i * Math.PI) / 360));
      else points.push([state.h - state.wh, 0], [state.h + state.wh, 0]);
      line(points, [], "rgba(31,41,51,.55)");
    }
    if (inBend) {
      // The light that was emitted straight ahead is at the distance t from where it was emitted, along the tangent
      // It goes around the circle again and again, up to the corners of the view.
      const beta = Math.sqrt(1 - 1 / state.gamma ** 2), points = [], full = 2 * Math.PI;
      const farthest = top ? Math.hypot(Math.abs(state.h) + state.wh, Math.abs(1 + state.v) + state.wv) : 1 + Math.max(0, state.v + state.wv);
      const times = Array.from({ length: 501 }, (_, i) => 10 ** (-9 + (9 * i) / 500));
      for (let t = 1; t < Math.min(farthest, 2000); ) times.push((t += 0.05));
      for (const t of times) points.push([(t * t) / (1 + Math.sqrt(1 + t * t)), Math.atan(t) - beta * t]);
      if (!input.light.checked) points.length = 0;
      else if (top) line(points.map((p) => place(...p)), [5, 4], "rgba(31,41,51,.8)");
      else {
        // Along the orbit the same point is reached again after a full circle
        const lowest = points.at(-1)[1], first = Math.ceil((state.h - state.wh) / full - 1), last = Math.floor((state.h + state.wh - lowest) / full);
        for (let k = Math.max(first, -50); k <= Math.min(last, 50); k++) line(points.map(([x, angle]) => [angle + k * full, x]), [5, 4], "rgba(31,41,51,.8)");
      }
      const spot = pointer && pointAt(...pointer);
      if (spot) {
        const [h, v] = spot, [x, y, z] = PLANES[name].at(h, v, 0);
        if (x > -1) {
          const turned = Math.sqrt(1 - 1 / state.gamma ** 2) * evaluate(x, y, z, state.gamma, "phi").distance, from = place(0, (top ? 0 : full * Math.round(z / full)) - turned);
          line([from, [h, v]], [2, 3], "#1f2933");
          c.beginPath();
          c.arc(X(from[0]), Y(from[1]), 4, 0, 7);
          c.fillStyle = "#fff";
          c.fill();
          c.stroke();
        }
      }
    }
    if (!state.solid) particle(c, X(0), Y(0));
  }

  function particle(c, x, y) {
    if (state.offset !== 0 && state.plane !== "xy") return;
    c.beginPath();
    c.arc(x, y, 4, 0, 7);
    c.fillStyle = "#1f2933";
    c.fill();
    c.strokeStyle = "#fff";
    c.lineWidth = 1.2;
    c.stroke();
  }

  const tick = (m, e) => String(+(m / 10 ** e).toPrecision(6)).replace("-", "−");

  function labels(center, half, name, count) {
    // Far from the origin the labels are relative to a round number
    let base = 0;
    if (Math.abs(center) > 50 * half) {
      const unit = 10 ** Math.ceil(Math.log10(half * 4));
      base = Math.round(center / unit) * unit;
    }
    const marks = ticks(center - base - half, center - base + half, count);
    const largest = Math.max(...marks.map(Math.abs)) || half, power = Math.floor(Math.log10(largest) + 1e-9);
    const e = power >= -2 && power < 3 ? 0 : power;
    const shift = base ? ` ${base > 0 ? "−" : "+"} ${format(Math.abs(base), 12)}ρ` : "";
    return { base, marks, e, title: `${name}${shift}  (${e ? `10${superscript(e)} ` : ""}ρ)` };
  }

  function axis(c, map, center, half, name, horizontal) {
    const { base, marks, e, title } = labels(center, half, name, horizontal ? Math.max(3, plotWidth() / 90) : 6);
    c.textAlign = horizontal ? "center" : "right";
    c.textBaseline = horizontal ? "top" : "middle";
    for (const m of marks) {
      const p = map(base + m), text = tick(m, e);
      c.beginPath();
      if (horizontal) { c.moveTo(p, TOP + plotHeight()); c.lineTo(p, TOP + plotHeight() + 5); c.fillText(text, p, TOP + plotHeight() + 8); }
      else { c.moveTo(LEFT, p); c.lineTo(LEFT - 5, p); c.fillText(text, LEFT - 8, p); }
      c.stroke();
    }
    c.save();
    c.font = "13px system-ui, sans-serif";
    c.textAlign = "center";
    if (horizontal) c.fillText(title, LEFT + plotWidth() / 2, TOP + plotHeight() + 26);
    else { c.translate(14, TOP + plotHeight() / 2); c.rotate(-Math.PI / 2); c.fillText(title, 0, 0); }
    c.restore();
  }

  /** The values at the labels of the color bar */
  function spots() {
    if (levels.kind === "linear") return ticks(-levels.limit, levels.limit, 8);
    if (levels.kind === "local") {
      const { low, high, sign } = levels;
      return high - low > 1e-12 * high ? (sign > 0 ? ticks(low, high, 6) : ticks(-high, -low, 6)) : [sign * high];
    }
    const out = [0], every = Math.max(1, Math.ceil(levels.decades / 5));
    for (let e = Math.floor(levels.top); e > levels.top - levels.decades + 0.2; e -= every) out.push(10 ** e, -(10 ** e));
    return out;
  }

  function bar(c, x, y, w, h) {
    // From 0 at the bottom to 1 at the top. The colors of a local range have one sign.
    const place = (u) => (levels.kind === "local" ? (levels.sign > 0 ? u : u - 1) : 2 * u - 1);
    const height = (p) => (levels.kind === "local" ? (levels.sign > 0 ? p : p + 1) : (p + 1) / 2);
    for (let j = 0; j < h; j++) {
      const k = 3 * Math.round((place(1 - j / (h - 1)) + 1) * 512);
      c.fillStyle = `rgb(${COLORS[k]},${COLORS[k + 1]},${COLORS[k + 2]})`;
      c.fillRect(x, y + j, w, 1.5);
    }
    const ink = getComputedStyle(root).color;
    c.fillStyle = c.strokeStyle = ink;
    c.textAlign = "left";
    c.textBaseline = "middle";
    // Enough digits to tell the labels of a small range apart
    const digits = levels.kind === "local" ? Math.min(12, 3 + Math.max(0, Math.ceil(-Math.log10((levels.high - levels.low) / levels.high || 1)))) : 3;
    for (const v of spots()) {
      const p = y + (1 - height(v === 0 ? 0 : position(v))) * h;
      const e = Math.round(Math.log10(Math.abs(v)));
      const text = levels.kind !== "log" ? format(v, digits) : v === 0 ? "0" : `${v < 0 ? "−" : ""}10${superscript(e)}`;
      c.fillText(text, x + w + 5, p);
    }
  }

  function report() {
    const q = QUANTITIES[state.quantity], P = PLANES[state.plane];
    const spot = pointer && pointAt(...pointer);
    if (!spot) {
      out.textContent = state.solid ? "Scroll or pinch to zoom, and drag to turn. Hold Shift and drag to move."
        : "Scroll or pinch to zoom, and drag to move." + (equal() ? "" : " Scroll on an axis to zoom only that axis.");
      return;
    }
    const [h, v] = spot, [x, y, z] = P.at(h, v, state.offset);
    if (!(x > -1)) return void (out.textContent = "");
    const e = evaluate(x, y, z, state.gamma, q.key), turned = e.angle - 2 * Math.PI * Math.round(z / (2 * Math.PI));
    out.textContent =
      `x = ${format(x)} ρ,  y = ${format(y)} ρ,  z = ${format(z)} ρ:   ${q.label.split(", ").at(-1)} = ${format(e[q.key], 4)} ${q.unit}. ` +
      `The field was emitted ${format(Math.abs(turned))} rad ${turned < 0 ? "ahead of" : "behind"} this point, when the particle was ${format(Math.sqrt(1 - 1 / state.gamma ** 2) * e.distance)} ρ behind where it is now.`;
  }

  // ------------------------------------------- Input

  function zoom(factor, px, py) {
    const [h, v] = pointAt(px, py) ?? [state.h, state.v];
    const only = equal() || state.solid ? "" : px < LEFT ? "v" : py > TOP + plotHeight() ? "h" : "";
    const limit = (w, most) => Math.min(most, Math.max(1e-22, w));
    if (only !== "v") { const w = limit(state.wh * factor, 300); state.h = h + (state.h - h) * (w / state.wh); state.wh = w; }
    if (only !== "h") { const w = limit(state.wv * factor, 300); state.v = v + (state.v - v) * (w / state.wv); state.wv = w; }
    update();
    report();
  }

  const where = (e) => { const b = canvas.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
  const inside = ([px, py]) => state.solid || px >= LEFT && px <= LEFT + plotWidth() && py >= TOP && py <= TOP + plotHeight();
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const lines = e.deltaMode === 1 ? 33 : 1;
    zoom(Math.exp(Math.max(-150, Math.min(150, e.deltaY * lines)) * 0.0022), ...where(e));
  }, { passive: false });

  const down = new Map();
  canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); down.set(e.pointerId, where(e)); });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, (e) => down.delete(e.pointerId));
  canvas.addEventListener("pointermove", (e) => {
    const now = where(e), before = down.get(e.pointerId);
    if (before && down.size === 1 && state.solid) {
      const move = [now[0] - before[0], before[1] - now[1]];
      down.set(e.pointerId, now);
      if (e.shiftKey) {
        const { size, ca, sa, sb } = projection(), [right, away] = [move[0] / size, move[1] / size / sb];
        state.h -= ((right * ca + away * sa) / aspect()) * state.wh;
        state.v -= (away * ca - right * sa) * state.wv;
        update();
      } else {
        state.turn = (state.turn + 0.4 * move[0]) % 360;
        state.tilt = Math.max(10, Math.min(90, state.tilt - 0.4 * move[1]));
      }
    } else if (before && down.size === 1) {
      state.h -= ((now[0] - before[0]) * 2 * state.wh) / plotWidth();
      state.v += ((now[1] - before[1]) * 2 * state.wv) / plotHeight();
      down.set(e.pointerId, now);
      update();
    } else if (before && down.size === 2) {
      const [other] = [...down].filter(([k]) => k !== e.pointerId).map(([, p]) => p);
      const gap = (p) => Math.max(10, Math.hypot(p[0] - other[0], p[1] - other[1]));
      down.set(e.pointerId, now);
      zoom(gap(before) / gap(now), (now[0] + other[0]) / 2, (now[1] + other[1]) / 2);
    }
    pointer = inside(now) ? now : null;
    draw();
    report();
  });
  canvas.addEventListener("pointerleave", () => { pointer = null; draw(); report(); });
  canvas.addEventListener("dblclick", () => view("radiation"));
  canvas.addEventListener("keydown", (e) => {
    const center = state.solid ? [-1e9, 0] : [LEFT + plotWidth() / 2, TOP + plotHeight() / 2];
    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (move) { state.h += 0.2 * move[0] * state.wh; state.v += 0.2 * move[1] * state.wv; update(); }
    else if (e.key === "+" || e.key === "=") zoom(0.7, ...center);
    else if (e.key === "-") zoom(1 / 0.7, ...center);
    else return;
    e.preventDefault();
  });

  input.quantity.addEventListener("change", () => {
    state.quantity = input.quantity.value;
    state.scale = null;
    // The vertical force is zero in the plane of the bend
    if (QUANTITIES[state.quantity].odd && state.offset === 0 && (state.plane === "zx" || state.plane === "top")) {
      state.plane = "zy";
      return view("radiation");
    }
    update();
  });
  input.plane.addEventListener("change", () => { state.plane = input.plane.value; state.offset = 0; view(state.plane === "top" ? "orbit" : "radiation"); });
  input.light.addEventListener("change", draw);
  input.solid.addEventListener("change", () => { show(input.solid.checked); draw(); report(); });
  input.equal.addEventListener("change", () => {
    state.equal = input.equal.checked;
    // The field is thinner by gamma along the motion
    if (!state.equal && PLANES[state.plane].h === "z") state.wh = state.wv / state.gamma;
    update();
  });
  input.scale.addEventListener("change", () => { state.scale = input.scale.value; update(); });
  input.gamma.addEventListener("input", () => { state.gamma = Math.exp(GAMMA[0] + input.gamma.value * (GAMMA[1] - GAMMA[0])); update(); });
  input.gammaNumber.addEventListener("input", () => { const g = +input.gammaNumber.value; if (g >= 1.01 && g <= 1e5) { state.gamma = g; update(); } });
  input.offset.addEventListener("input", () => { const t = +input.offset.value; state.offset = t ? 10 ** (((t - 1) / 99) * 12 - 12) : 0; update(); });
  find(".views").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b?.dataset.view) view(b.dataset.view);
    else if (b) zoom(+b.dataset.zoom, ...(state.solid ? [-1e9, 0] : [LEFT + plotWidth() / 2, TOP + plotHeight() / 2]));
  });

  function show(solid) {
    if (solid) surface ??= createSurface();
    state.solid = solid && Boolean(surface);
    input.solid.checked = state.solid;
    if (solid && !surface) input.solid.disabled = true;
  }
  show(state.solid);

  const resize = () => { canvas.style.height = `${Math.round(Math.min(480, Math.max(300, canvas.clientWidth * 0.62)))}px`; };
  let started = false;
  const watcher = new ResizeObserver(() => {
    if (!canvas.clientWidth) return;
    resize();
    if (started) update();
    else { started = true; view(option("view", "radiation")); }
  });
  watcher.observe(root);
  // The page can change between light and dark
  const theme = new MutationObserver(draw);
  theme.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  report();
  return () => { job++; watcher.disconnect(); theme.disconnect(); surface?.remove(); };
}

export default { render };
