// The sea IS the interface: sky, water, boat and tide staff all render live readings.
//  - Water height on the tide staff = live wave height; bands = the vessel's real caution/unsafe limits.
//  - The pennant on the mast streams longer in stronger gusts.
//  - Palette and weather change with the (deterministic) verdict. No data = flat grey sea, no reading.
const NS = "http://www.w3.org/2000/svg";
const el = (n, a = {}, p) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); p?.appendChild(e); return e; };

const PAL = {
  GO:      { s1: "#B9E6DE", s2: "#EAF7F1", far: "#8FD3CF", back: "#5CC0C0", front: "#0F8A93", cloud: "#FFFFFF", co: 0.55, sun: 1 },
  CAUTION: { s1: "#F2D08F", s2: "#FBEBCB", far: "#CBD9D2", back: "#9DBFBF", front: "#4F8A90", cloud: "#FFF7E6", co: 0.9, sun: 0.45 },
  NO_GO:   { s1: "#9CA9B0", s2: "#D3DADD", far: "#8CA0AA", back: "#5F7C8A", front: "#2E4857", cloud: "#5E6B73", co: 1, sun: 0 },
  UNKNOWN: { s1: "#D2DBDF", s2: "#EEF2F3", far: "#CDD8DD", back: "#B8C7CE", front: "#8FA3AD", cloud: "#FFFFFF", co: 0.5, sun: 0 },
};
const W = 400, H = 330, TROUGH = 252, STAFF_X = 316, BOAT_X = 118;
const lerp = (a, b, t) => a + (b - a) * t;
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const mix = (a, b, t) => "#" + hex(a).map((v, i) => Math.round(lerp(v, hex(b)[i], t)).toString(16).padStart(2, "0")).join("");

export class Scene {
  constructor(svg) {
    this.svg = svg; svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("preserveAspectRatio", "xMidYMax slice"); svg.setAttribute("aria-hidden", "true");
    this.target = { ...PAL.UNKNOWN }; this.cur = { ...PAL.UNKNOWN };
    this.state = { verdict: "UNKNOWN", wave: null, gust: 12, limit: null };
    this.reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.build(); this.t0 = performance.now(); this.running = false;
    this.frame = this.frame.bind(this);
  }
  build() {
    const s = this.svg; s.innerHTML = "";
    const d = el("defs", {}, s);
    const g = el("linearGradient", { id: "sky" + (Scene.n = (Scene.n || 0) + 1), x1: 0, y1: 0, x2: 0, y2: 1 }, d); this.skyId = g.id;
    this.st1 = el("stop", { offset: "0" }, g); this.st2 = el("stop", { offset: "1" }, g);
    this.sky = el("rect", { width: W, height: 160, fill: `url(#${this.skyId})` }, s);
    this.sunG = el("g", {}, s); el("circle", { cx: 292, cy: 74, r: 34, fill: "#FFE9A8" }, this.sunG); el("circle", { cx: 292, cy: 74, r: 52, fill: "#FFE9A8", opacity: 0.35 }, this.sunG);
    this.clouds = el("g", {}, s);
    this.cloudEls = [[70, 70, 46, 12], [160, 96, 64, 15], [330, 108, 50, 12], [250, 52, 36, 9]].map(([x, y, rx, ry]) => el("ellipse", { cx: x, cy: y, rx, ry }, this.clouds));
    this.far = el("rect", { y: 150, width: W, height: H - 150 }, s);
    this.back = el("path", { opacity: 0.75 }, s);
    // staff
    this.boat = this.makeBoat(s);
    this.front = el("path", {}, s);
    this.staff = el("g", {}, s);
    this.staffTop = el("g", {}, s);
  }
  makeBoat(p) {
    const b = el("g", {}, p);
    el("path", { d: "M-52,-8 L50,-8 L38,15 L-42,15 Z", fill: "#FBFDFC" }, b);
    el("path", { d: "M-50,-3 L48,-3 L44,3 L-46,3 Z", fill: "#FF5A1F" }, b);
    el("rect", { x: -10, y: -34, width: 30, height: 26, rx: 3, fill: "#0E7C86" }, b);
    el("rect", { x: -5, y: -29, width: 8, height: 8, rx: 1.5, fill: "#DFF3F1" }, b);
    el("rect", { x: 7, y: -29, width: 8, height: 8, rx: 1.5, fill: "#DFF3F1" }, b);
    el("line", { x1: -26, y1: -8, x2: -26, y2: -46, stroke: "#0B2B36", "stroke-width": 2.4 }, b);
    el("line", { x1: -26, y1: -44, x2: 40, y2: -8, stroke: "#0B2B36", "stroke-width": 1, opacity: 0.55 }, b);
    this.pennant = el("path", { fill: "#FF5A1F" }, b);
    return b;
  }
  set(state, palette) {
    this.state = { ...this.state, ...state };
    this.target = PAL[this.state.verdict] || PAL.UNKNOWN;
    if (this.reduce) { this.cur = { ...this.target }; this.draw(0); }
    if (!this.running && !this.reduce) { this.running = true; requestAnimationFrame(this.frame); }
  }
  start() { if (this.reduce) { this.draw(0); return; } if (!this.running) { this.running = true; requestAnimationFrame(this.frame); } }
  stop() { this.running = false; }
  frame(now) {
    if (!this.running) return;
    if (!this.svg.isConnected || this.svg.closest("[hidden]")) { requestAnimationFrame(this.frame); return; }
    for (const k of ["s1", "s2", "far", "back", "front", "cloud"]) this.cur[k] = mix(this.cur[k], this.target[k], 0.06);
    for (const k of ["co", "sun"]) this.cur[k] = lerp(this.cur[k], this.target[k], 0.06);
    this.draw((now - this.t0) / 1000); requestAnimationFrame(this.frame);
  }
  // geometry helpers
  geo() {
    const { wave, limit } = this.state; const known = wave != null;
    const maxM = limit ? limit.unsafe * 1.3 : 3.5;
    const ppm = Math.min(24, 80 / maxM);   // staff stays short so rough seas never swallow the boat
    const h = known ? wave : 0.4;                       // flat-ish sea when unknown
    return { known, ppm, maxM, amp: Math.max(2.5, h * ppm / 2), mean: TROUGH - Math.max(2.5, h * ppm / 2) };
  }
  draw(t) {
    const c = this.cur, { verdict, gust } = this.state, G = this.geo();
    this.st1.setAttribute("stop-color", c.s1); this.st2.setAttribute("stop-color", c.s2);
    this.far.setAttribute("fill", c.far); this.back.setAttribute("fill", c.back); this.front.setAttribute("fill", c.front);
    this.sunG.setAttribute("opacity", c.sun.toFixed(2)); this.clouds.setAttribute("opacity", Math.min(1, c.co).toFixed(2));
    this.cloudEls.forEach((e) => e.setAttribute("fill", c.cloud));
    const speed = 0.9 + Math.min(gust || 10, 60) / 40, k = 2 * Math.PI / (190 + (this.state.wave || 0.4) * 35);
    const surf = (x, ph, amp, sp) => G.mean + amp * Math.sin(k * x - t * sp + ph) + (amp * 0.25) * Math.sin(k * 2.3 * x - t * sp * 1.4);
    const path = (ph, amp, sp, off) => { let d = `M0,${H}`; for (let x = 0; x <= W; x += 8) d += ` L${x},${(surf(x, ph, amp, sp) + off).toFixed(1)}`; return d + ` L${W},${H} Z`; };
    this.back.setAttribute("d", path(1.7, G.amp * 0.8, speed * 0.8, -14));
    this.front.setAttribute("d", path(0, G.amp, speed, 0));
    // boat rides the front wave
    const y = surf(BOAT_X, 0, G.amp, speed), y2 = surf(BOAT_X + 12, 0, G.amp, speed);
    const ang = Math.max(-9, Math.min(9, Math.atan2(y2 - y, 12) * 45));
    this.boat.setAttribute("transform", `translate(${BOAT_X},${(y - 5).toFixed(1)}) rotate(${ang.toFixed(1)})`);
    this.boat.setAttribute("opacity", G.known ? 1 : 0.7);
    // pennant length follows gusts
    const len = 10 + Math.min(gust || 10, 60) * 0.55, fl = Math.sin(t * 9) * 3;
    this.pennant.setAttribute("d", `M-26,-46 Q${-26 + len / 2},${-50 + fl} ${-26 + len},${-44 + fl} Q${-26 + len / 2},${-42 - fl} -26,-38 Z`);
    this.drawStaff(G);
  }
  drawStaff(G) {
    const lim = this.state.limit, top = TROUGH - G.maxM * G.ppm, base = TROUGH + 40;
    if (this._sk === `${G.ppm}|${lim?.caution}|${lim?.unsafe}|${G.known}|${this.state.wave}`) return; this._sk = `${G.ppm}|${lim?.caution}|${lim?.unsafe}|${G.known}|${this.state.wave}`;
    this.staff.innerHTML = ""; this.staffTop.innerHTML = "";
    const y = (m) => TROUGH - m * G.ppm; const x = STAFF_X;
    el("rect", { x: x - 7, y: top, width: 14, height: base - top, rx: 3, fill: "#F4F7F7", stroke: "#0B2B36", "stroke-width": 1.2 }, this.staff);
    if (lim) {
      el("rect", { x: x - 6, y: y(lim.caution), width: 12, height: y(0) - y(lim.caution), fill: "#12A150" }, this.staff);
      el("rect", { x: x - 6, y: y(lim.unsafe), width: 12, height: y(lim.caution) - y(lim.unsafe), fill: "#E8A317" }, this.staff);
      el("rect", { x: x - 6, y: top + 1, width: 12, height: y(lim.unsafe) - top - 1, fill: "#D6382B" }, this.staff);
      for (const [m, lab] of [[lim.caution, lim.caution], [lim.unsafe, lim.unsafe]]) {
        el("line", { x1: x - 7, x2: x + 12, y1: y(m), y2: y(m), stroke: "#0B2B36", "stroke-width": 1.6 }, this.staff);
        const tx = el("text", { x: x + 15, y: y(m) + 4, "font-size": 11, "font-weight": 700, fill: "#0B2B36" }, this.staff); tx.textContent = `${lab} m`;
      }
    }
    if (G.known) {
      const yy = y(this.state.wave);
      el("line", { x1: x - 46, x2: x - 7, y1: yy, y2: yy, stroke: "#0B2B36", "stroke-width": 2.5 }, this.staffTop);
      el("path", { d: `M${x - 7},${yy} l-9,-6 v12 z`, fill: "#0B2B36" }, this.staffTop);
      const lab = el("text", { x: x - 50, y: yy + 5, "text-anchor": "end", "font-size": 15, "font-weight": 800, fill: "#0B2B36", stroke: "#fff", "stroke-width": 3, "paint-order": "stroke" }, this.staffTop); lab.textContent = `${this.state.wave} m`;
    }
  }
}
