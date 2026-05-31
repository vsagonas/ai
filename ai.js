/* ai.v-sag.com (local, :1111) — "How a sentence becomes geometry"
   A teaching toy. Vanilla JS, no build. An honest, simplified imitation of a
   transformer pipeline: text -> tokens -> embeddings -> a place in a
   multidimensional space -> attention -> next-token prediction -> answer.    */

"use strict";

/* ------------------------------------------------------------------ *
 * 0. Concepts: clusters give the space meaning. Related words sit near
 *    each other, exactly as learned embeddings do.
 * ------------------------------------------------------------------ */
const DIM = 24; // we pretend each token is a 24-dim vector (real models: 100s-1000s)

const CLUSTERS = {
  greet:    { color: "#e8b873", label: "greetings",  center: [-0.78,  0.52,  0.20] },
  question: { color: "#6fa8dc", label: "questions",  center: [ 0.74,  0.42, -0.30] },
  pronoun:  { color: "#b69cf0", label: "people",     center: [ 0.02, -0.74,  0.42] },
  state:    { color: "#8fd6a6", label: "feelings",   center: [-0.34, -0.18, -0.74] },
  thing:    { color: "#d99c6b", label: "world",      center: [ 0.52, -0.40,  0.60] },
  other:    { color: "#8a8aa3", label: "other",      center: [ 0.00,  0.00,  0.00] },
};

// curated vocabulary -> cluster (this is the "trained meaning")
const VOCAB = {
  hi:"greet", hello:"greet", hey:"greet", morning:"greet", evening:"greet", afternoon:"greet",
  good:"greet", welcome:"greet", greetings:"greet", thanks:"greet", thank:"greet",
  how:"question", what:"question", why:"question", when:"question", where:"question",
  who:"question", which:"question", is:"question", are:"question", do:"question",
  does:"question", can:"question", will:"question",
  you:"pronoun", i:"pronoun", me:"pronoun", we:"pronoun", they:"pronoun", it:"pronoun",
  he:"pronoun", she:"pronoun", your:"pronoun", my:"pronoun", our:"pronoun", us:"pronoun",
  well:"state", fine:"state", doing:"state", today:"state", feeling:"state", calm:"state",
  clear:"state", happy:"state", okay:"state", great:"state", hope:"state", day:"state",
  universe:"thing", sea:"thing", world:"thing", made:"thing", poem:"thing", write:"thing",
  short:"thing", about:"thing", time:"thing", light:"thing", matter:"thing", energy:"thing",
  stars:"thing", water:"thing", sky:"thing",
};

/* ------------------------------------------------------------------ *
 * 1. Deterministic math helpers (so a given word always lands in the
 *    same place — like a fixed, trained model).
 * ------------------------------------------------------------------ */
function hashStr(s) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

function clusterOf(word) {
  const w = word.toLowerCase().replace(/[^a-z']/g, "");
  return VOCAB[w] || "other";
}

// the "embedding": first 3 dims = position in space (cluster center + jitter),
// the rest = a fingerprint of the word. This is a toy for an learned vector.
function embed(word) {
  const ck = clusterOf(word);
  const c = CLUSTERS[ck].center;
  const rng = mulberry32(hashStr(word.toLowerCase()));
  const v = new Array(DIM);
  v[0] = c[0] + (rng() - 0.5) * 0.34;
  v[1] = c[1] + (rng() - 0.5) * 0.34;
  v[2] = c[2] + (rng() - 0.5) * 0.34;
  for (let i = 3; i < DIM; i++) v[i] = (rng() - 0.5) * 1.8;
  return v;
}
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function norm(a) { return Math.sqrt(dot(a, a)) || 1; }
function cosine(a, b) { return dot(a, b) / (norm(a) * norm(b)); }
function softmax(arr, temp = 1) {
  const m = Math.max(...arr);
  const ex = arr.map((x) => Math.exp((x - m) / temp));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((x) => x / s);
}

/* ------------------------------------------------------------------ *
 * 2. Tokenizer (toy BPE-ish). Words and punctuation become tokens; long
 *    words split into sub-word pieces, the way real tokenizers do.
 * ------------------------------------------------------------------ */
function tokenize(text) {
  const raw = text.trim().toLowerCase().match(/[a-z']+|[?!.,]/g) || [];
  const pieces = [];
  for (const r of raw) {
    if (/[?!.,]/.test(r)) { pieces.push(r); continue; }
    if (r.length > 7) {
      // split a long word into ~5-char sub-word chunks, marking continuation
      let i = 0;
      while (i < r.length) { pieces.push(r.slice(i, i + 5)); i += 5; }
    } else pieces.push(r);
  }
  return pieces.map((p, i) => {
    const cl = clusterOf(p);
    return {
      text: p, i,
      id: 256 + (hashStr(p) % 49744),   // a plausible vocab id (0..49999)
      cluster: cl,
      color: CLUSTERS[cl].color,
      vec: embed(p),
    };
  });
}

/* ------------------------------------------------------------------ *
 * 3. The answer model (canned, but built token-by-token with a real
 *    candidate distribution so prediction is visible).
 * ------------------------------------------------------------------ */
const RESPONSES = [
  { test: (s) => /how\s+are\s+you|how\s+r\s+u|how\s+do\s+you\s+do/.test(s),
    out: "i am doing well , thank you for asking . how are you today ?" },
  { test: (s) => /good\s+morning/.test(s),
    out: "good morning to you too . i hope your day is calm and clear ." },
  { test: (s) => /good\s+(evening|night)/.test(s),
    out: "good evening . may the quiet hours treat you gently ." },
  { test: (s) => /(hi|hello|hey|greetings)\b/.test(s) && s.split(" ").length <= 3,
    out: "hello . it is good to hear from you . what is on your mind ?" },
  { test: (s) => /universe|cosmos|made\s+of|space|stars/.test(s),
    out: "mostly dark energy and dark matter , with a thin trace of ordinary atoms making up the stars and us ." },
  { test: (s) => /poem|sea|ocean|write/.test(s),
    out: "the sea keeps no clocks . it folds the light , forgets , and begins again . that is the whole poem ." },
  { test: (s) => /thank/.test(s),
    out: "you are very welcome . i am glad it helped ." },
];
const FALLBACK = "that is a good question . let me think it through with you , one step at a time .";

function answerFor(text) {
  const s = " " + text.trim().toLowerCase() + " ";
  for (const r of RESPONSES) if (r.test(s)) return r.out;
  return FALLBACK;
}
function splitAnswer(out) { return out.split(/\s+/).filter(Boolean); }

// distractor pool for the candidate bars
const DISTRACTORS = ["the", "a", "and", "you", "well", "today", "really", "good", "very",
  "just", "maybe", "so", "now", "yes", ".", ",", "?", "it", "is", "of", "to"];

// build a plausible top-k next-token distribution where the true token wins
function candidates(trueTok, stepSeed) {
  const rng = mulberry32(stepSeed);
  const pool = [];
  const used = new Set([trueTok]);
  while (pool.length < 4) {
    const d = DISTRACTORS[Math.floor(rng() * DISTRACTORS.length)];
    if (!used.has(d)) { used.add(d); pool.push(d); }
  }
  const list = [{ t: trueTok, logit: 3.2 + rng() * 1.4 }];
  let base = 1.9;
  for (const d of pool) { list.push({ t: d, logit: base * rng() }); base *= 0.82; }
  const probs = softmax(list.map((x) => x.logit), 0.9);
  return list.map((x, i) => ({ t: x.t, p: probs[i] }))
             .sort((a, b) => b.p - a.p);
}

/* ================================================================== *
 *  STATE + DOM
 * ================================================================== */
const els = {
  input: document.getElementById("promptInput"),
  run: document.getElementById("runBtn"),
  stepper: document.getElementById("stepper"),
  panel: document.getElementById("panel"),
  badge: document.getElementById("canvasBadge"),
  hint: document.getElementById("canvasHint"),
  dimsw: document.getElementById("dimswitch"),
  canvas: document.getElementById("space"),
};
const ctx = els.canvas.getContext("2d");

const STAGES = [
  { key: "tokens",  title: "Tokens",      badge: "tokenizer" },
  { key: "embed",   title: "Embeddings",  badge: "vectors" },
  { key: "space",   title: "The space",   badge: "vector space" },
  { key: "attn",    title: "Attention",   badge: "attention" },
  { key: "predict", title: "Prediction",  badge: "generation" },
];

const S = {
  text: "hi how are you",
  tokens: [],
  answer: [],          // answer token strings
  answerShown: 0,      // how many answer tokens are revealed
  stage: 0,
  dim: 3,
  selected: 0,         // selected token for the embed view
  // camera
  yaw: 0.6, pitch: -0.35, zoom: 1,
  autoRotate: true,
  // attention reveal
  attnFrom: 0,
};

let genTimer = null;
let dragging = false, lastX = 0, lastY = 0;

/* ================================================================== *
 *  THE SPACE — points with eased positions, pseudo-3D projection
 * ================================================================== */
const cloud = [];   // background vocabulary points {x,y,z, color, label, faint}
let pts = [];       // sentence-token points (animated)
let genPts = [];    // generated answer points

function buildCloud() {
  cloud.length = 0;
  const seen = new Set();
  for (const word in VOCAB) {
    if (seen.has(word)) continue; seen.add(word);
    const v = embed(word);
    cloud.push({ x: v[0], y: v[1], z: v[2], color: CLUSTERS[VOCAB[word]].color, label: word });
  }
}
buildCloud();

function syncPoints() {
  // sentence tokens become animated points moving to their embedding position
  pts = S.tokens.map((t, i) => {
    const prev = pts[i];
    return {
      tok: t,
      tx: t.vec[0], ty: t.vec[1], tz: t.vec[2],
      x: prev ? prev.x : 0, y: prev ? prev.y : 0, z: prev ? prev.z : 0,
    };
  });
  genPts = [];
}

function rotate(x, y, z) {
  const cy = Math.cos(S.yaw), sy = Math.sin(S.yaw);
  let X = x * cy - z * sy;
  let Z = x * sy + z * cy;
  const cx = Math.cos(S.pitch), sx = Math.sin(S.pitch);
  let Y = y * cx - Z * sx;
  let Z2 = y * sx + Z * cx;
  return [X, Y, Z2];
}

function project(x, y, z) {
  const w = els.canvas.clientWidth, h = els.canvas.clientHeight;
  const scale = Math.min(w, h) * 0.34 * S.zoom;
  if (S.dim === 2) {
    return { sx: w / 2 + x * scale, sy: h / 2 - y * scale, depth: 0, persp: 1 };
  }
  const [rx, ry, rz] = rotate(x, y, z);
  const focal = 3.2;
  const persp = focal / (focal - rz);
  return { sx: w / 2 + rx * scale * persp, sy: h / 2 - ry * scale * persp, depth: rz, persp };
}

function projectVec(v) { return project(v[0], v[1], v[2]); }

function draw() {
  const dpr = window.devicePixelRatio || 1;
  const w = els.canvas.clientWidth, h = els.canvas.clientHeight;
  if (els.canvas.width !== w * dpr || els.canvas.height !== h * dpr) {
    els.canvas.width = w * dpr; els.canvas.height = h * dpr;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  // ease sentence points toward targets
  for (const p of pts) {
    p.x += (p.tx - p.x) * 0.08; p.y += (p.ty - p.y) * 0.08; p.z += (p.tz - p.z) * 0.08;
  }
  if (S.autoRotate && S.dim === 3 && !dragging) S.yaw += 0.0024;

  // gravity capture: integrate any still-travelling generated tokens. Each one
  // is pulled toward its target (which sits inside its meaning-cluster's well);
  // spring + damping makes it arc in, overshoot, and settle — like an orbit decaying.
  for (const g of genPts) {
    if (g.landed) continue;
    const k = 0.02, damp = 0.9;
    g.vx = (g.vx + (g.vec[0] - g.x) * k) * damp;
    g.vy = (g.vy + (g.vec[1] - g.y) * k) * damp;
    g.vz = (g.vz + (g.vec[2] - g.z) * k) * damp;
    g.x += g.vx; g.y += g.vy; g.z += g.vz;
    g.trail.push([g.x, g.y, g.z]); if (g.trail.length > 18) g.trail.shift();
    const dist = Math.hypot(g.vec[0] - g.x, g.vec[1] - g.y, g.vec[2] - g.z);
    const spd = Math.hypot(g.vx, g.vy, g.vz);
    if (dist < 0.012 && spd < 0.004) { g.landed = true; g.x = g.vec[0]; g.y = g.vec[1]; g.z = g.vec[2]; }
  }

  // gravity wells — each meaning-cluster is an attractor. Mass (and brightness)
  // grows with how many tokens (prompt + generated) have fallen into it.
  if (S.stage >= 2) {
    const t = (typeof performance !== "undefined" ? performance.now() : 0) / 1000;
    const mass = {};
    for (const tk of S.tokens) mass[tk.cluster] = (mass[tk.cluster] || 0) + 1;
    for (const g of genPts) mass[g.cluster] = (mass[g.cluster] || 0) + 1;
    for (const k in CLUSTERS) {
      if (k === "other") continue;
      const c = CLUSTERS[k].center;
      const pr = project(c[0], c[1], c[2]);
      const m = mass[k] || 0;
      const base = (46 + m * 11) * (pr.persp || 1);
      // radial glow (the well)
      const g = ctx.createRadialGradient(pr.sx, pr.sy, 0, pr.sx, pr.sy, base);
      g.addColorStop(0, hexA(CLUSTERS[k].color, m ? 0.18 : 0.07));
      g.addColorStop(1, hexA(CLUSTERS[k].color, 0));
      ctx.fillStyle = g;
      ctx.beginPath(); ctx.arc(pr.sx, pr.sy, base, 0, Math.PI * 2); ctx.fill();
      // contour rings, gently pulsing
      for (let ri = 1; ri <= 3; ri++) {
        const rr = (base * ri) / 3 * (1 + 0.05 * Math.sin(t * 1.6 + ri));
        ctx.strokeStyle = hexA(CLUSTERS[k].color, (m ? 0.10 : 0.05) * (1 - ri * 0.18));
        ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(pr.sx, pr.sy, rr, 0, Math.PI * 2); ctx.stroke();
      }
      // label the wells once we are generating
      if (S.stage >= 4) {
        ctx.fillStyle = hexA(CLUSTERS[k].color, 0.85);
        ctx.font = "600 10px Inter, sans-serif"; ctx.textAlign = "center";
        ctx.fillText("⊕ " + CLUSTERS[k].label + (m ? " ·" + m : ""), pr.sx, pr.sy + base + 12);
        ctx.textAlign = "left";
      }
    }
  }

  // background vocabulary cloud
  const order = cloud.map((c) => ({ c, pr: project(c.x, c.y, c.z) }))
                     .sort((a, b) => a.pr.depth - b.pr.depth);
  for (const { c, pr } of order) {
    const a = clamp(0.18 + pr.persp * 0.12, 0.1, 0.4);
    ctx.fillStyle = hexA(c.color, a);
    const r = 2.4 * (pr.persp || 1);
    ctx.beginPath(); ctx.arc(pr.sx, pr.sy, r, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = hexA("#b3b2c4", a * 0.7);
    ctx.font = `${10 * (pr.persp || 1)}px Inter, sans-serif`;
    ctx.fillText(c.label, pr.sx + 5, pr.sy + 3);
  }

  // attention arcs (stage 3+) — current token reads earlier tokens
  if (S.stage >= 3 && pts.length > 1) {
    const from = Math.min(S.attnFrom, pts.length - 1);
    const fp = pts[from];
    const fpr = project(fp.x, fp.y, fp.z);
    const scores = [];
    for (let j = 0; j <= from; j++) scores.push(cosine(pts[from].tok.vec, pts[j].tok.vec) * 4);
    const wts = softmax(scores, 0.7);
    for (let j = 0; j <= from; j++) {
      if (j === from) continue;
      const tp = pts[j];
      const tpr = project(tp.x, tp.y, tp.z);
      ctx.strokeStyle = hexA("#e8b873", clamp(wts[j], 0.05, 0.9));
      ctx.lineWidth = clamp(wts[j] * 6, 0.5, 5);
      ctx.beginPath();
      ctx.moveTo(fpr.sx, fpr.sy);
      const mx = (fpr.sx + tpr.sx) / 2, my = (fpr.sy + tpr.sy) / 2 - 40 * wts[j];
      ctx.quadraticCurveTo(mx, my, tpr.sx, tpr.sy);
      ctx.stroke();
    }
  }

  // sentence path
  if (pts.length > 1 && S.stage >= 1) {
    ctx.strokeStyle = hexA("#f0d9a8", 0.32);
    ctx.lineWidth = 1.4; ctx.setLineDash([4, 5]);
    ctx.beginPath();
    pts.forEach((p, i) => { const pr = project(p.x, p.y, p.z); i ? ctx.lineTo(pr.sx, pr.sy) : ctx.moveTo(pr.sx, pr.sy); });
    ctx.stroke(); ctx.setLineDash([]);
  }

  // ---- generated answer: tokens travelling into their gravity wells (stage 4) ----
  if (genPts.length) {
    const GEN = "#8fd6a6";
    // 1) the reply's path: last prompt token -> each generated token (live positions)
    ctx.strokeStyle = hexA(GEN, 0.32); ctx.lineWidth = 1.4; ctx.setLineDash([2, 4]);
    ctx.beginPath();
    const last = pts[pts.length - 1];
    if (last) { const lp = project(last.x, last.y, last.z); ctx.moveTo(lp.sx, lp.sy); }
    genPts.forEach((g) => { const pr = project(g.x, g.y, g.z); ctx.lineTo(pr.sx, pr.sy); });
    ctx.stroke(); ctx.setLineDash([]);

    // 2) motion trail — the arc each token actually flew through
    genPts.forEach((g) => {
      for (let i = 1; i < g.trail.length; i++) {
        const a = project(g.trail[i - 1][0], g.trail[i - 1][1], g.trail[i - 1][2]);
        const b = project(g.trail[i][0], g.trail[i][1], g.trail[i][2]);
        const f = i / g.trail.length;
        ctx.strokeStyle = hexA(GEN, f * 0.5);
        ctx.lineWidth = 2.6 * f; ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
      }
    });

    // 3) the live gravity pull — force line from a still-falling token to its well
    genPts.forEach((g) => {
      if (g.landed) return;
      const gp = project(g.x, g.y, g.z);
      const cc = CLUSTERS[g.cluster].center;
      const cp = project(cc[0], cc[1], cc[2]);
      ctx.strokeStyle = hexA(g.color, 0.6); ctx.lineWidth = 1.3; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(gp.sx, gp.sy); ctx.lineTo(cp.sx, cp.sy); ctx.stroke(); ctx.setLineDash([]);
      arrowHead(gp, cp, g.color);
      ctx.fillStyle = hexA(g.color, 0.9); ctx.font = "600 9px Inter, sans-serif";
      ctx.fillText("gravity → " + CLUSTERS[g.cluster].label, (gp.sx + cp.sx) / 2 + 5, (gp.sy + cp.sy) / 2 - 3);
    });

    // 4) the tokens — glowing brighter and larger while still in flight
    genPts.forEach((g) => {
      const pr = project(g.x, g.y, g.z);
      const moving = !g.landed;
      ctx.shadowColor = GEN; ctx.shadowBlur = moving ? 22 : 10;
      ctx.fillStyle = hexA(GEN, 0.95);
      ctx.beginPath(); ctx.arc(pr.sx, pr.sy, (moving ? 5.6 : 4) * (pr.persp || 1), 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0;
      ctx.strokeStyle = hexA(GEN, 0.5); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(pr.sx, pr.sy, (moving ? 10 : 8) * (pr.persp || 1), 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "#dff3e6"; ctx.font = "600 11px Inter, sans-serif";
      ctx.fillText(g.text, pr.sx + 10, pr.sy + 4);
    });
  }

  // sentence tokens (bright, labelled), depth-sorted
  const sp = pts.map((p, i) => ({ p, i, pr: project(p.x, p.y, p.z) }))
                .sort((a, b) => a.pr.depth - b.pr.depth);
  for (const { p, i, pr } of sp) {
    const sel = (S.stage === 1 && i === S.selected) || (S.stage === 3 && i === S.attnFrom);
    const R = (sel ? 8 : 6) * (pr.persp || 1);
    ctx.shadowColor = p.tok.color; ctx.shadowBlur = sel ? 22 : 12;
    ctx.fillStyle = p.tok.color;
    ctx.beginPath(); ctx.arc(pr.sx, pr.sy, R, 0, Math.PI * 2); ctx.fill();
    ctx.shadowBlur = 0;
    if (sel) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(pr.sx, pr.sy, R + 4, 0, Math.PI * 2); ctx.stroke(); }
    ctx.fillStyle = "#f3f1ea"; ctx.font = "600 13px Inter, sans-serif";
    ctx.fillText(p.tok.text, pr.sx + R + 4, pr.sy + 4);
  }

  requestAnimationFrame(draw);
}

// little arrowhead at `to`, pointing along from->to (used for the gravity pull)
function arrowHead(from, to, color) {
  const ang = Math.atan2(to.sy - from.sy, to.sx - from.sx);
  const s = 7;
  ctx.fillStyle = hexA(color, 0.8);
  ctx.beginPath();
  ctx.moveTo(to.sx, to.sy);
  ctx.lineTo(to.sx - s * Math.cos(ang - 0.42), to.sy - s * Math.sin(ang - 0.42));
  ctx.lineTo(to.sx - s * Math.cos(ang + 0.42), to.sy - s * Math.sin(ang + 0.42));
  ctx.closePath(); ctx.fill();
}

function hexA(hex, a) {
  const h = hex.replace("#", "");
  const n = h.length === 3 ? h.split("").map((c) => c + c).join("") : h;
  const r = parseInt(n.slice(0, 2), 16), g = parseInt(n.slice(2, 4), 16), b = parseInt(n.slice(4, 6), 16);
  return `rgba(${r},${g},${b},${a})`;
}

/* ================================================================== *
 *  PANELS — one per stage
 * ================================================================== */
function renderStepper() {
  els.stepper.innerHTML = "";
  STAGES.forEach((st, i) => {
    const d = document.createElement("button");
    d.className = "step-dot" + (i === S.stage ? " active" : "") + (i < S.stage ? " done" : "");
    d.innerHTML = `<div class="n">Step ${i + 1}</div><div class="t">${st.title}</div>`;
    d.onclick = () => goStage(i);
    els.stepper.appendChild(d);
  });
}

function navRow() {
  const prev = S.stage > 0 ? `<button class="btn btn--sm" id="prevBtn">← Back</button>` : `<span></span>`;
  const next = S.stage < STAGES.length - 1
    ? `<button class="btn btn--sm btn--gold" id="nextBtn">Next: ${STAGES[S.stage + 1].title} →</button>`
    : `<button class="btn btn--sm" id="restartBtn">↻ Start over</button>`;
  return `<div class="nav-row">${prev}<span class="spacer"></span>${next}</div>`;
}
function wireNav() {
  const p = document.getElementById("prevBtn"); if (p) p.onclick = () => goStage(S.stage - 1);
  const n = document.getElementById("nextBtn"); if (n) n.onclick = () => goStage(S.stage + 1);
  const r = document.getElementById("restartBtn"); if (r) r.onclick = () => goStage(0);
}

function renderPanel() {
  const st = STAGES[S.stage];
  els.badge.textContent = st.badge;
  const fns = [panelTokens, panelEmbed, panelSpace, panelAttn, panelPredict];
  els.panel.classList.remove("fade-in"); void els.panel.offsetWidth; els.panel.classList.add("fade-in");
  fns[S.stage]();
  wireNav();
}

/* --- step 1: tokens --- */
function panelTokens() {
  const legend = Object.keys(CLUSTERS).filter((k) => k !== "other")
    .map((k) => `<span><i style="background:${CLUSTERS[k].color}"></i>${CLUSTERS[k].label}</span>`).join("");
  els.panel.innerHTML = `
    <p class="eyebrow">Step 1 · Tokenize</p>
    <h2 class="serif">The model never sees words</h2>
    <p class="desc">Your sentence is chopped into <b>tokens</b> — whole words, word-pieces, or punctuation —
      and each is swapped for a number (its <b>id</b>) from a fixed vocabulary of ~50,000 entries.
      "<b>${escapeHtml(S.text)}</b>" became <b>${S.tokens.length}</b> tokens.</p>
    <div class="tokens" id="tokwrap"></div>
    <div class="legend">${legend}</div>
    <p class="note">Colour = the rough <b>family of meaning</b> each token belongs to. That family decides
      where it will land in the space next.</p>
    ${navRow()}`;
  const wrap = document.getElementById("tokwrap");
  S.tokens.forEach((t, i) => {
    const el = document.createElement("div");
    el.className = "tok"; el.dataset.cluster = t.cluster;
    el.innerHTML = `<span class="txt">${escapeHtml(t.text)}</span><span class="id">#${t.id}</span>`;
    wrap.appendChild(el);
    setTimeout(() => el.classList.add("in"), 90 * i + 60);
  });
}

/* --- step 2: embeddings --- */
function panelEmbed() {
  const opts = S.tokens.map((t, i) => `<option value="${i}"${i === S.selected ? " selected" : ""}>${escapeHtml(t.text)}</option>`).join("");
  els.panel.innerHTML = `
    <p class="eyebrow">Step 2 · Embed</p>
    <h2 class="serif">Each token becomes a vector</h2>
    <p class="desc">Every id is looked up in a giant table and replaced by a list of numbers — a
      <b>${DIM}-dimensional vector</b> (real models use hundreds to thousands). Similar meanings get
      similar numbers, which is why related words end up close together.</p>
    <div class="embed-tok">Showing token:
      <select id="tokpick">${opts}</select></div>
    <div class="vec" id="vec"></div>
    <div class="veclabel"><span>dim 0</span><span>← each square is one number, blue −  /  gold + →</span><span>dim ${DIM - 1}</span></div>
    <div class="vecnums" id="vecnums"></div>
    <p class="note">The first three numbers are this token's <b>coordinates in space</b> (shown on the left).
      The rest carry finer shades of meaning.</p>
    ${navRow()}`;
  document.getElementById("tokpick").onchange = (e) => { S.selected = +e.target.value; drawVec(); };
  drawVec();
}
function drawVec() {
  const t = S.tokens[S.selected]; if (!t) return;
  const wrap = document.getElementById("vec"); wrap.innerHTML = "";
  t.vec.forEach((v) => {
    const c = document.createElement("div"); c.className = "cell";
    const a = clamp(Math.abs(v) / 1.2, 0.12, 1);
    c.style.background = v >= 0 ? hexA("#e8b873", a) : hexA("#6fa8dc", a);
    c.title = v.toFixed(3);
    wrap.appendChild(c);
  });
  document.getElementById("vecnums").textContent =
    "[ " + t.vec.map((v) => v.toFixed(2)).join(", ") + " ]";
}

/* --- step 3: space --- */
function panelSpace() {
  // nearest neighbours of the last token, for flavour
  const last = S.tokens[S.tokens.length - 1];
  let near = "";
  if (last) {
    const sims = Object.keys(VOCAB)
      .filter((w) => w !== last.text)
      .map((w) => ({ w, s: cosine(last.vec, embed(w)) }))
      .sort((a, b) => b.s - a.s).slice(0, 4)
      .map((x) => `<span class="kbd">${x.w}</span>`).join(" ");
    near = `<p class="note">Closest neighbours of <b>"${escapeHtml(last.text)}"</b> in this space: ${sims}.
      Meaning becomes <b>distance</b>.</p>`;
  }
  els.panel.innerHTML = `
    <p class="eyebrow">Step 3 · Position</p>
    <h2 class="serif">Every token takes a place</h2>
    <p class="desc">Those vectors are <b>points in space</b>. We can only see three dimensions, so the view on
      the left is a shadow of a much higher-dimensional cloud. Words that mean similar things form
      <b>neighbourhoods</b>. The gold dashed line is your sentence, in order.</p>
    <div class="legend">${Object.keys(CLUSTERS).filter((k) => k !== "other")
      .map((k) => `<span><i style="background:${CLUSTERS[k].color}"></i>${CLUSTERS[k].label}</span>`).join("")}</div>
    ${near}
    <p class="note">Drag the cloud to rotate it, scroll to zoom, or flip to <span class="kbd">2D</span>
      to see the flattened map.</p>
    ${navRow()}`;
}

/* --- step 4: attention --- */
function panelAttn() {
  const n = S.tokens.length;
  // attention matrix (causal): row i attends to columns 0..i
  const M = [];
  for (let i = 0; i < n; i++) {
    const sc = [];
    for (let j = 0; j < n; j++) sc.push(j <= i ? cosine(S.tokens[i].vec, S.tokens[j].vec) * 4 : -1e9);
    M.push(softmax(sc, 0.7).map((p, j) => (j <= i ? p : 0)));
  }
  const cell = `minmax(0,1fr)`;
  const grid = `grid-template-columns: 2.4rem repeat(${n}, ${cell});`;
  let cells = `<div class="hdr"></div>` + S.tokens.map((t) => `<div class="hdr">${escapeHtml(t.text)}</div>`).join("");
  for (let i = 0; i < n; i++) {
    cells += `<div class="hdr" style="justify-content:flex-end;padding-right:.3rem">${escapeHtml(S.tokens[i].text)}</div>`;
    for (let j = 0; j < n; j++) {
      const v = M[i][j];
      cells += `<div class="ac" style="background:${hexA("#e8b873", clamp(v, 0, 1) * 0.95)}">${v > 0.14 ? Math.round(v * 100) : ""}</div>`;
    }
  }
  els.panel.innerHTML = `
    <p class="eyebrow">Step 4 · Attention</p>
    <h2 class="serif">Tokens read each other</h2>
    <p class="desc">Before predicting anything, every token <b>looks at the others</b> and decides how much
      each one matters to it. Brighter = more attention. This is how "<b>you</b>" knows it follows "<b>are</b>",
      and how the model grasps that this is a <b>question about you</b>.</p>
    <div class="attn" style="${grid}">${cells}</div>
    <p class="attn-cap">Row = the token doing the looking · column = the token being looked at
      (each looks only at itself and what came before).</p>
    <p class="note">On the left, the gold arcs show the <b>last</b> token's attention reaching back through space.</p>
    ${navRow()}`;
  S.attnFrom = n - 1;
}

/* --- step 5: prediction --- */
function panelPredict() {
  els.panel.innerHTML = `
    <p class="eyebrow">Step 5 · Predict</p>
    <h2 class="serif">Build the answer, one token at a time</h2>
    <p class="desc">Now the model does the only thing it ever does: guess the <b>next token</b>. It scores every
      word in its vocabulary, turns the scores into probabilities, picks one, appends it, and <b>repeats</b> —
      feeding its own output back in. Watch the reply assemble itself.</p>
    <div class="answer-box" id="answerBox"><span class="cursor">▍</span></div>
    <div class="cands" id="cands"></div>
    <div class="gen-row">
      <button class="btn btn--sm btn--gold" id="genBtn">▶ Generate</button>
      <button class="btn btn--sm" id="stepBtn">Step one token</button>
    </div>
    <p class="note">Watch the canvas: each new token is <b>launched from the end of your sentence</b> and
      <b>pulled by gravity</b> into the meaning-well it belongs to (greetings, feelings, …). The brighter a well,
      the more tokens have fallen into it. The trail is the path it flew.</p>
    ${navRow()}`;
  document.getElementById("genBtn").onclick = () => runGeneration();
  document.getElementById("stepBtn").onclick = () => stepGeneration();
  renderAnswer();
}

function renderAnswer() {
  const box = document.getElementById("answerBox"); if (!box) return;
  const shown = S.answer.slice(0, S.answerShown);
  box.innerHTML = shown.map((t) => `<span class="a-tok in">${/[?!.,]/.test(t) ? "" : " "}${escapeHtml(t)}</span>`).join("")
    + (S.answerShown < S.answer.length ? `<span class="cursor">▍</span>` : "");
  // candidate bars for the *next* token
  const cw = document.getElementById("cands"); if (!cw) return;
  if (S.answerShown >= S.answer.length) {
    cw.innerHTML = `<p class="note" style="margin-top:0">Done. The model emitted an end-of-text token and stopped.
      That whole reply was just "what token comes next?" run ${S.answer.length} times.</p>`;
    return;
  }
  const trueTok = S.answer[S.answerShown];
  const cands = candidates(trueTok, hashStr(S.text) + S.answerShown * 9176 + 1);
  cw.innerHTML = `<p class="note" style="margin:0 0 .2rem">Candidates for token #${S.answerShown + 1}:</p>` +
    cands.map((c) => {
      const pick = c.t === trueTok && c.p === Math.max(...cands.map((x) => x.p));
      return `<div class="cand ${pick ? "pick" : ""}">
        <span class="name">${escapeHtml(c.t)}</span>
        <span class="bar"><i style="width:0" data-w="${(c.p * 100).toFixed(0)}%"></i></span>
        <span class="pct">${(c.p * 100).toFixed(0)}%</span></div>`;
    }).join("");
  requestAnimationFrame(() => cw.querySelectorAll(".bar i").forEach((i) => (i.style.width = i.dataset.w)));
}

function lastSpacePos() {
  if (genPts.length) { const g = genPts[genPts.length - 1]; return [g.x, g.y, g.z]; }
  const p = pts[pts.length - 1];
  return p ? [p.x, p.y, p.z] : [0, 0, 0];
}

function stepGeneration() {
  if (S.answerShown >= S.answer.length) return;
  const tok = S.answer[S.answerShown];
  const vec = embed(tok);
  const ck = clusterOf(tok);
  const [sx, sy, sz] = lastSpacePos();
  // launch with a sideways kick (perpendicular to the target) + a little lift, so
  // the token ARCS into its gravity well instead of sliding straight in.
  const dx = vec[0] - sx, dz = vec[2] - sz;
  let cx = -dz, cz = dx;                       // perpendicular in the x-z plane
  const cl = Math.hypot(cx, cz) || 1;
  const kick = 0.055;
  genPts.push({
    text: tok, vec, cluster: ck, color: CLUSTERS[ck].color,
    x: sx, y: sy, z: sz,
    vx: (cx / cl) * kick, vy: 0.05, vz: (cz / cl) * kick,
    landed: false, trail: [],
  });
  S.answerShown++;
  renderAnswer();
}

function runGeneration() {
  clearInterval(genTimer);
  if (S.answerShown >= S.answer.length) { S.answerShown = 0; genPts = []; renderAnswer(); }
  genTimer = setInterval(() => {
    if (S.answerShown >= S.answer.length) { clearInterval(genTimer); renderAnswer(); return; }
    stepGeneration();
  }, 650);
}

/* ================================================================== *
 *  CONTROL
 * ================================================================== */
function escapeHtml(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

function goStage(i) {
  i = clamp(i, 0, STAGES.length - 1);
  clearInterval(genTimer);
  S.stage = i;
  // sensible camera per stage
  if (i >= 2) S.autoRotate = true;
  if (i === 4) { S.answerShown = 0; genPts = []; }
  els.hint.textContent = i === 4
    ? "tokens fall into their gravity wells · drag to rotate"
    : (S.dim === 3 ? "drag to rotate · scroll to zoom" : "flattened 2D map · scroll to zoom");
  renderStepper();
  renderPanel();
}

function run(text) {
  S.text = (text || "").trim() || "hi how are you";
  els.input.value = S.text;
  S.tokens = tokenize(S.text);
  S.answer = splitAnswer(answerFor(S.text));
  S.answerShown = 0;
  S.selected = 0;
  syncPoints();
  goStage(0);
}

/* prompt + examples */
els.run.onclick = () => run(els.input.value);
els.input.addEventListener("keydown", (e) => { if (e.key === "Enter") run(els.input.value); });
document.querySelectorAll(".chip-ex").forEach((c) => (c.onclick = () => run(c.textContent)));

/* dim switch */
els.dimsw.querySelectorAll("button").forEach((b) => {
  b.onclick = () => {
    S.dim = +b.dataset.dim;
    els.dimsw.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    els.hint.textContent = S.dim === 3 ? "drag to rotate · scroll to zoom" : "flattened 2D map · scroll to zoom";
  };
});

/* drag to rotate + scroll to zoom */
els.canvas.addEventListener("pointerdown", (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; els.canvas.setPointerCapture(e.pointerId); });
els.canvas.addEventListener("pointermove", (e) => {
  if (!dragging) return;
  S.yaw += (e.clientX - lastX) * 0.008;
  S.pitch = clamp(S.pitch + (e.clientY - lastY) * 0.008, -1.4, 1.4);
  lastX = e.clientX; lastY = e.clientY;
});
els.canvas.addEventListener("pointerup", () => (dragging = false));
els.canvas.addEventListener("wheel", (e) => { e.preventDefault(); S.zoom = clamp(S.zoom * (e.deltaY > 0 ? 0.92 : 1.08), 0.5, 3); }, { passive: false });

/* boot */
run("hi how are you");
requestAnimationFrame(draw);
