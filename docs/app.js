// Interactive charts and tabbed results explorer for LiveOPD project page.
// All data points match paper/liveopd-arxiv-v2.pdf and results/*.csv verbatim.

const DRIFT_DATA = [
  { alpha: 0.00, drift: 0.89867, corr: 0.012446, acc279: 66.59, caps279: 100, peakCaps: 454, node: "N2" },
  { alpha: 0.25, drift: 0.60664, corr: 0.009578, acc279: 62.04, caps279: 9,   peakCaps: 118, node: "B300" },
  { alpha: 0.50, drift: 0.14955, corr: 0.001809, acc279: 67.54, caps279: 67,  peakCaps: 67,  node: "B300" },
  { alpha: 0.75, drift: 0.02036, corr: 0.001204, acc279: 68.06, caps279: 75,  peakCaps: 89,  node: "B300" },
  { alpha: 1.00, drift: 0.00280, corr: 0.000148, acc279: 67.19, caps279: 14,  peakCaps: 77,  node: "N2" },
  { alpha: 1.25, drift: 0.00180, corr: 0.000076, acc279: 68.01, caps279: 13,  peakCaps: 23,  node: "B300" },
  { alpha: 1.50, drift: 0.00207, corr: 0.000046, acc279: 67.28, caps279: 20,  peakCaps: 20,  node: "B300" },
  { alpha: 2.00, drift: 0.00158, corr: 0.000019, acc279: 66.77, caps279: 19,  peakCaps: 20,  node: "B300" },
];

const TRAJ_SERIES = [
  { name: "α = 1.0 Retain", color: "#2b6cb0", dash: "", pts: [[0, 68.11, 77], [1, 68.08, 47], [2, 67.19, 14]] },
  { name: "Sync (α = 1.0)", color: "#64748b", dash: "4 3", pts: [[0, 67.47, 33], [1, 66.15, 18], [2, 66.58, 14]] },
  { name: "α = 0.0 Rebuild KV", color: "#b83a3a", dash: "6 3", pts: [[0, 66.36, 534], [1, 60.97, 55], [2, 67.84, 283]] },
  { name: "α = 0.0 Retain KV", color: "#d96b27", dash: "", pts: [[0, 66.11, 454], [1, 57.76, 37], [2, 66.59, 100]] },
  { name: "α = 0.25 Retain KV", color: "#d98245", dash: "7 3 2 3", pts: [[1, 68.98, 118], [2, 62.04, 9]] },
];

const SPEEDUP_BARS = [
  { suite: "Math 7k", label: "Sync U=1", speed: 1.00, step: 112.9, wait: "76.5%", acc: "66.7%", color: "#94a3b8" },
  { suite: "Math 7k", label: "α=1 U=16", speed: 2.19, step: 51.5, wait: "47.7%", acc: "66.7%", color: "#2b6cb0" },
  { suite: "Math 7k", label: "α=1 U=4",  speed: 2.25, step: 50.2, wait: "47.4%", acc: "66.8%", color: "#1f7a6f" },
  { suite: "Math 7k", label: "α=1.25 U=16", speed: 2.12, step: 53.2, wait: "49.6%", acc: "67.0%", color: "#163e64" },
  { suite: "Agents 64k", label: "Sync U=1", speed: 1.00, step: 573.9, wait: "93.9%", acc: "25.9%", color: "#94a3b8" },
  { suite: "Agents 64k", label: "α=1 U=4",  speed: 6.31, step: 91.0,  wait: "62.2%", acc: "25.6%", color: "#1f7a6f" },
  { suite: "Agents 64k", label: "α=1 U=16", speed: 6.06, step: 94.7,  wait: "63.7%", acc: "25.0%", color: "#2b6cb0" },
  { suite: "Agents 64k", label: "α=0 cen.", speed: 4.72, step: 121.6, wait: "75.2%", acc: "21.9%", color: "#d96b27" },
];

const TABLES = {
  p1: {
    headers: ["Method / Baseline", "@186 (trunc.)", "@279 (trunc.)", "Rec. (%)", "Key takeaway"],
    rows: [
      { cells: ["Sync, α=1.0 (U=1)", "66.8% (17)", "66.7% (15)", "69.5", "Synchronous anchor"] },
      { cells: ["Sync, α=1.25 (U=1)", "66.3% (16)", "66.5% (16)", "69.2", "−0.16 pp vs. sync α=1"] },
      { cls: "danger", cells: ["Async α=0, Retain", "60.0% (26)", "63.3% (141)", "62.1", "Oscillates; severe trunc."] },
      { cells: ["Async α=0, U=4", "65.3% (13)", "68.8% (82)", "74.1", "Small U averts crash; 5× trunc."] },
      { cls: "danger", cells: ["Async α=0, Rebuild KV", "61.0% (55)", "67.8% (283)", "72.1", "Still crashes; 20× matched (9.8× mean)"] },
      { cls: "danger", cells: ["Async α=0, Centered", "65.4% (120)", "60.8% (8)", "56.6", "Worst final accuracy"] },
      { cls: "danger", cells: ["Async α=0.25", "69.0% (118)", "62.0% (9)", "59.4", "Mid-checkpoint trap (−6.94 pp)"] },
      { cells: ["Async α=0.50 / 0.75", "66.1 / 67.5%", "67.5 / 68.1% (67/75)", "71–73", "Hidden truncation bloat"] },
      { cls: "highlight", cells: ["Async α=1.0 (U=16)", "67.4% (29)", "66.7% (29)", "69.5", "Matches sync (2.19× on 8×H200)"] },
      { cls: "highlight", cells: ["Async α=1.0 (U=4)", "67.1% (20)", "66.8% (16)", "69.8", "Matches sync (2.25× on 8×H200)"] },
      { cls: "highlight", cells: ["Async α=1.25 (U=16)", "66.6% (26)", "67.0% (18)", "70.3", "Low caps (18 vs. 29 at α=1.0 U=16); default math (2.12×)"] },
      { cells: ["Async α=1.50 / 2.00", "66.4 / 67.0%", "66.6 / 67.4% (18/17)", "69–71", "Stable plateau through α=2.0"] },
      { cells: ["Async α=1.0, Rebuild / Cen.", "66.8 / 66.2%", "66.8 / 66.8% (16/18)", "69.9", "Parity with Retain α=1.0"] },
      { cells: ["Async PPO clip", "66.9% (19)", "66.6% (14)", "69.3", "Competitive on non-thinking math"] },
      { cells: ["Async α=1.25, w=1 (no TIS)", "66.8% (37)", "66.7% (17)", "69.6", "−0.43 pp; 1,644× drift (s1234)"] },
    ],
    note: "Pair 1: Qwen3-4B-RL-Math → Qwen3-1.7B, 36 full-epoch LR=1e-6 runs, \\boxed{} grading, 3,600 eval trials. Full per-run logs in results/ and Table 15 of the PDF.",
  },
  p2: {
    headers: ["Method / Baseline", "@279 (trunc.)", "Rec. (%)", "Key takeaway"],
    rows: [
      { cells: ["Sync, α=1.0 (U=1)", "58.3% (10)", "86.8", "Highest mean; sync anchor"] },
      { cells: ["Sync, α=1.25 (U=1)", "57.3% (10)", "81.7", "−1.11 pp vs. sync α=1"] },
      { cls: "danger", cells: ["Async α=0, Retain", "55.6% (43)", "72.5", "−1.2 pp vs. α=1; 3× trunc."] },
      { cls: "danger", cells: ["Async α=0, Rebuild", "55.4% (77)", "71.2", "No fix; up to 104 caps"] },
      { cls: "danger", cells: ["Async α=0, Centered", "53.7% (78)", "61.7", "Worst final accuracy"] },
      { cells: ["Async α=0.25", "57.2% (6)", "81.0", "Sharp step; ~16% shorter"] },
      { cells: ["Async α=0.50 / 0.75 / 1.50 / 2.00", "57.8 / 58.2 / 57.4 / 58.5%", "82–88", "Plateau by α=0.50 (9–18 caps)"] },
      { cls: "highlight", cells: ["Async α=1.0 (U=16)", "56.9% (14)", "79.0", "Baseline async"] },
      { cls: "highlight", cells: ["Async α=1.25 (U=16)", "58.1% (13)", "85.7", "Consistently beats α=1"] },
      { cells: ["Async α=1.25, w=1 (no TIS)", "57.6% (10)", "83.1", "−1.08 pp; drift med. 0.49"] },
      { cells: ["Async α=1.0, Reb. / Cen.", "56.6 / 57.8% (11/13)", "77.8 / 84.4", "No KV gain; cen. matches 1.25"] },
      { cells: ["Async PPO clip", "56.5% (6)", "77.3", "Shortens <think> chains by 10.5%–22.4%"] },
    ],
    note: "Pair 2: JustRL-1.5B → R1-Distill-Qwen-1.5B (untied <think>), 29 full-epoch LR=1e-6 runs, 1,600 eval trials. Full per-run splits in Table 16 of the PDF.",
  },
  tb21: {
    headers: ["Arm (8×H200, 125 steps)", "Valid (%)", "Step (s)", "Speedup", "Key takeaway"],
    rows: [
      { cells: ["Teacher (Qwen3.6-27B)", "44.2%", "—", "—", "Upper bound (310/701 valid)"] },
      { cells: ["Prior base (Qwen3.5-9B)", "20.1%", "—", "—", "Base student (142/705 valid)"] },
      { cells: ["Sync, α=1 (U=1)", "25.9%", "573.9", "1.00×", "93.9% barrier wait share"] },
      { cls: "highlight", cells: ["Async α=1, U=4", "25.6%", "91.0", "6.31×", "Matches sync; 62.2% wait share"] },
      { cells: ["Async α=0, U=4 (unc.)", "27.3%", "—", "—", "Small U masks α=0 failure"] },
      { cls: "highlight", cells: ["Async α=1, U=16 (unc.)", "25.0%", "94.7", "6.06×", "Healthy at large sync gap"] },
      { cls: "danger", cells: ["Async α=0, U=16 (unc.)", "5.5%", "—", "—", "Collapses (−19.5 pp, 472× mismatch)"] },
      { cells: ["Async α=0, U=16 (cen.)", "21.9%", "121.6", "4.72×", "Dampens collapse; +28.4% slower"] },
    ],
    note: "Pillar 3: Terminal-Bench 2.1 (89 tasks × 8 = 712 planned trials), tmax-4k sub4k. Full audited counts, bootstrap 95% CIs, and Manski bounds in Table 17 of the PDF.",
  },
  lr: {
    headers: ["LR", "α", "@186 (trunc.)", "@279 (trunc.)", "Med. drift", "Note"],
    rows: [
      { cells: ["3×10⁻⁶", "1.00", "66.3% (23)", "66.3% (22)", "0.142", "Stable baseline"] },
      { cells: ["3×10⁻⁶", "1.25", "66.6% (14)", "65.7% (17)", "0.016", "8.8× lower drift"] },
      { cells: ["3×10⁻⁶", "2.00", "59.8% (130)", "67.4% (42)", "0.008", "Lowest med. drift; transient @186 dip"] },
      { cls: "danger", cells: ["1×10⁻⁵", "1.00", "57.3% (85)", "65.0% (73)", "2.712", "Mid-epoch crash; severe drift"] },
      { cls: "highlight", cells: ["1×10⁻⁵", "2.00", "64.5% (14)", "65.1% (15)", "0.144", "18.8× lower drift; +7.3 pp @186; 6.1× fewer caps"] },
    ],
    note: "Higher learning rates push the stability optimum above α=1 toward α=2.0 (Pair 1 controls, Table 20 in PDF).",
  },
  related: {
    headers: ["Dimension", "AsyncOPD (NeurIPS 2026)", "f-OPD (NeurIPS 2026)", "LiveOPD (this work)"],
    rows: [
      { cells: ["Core lever", "Forward vs. reverse KL & teacher cache", "Sample freshness score, KL penalty, refresh", "Advantage baseline freshness α in A_α"] },
      { cells: ["Teacher feedback", "MC teacher cache (64/prefix; also 1)", "Relabeled under current context c_i^t", "Strictly 1 scalar log t(y) / token"] },
      { cells: ["Extra replay / ckpts", "Reconstructs attention KV state", "Stale ckpts + aligned-token replay + refresh", "Zero extra passes, zero discards"] },
      { cells: ["KV cache policy", "Rebuild", "Not isolated", "Decoupled; Retain matches Rebuild at α=1"] },
      { cells: ["Observed speedup", "1.6×–3.8× (math)", "1.46× (coding agents)", "2.12×–2.25× (math), 6.06×–6.31× (64k TB2.1)"] },
    ],
    note: "Under a frozen, deterministic, fixed-context teacher, f-OPD's supervision drift vanishes (their Remark A.6). LiveOPD is composable with f-OPD when teacher contexts mutate.",
  },
};

const tip = document.getElementById("tooltip");
function showTip(evt, title, rows) {
  tip.textContent = "";
  const strong = document.createElement("strong");
  strong.textContent = title;
  tip.appendChild(strong);
  rows.forEach(([label, value, tail]) => {
    tip.appendChild(document.createElement("br"));
    if (label) tip.appendChild(document.createTextNode(label + ": "));
    const b = document.createElement("b");
    b.textContent = value;
    tip.appendChild(b);
    if (tail) tip.appendChild(document.createTextNode(tail));
  });
  tip.style.display = "block";
  const pad = 14;
  const x = Math.min(window.innerWidth - tip.offsetWidth - pad, evt.clientX + 14);
  const y = Math.min(window.innerHeight - tip.offsetHeight - pad, evt.clientY + 14);
  tip.style.left = Math.max(pad, x) + "px";
  tip.style.top = Math.max(pad, y) + "px";
}
function hideTip() {
  tip.style.display = "none";
}

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== null) node.textContent = text;
  return node;
}

// Chart 1: 8-point alpha phase cliff (log scale, toggleable drift vs |corr|)
function renderDriftChart(metric = "drift") {
  const svg = document.getElementById("chart-drift");
  svg.innerHTML = "";
  const W = 500, H = 285, m = { l: 58, r: 22, t: 24, b: 44 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const isDrift = metric === "drift";
  const yMin = isDrift ? -3.1 : -5.1;
  const yMax = isDrift ? 0.35 : -1.5;
  const ticks = isDrift
    ? [[-3, "0.001"], [-2, "0.01"], [-1, "0.1"], [0, "1.0"]]
    : [[-5, "1e-5"], [-4, "1e-4"], [-3, "1e-3"], [-2, "0.01"]];
  const color = isDrift ? "#d96b27" : "#2b6cb0";

  const sx = (a) => m.l + ((a + 0.1) / 2.2) * pw;
  const sy = (v) => m.t + ((yMax - Math.log10(v)) / (yMax - yMin)) * ph;

  // Quadrant shading
  svg.appendChild(el("rect", { x: m.l, y: m.t, width: sx(1) - m.l, height: ph, fill: "#fdf3ea", opacity: 0.7 }));
  svg.appendChild(el("rect", { x: sx(1), y: m.t, width: m.l + pw - sx(1), height: ph, fill: "#eef6f1", opacity: 0.8 }));

  // Grid & y ticks
  ticks.forEach(([exp, lbl]) => {
    const y = sy(Math.pow(10, exp));
    svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: "#cbd5e1", "stroke-dasharray": "3 3", "stroke-width": 1 }));
    svg.appendChild(el("text", { x: m.l - 8, y: y + 4, "text-anchor": "end", fill: "#64748b", "font-size": 10.5 }, lbl));
  });

  // alpha = 1 boundary
  svg.appendChild(el("line", { x1: sx(1), x2: sx(1), y1: m.t, y2: m.t + ph, stroke: "#1f7a6f", "stroke-dasharray": "5 4", "stroke-width": 1.6 }));
  svg.appendChild(el("text", { x: sx(1) + 6, y: m.t + 16, fill: "#1f7a6f", "font-size": 10.5, "font-weight": 700 }, "α = 1 boundary"));

  // X ticks
  [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0].forEach((a) => {
    const x = sx(a);
    svg.appendChild(el("text", { x, y: m.t + ph + 16, "text-anchor": "middle", fill: a === 1 ? "#2b6cb0" : "#64748b", "font-size": 10.5, "font-weight": a === 1 ? 700 : 400 }, a === 0 ? "0" : a === 1 ? "1" : a === 2 ? "2" : String(a)));
  });

  // Axes
  svg.appendChild(el("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "none", stroke: "#94a3b8", "stroke-width": 1 }));
  svg.appendChild(el("text", { x: m.l + pw / 2, y: H - 8, "text-anchor": "middle", fill: "#334155", "font-size": 11.5, "font-weight": 600 }, "Advantage baseline freshness α"));
  svg.appendChild(el("text", { x: 16, y: m.t + ph / 2, transform: `rotate(-90 16 ${m.t + ph / 2})`, "text-anchor": "middle", fill: "#334155", "font-size": 11.5, "font-weight": 600 }, isDrift ? "Median sc_drift_share (log)" : "Mean |sc_correction| (log)"));

  // Line
  const d = DRIFT_DATA.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.alpha).toFixed(1)},${sy(p[metric]).toFixed(1)}`).join(" ");
  svg.appendChild(el("path", { d, fill: "none", stroke: color, "stroke-width": 2.6, "stroke-linejoin": "round" }));

  // Drop badge
  svg.appendChild(el("text", { x: sx(1.52), y: sy(isDrift ? 0.015 : 0.0005), "text-anchor": "middle", fill: "#163e64", "font-size": 11.5, "font-weight": 800 }, isDrift ? "569× drop" : "655× drop"));

  // Points with hover
  DRIFT_DATA.forEach((p) => {
    const cx = sx(p.alpha), cy = sy(p[metric]);
    const c = el("circle", { cx, cy, r: 5.5, fill: p.alpha < 1 ? "#d96b27" : p.alpha === 1 ? "#2b6cb0" : "#1f7a6f", stroke: "#fff", "stroke-width": 1.8, style: "cursor:pointer" });
    const title = `α = ${p.alpha.toFixed(2)} (${p.node})`;
    const rows = [
      ["Med. drift", p.drift.toFixed(5)],
      ["Mean |corr|", p.corr.toFixed(6)],
      ["@279 acc", `${p.acc279.toFixed(2)}%`, ` · caps: ${p.caps279} (peak ${p.peakCaps})`],
    ];
    c.addEventListener("mousemove", (e) => { c.setAttribute("r", 7.5); showTip(e, title, rows); });
    c.addEventListener("mouseleave", () => { c.setAttribute("r", 5.5); hideTip(); });
    svg.appendChild(c);
  });
}

// Chart 2: Pair 1 trajectories (Step 93 -> 186 -> 279)
function renderTrajChart() {
  const svg = document.getElementById("chart-traj");
  svg.innerHTML = "";
  const W = 500, H = 285, m = { l: 50, r: 22, t: 24, b: 56 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const xPos = [m.l + 44, m.l + pw / 2, m.l + pw - 44];
  const xLbl = ["Step 93", "Step 186", "Step 279"];
  const yMin = 56, yMax = 70.5;
  const sy = (v) => m.t + ((yMax - v) / (yMax - yMin)) * ph;

  [56, 60, 64, 68].forEach((v) => {
    const y = sy(v);
    svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: "#cbd5e1", "stroke-dasharray": "3 3", "stroke-width": 1 }));
    svg.appendChild(el("text", { x: m.l - 8, y: y + 4, "text-anchor": "end", fill: "#64748b", "font-size": 10.5 }, `${v}%`));
  });
  xPos.forEach((x, i) => svg.appendChild(el("text", { x, y: m.t + ph + 16, "text-anchor": "middle", fill: "#475569", "font-size": 10.5, "font-weight": 600 }, xLbl[i])));
  svg.appendChild(el("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "none", stroke: "#94a3b8", "stroke-width": 1 }));
  svg.appendChild(el("text", { x: 16, y: m.t + ph / 2, transform: `rotate(-90 16 ${m.t + ph / 2})`, "text-anchor": "middle", fill: "#334155", "font-size": 11.5, "font-weight": 600 }, "Math macro accuracy (%)"));

  TRAJ_SERIES.forEach((s) => {
    const d = s.pts.map(([xi, acc], idx) => `${idx === 0 ? "M" : "L"}${xPos[xi].toFixed(1)},${sy(acc).toFixed(1)}`).join(" ");
    svg.appendChild(el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2.4, "stroke-dasharray": s.dash || "none" }));
    s.pts.forEach(([xi, acc, caps]) => {
      const c = el("circle", { cx: xPos[xi], cy: sy(acc), r: 5, fill: s.color, stroke: "#fff", "stroke-width": 1.6, style: "cursor:pointer" });
      const rows = [
        [xLbl[xi], `${acc.toFixed(2)}%`],
        ["32k eval caps", `${caps} / 3,600`],
      ];
      c.addEventListener("mousemove", (e) => { c.setAttribute("r", 7); showTip(e, s.name, rows); });
      c.addEventListener("mouseleave", () => { c.setAttribute("r", 5); hideTip(); });
      svg.appendChild(c);
    });
  });

  // Compact legend below x-axis
  let lx = m.l;
  const ly1 = H - 22, ly2 = H - 7;
  TRAJ_SERIES.forEach((s, idx) => {
    const ly = idx < 3 ? ly1 : ly2;
    if (idx === 3) lx = m.l + 46;
    svg.appendChild(el("line", { x1: lx, x2: lx + 16, y1: ly - 3, y2: ly - 3, stroke: s.color, "stroke-width": 2.4, "stroke-dasharray": s.dash || "none" }));
    svg.appendChild(el("text", { x: lx + 20, y: ly, fill: "#334155", "font-size": 10 }, s.name));
    lx += 132;
  });
}

// Chart 3: 8xH200 speedup bars
function renderSpeedupChart() {
  const svg = document.getElementById("chart-speedup");
  svg.innerHTML = "";
  const W = 960, H = 250, m = { l: 54, r: 24, t: 32, b: 46 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const yMax = 7.2;
  const sy = (v) => m.t + ((yMax - v) / yMax) * ph;

  [1, 3, 5, 7].forEach((v) => {
    const y = sy(v);
    svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: "#cbd5e1", "stroke-dasharray": "3 3", "stroke-width": 1 }));
    svg.appendChild(el("text", { x: m.l - 10, y: y + 4, "text-anchor": "end", fill: "#64748b", "font-size": 11 }, `${v}×`));
  });

  const positions = [100, 195, 290, 385, 555, 655, 755, 855];
  svg.appendChild(el("line", { x1: 470, x2: 470, y1: m.t - 6, y2: m.t + ph, stroke: "#94a3b8", "stroke-dasharray": "5 4", "stroke-width": 1.1 }));
  svg.appendChild(el("text", { x: 242, y: 18, "text-anchor": "middle", fill: "#163e64", "font-size": 12.5, "font-weight": 700 }, "Math 7k (timing: N2 8×H200; acc: mean)"));
  svg.appendChild(el("text", { x: 705, y: 18, "text-anchor": "middle", fill: "#163e64", "font-size": 12.5, "font-weight": 700 }, "Multi-Turn Agents 64k — TB2.1 (N1/N2/N3, 8×H200)"));

  SPEEDUP_BARS.forEach((b, i) => {
    const cx = positions[i], bw = 54, x = cx - bw / 2, y = sy(b.speed), h = m.t + ph - y;
    const rect = el("rect", { x, y, width: bw, height: h, rx: 5, fill: b.color, style: "cursor:pointer" });
    const rows = [
      ["Speedup", `${b.speed.toFixed(2)}×`],
      ["Step time", `${b.step.toFixed(1)} s`, ` (wait ${b.wait})`],
      ["Accuracy", b.acc],
    ];
    rect.addEventListener("mousemove", (e) => { rect.setAttribute("opacity", "0.85"); showTip(e, `${b.suite} · ${b.label}`, rows); });
    rect.addEventListener("mouseleave", () => { rect.setAttribute("opacity", "1"); hideTip(); });
    svg.appendChild(rect);
    svg.appendChild(el("text", { x: cx, y: y - 7, "text-anchor": "middle", fill: b.color === "#94a3b8" ? "#475569" : b.color, "font-size": 11.5, "font-weight": 800 }, `${b.speed.toFixed(2)}×`));
    svg.appendChild(el("text", { x: cx, y: m.t + ph + 18, "text-anchor": "middle", fill: "#334155", "font-size": 11, "font-weight": 600 }, b.label));
    svg.appendChild(el("text", { x: cx, y: m.t + ph + 33, "text-anchor": "middle", fill: "#64748b", "font-size": 9.8 }, `${b.acc} acc`));
  });

  svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph, stroke: "#64748b", "stroke-width": 1.1 }));
}

// Tabbed results table renderer
function renderTable(key) {
  const data = TABLES[key];
  const thead = document.getElementById("results-thead");
  const tbody = document.getElementById("results-tbody");
  const note = document.getElementById("results-note");
  thead.textContent = "";
  const headRow = document.createElement("tr");
  data.headers.forEach((h) => {
    const th = document.createElement("th");
    th.textContent = h;
    headRow.appendChild(th);
  });
  thead.appendChild(headRow);

  tbody.textContent = "";
  data.rows.forEach((r) => {
    const tr = document.createElement("tr");
    if (r.cls) tr.className = r.cls;
    r.cells.forEach((c, idx) => {
      const td = document.createElement("td");
      if (idx === r.cells.length - 1) td.className = "wrap";
      td.textContent = c;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  note.textContent = data.note;
}

// Wire controls
document.addEventListener("DOMContentLoaded", () => {
  renderDriftChart("drift");
  renderTrajChart();
  renderSpeedupChart();
  renderTable("p1");

  document.querySelectorAll("[data-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-metric]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderDriftChart(btn.dataset.metric);
    });
  });

  document.querySelectorAll("[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderTable(btn.dataset.tab);
    });
  });

  const copyBtn = document.getElementById("copy-bibtex");
  let copyTimer = null;
  const setCopied = (msg) => {
    copyBtn.textContent = msg;
    if (copyTimer) clearTimeout(copyTimer);
    copyTimer = setTimeout(() => { copyBtn.textContent = "Copy"; copyTimer = null; }, 1800);
  };
  copyBtn.addEventListener("click", () => {
    const text = document.getElementById("bibtex-content").textContent;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard.writeText(text).then(() => setCopied("Copied!")).catch(() => {
        fallbackCopy(text) ? setCopied("Copied!") : setCopied("Copy failed");
      });
    } else {
      fallbackCopy(text) ? setCopied("Copied!") : setCopied("Copy failed");
    }
  });
});

function fallbackCopy(text) {
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}
