// Monitor view (in index.html next to the chat): while shown, polls /api/status every 2 s and renders tiles, canvas
// charts and the recent-request table. window.Monitor.show() / hide() are called by the view switch in chat.js.
"use strict";
window.Monitor = (() => {

const POLL_MS = 2000, WINDOW_S = 600;
let status = null, samples = [], busyAction = false;

const num = v => (isNum(v) ? v : null);
const gib = v => fmt(v, 1, " GiB");

function setKV(id, rows) {
  const dl = $("#" + id);
  const frag = document.createDocumentFragment();
  for (const [k, v] of rows) {
    if (v === undefined) continue;
    frag.append(el("dt", { text: t(k) }), el("dd", { text: v ?? DASH, title: v ?? "" }));
  }
  dl.replaceChildren(frag);
}
function setText(id, v) { const n = $("#" + id); if (n.textContent !== v) n.textContent = v; }

// ---------------------------------------------------------------- tiles

function renderTiles(s) {
  const now = Date.now() / 1000;
  const eng = s.engine || {}, idle = s.idle || {}, req = s.requests || {}, sys = s.system || {}, gpu = sys.gpu || {};
  setText("m-model", [s.model, s.version].filter(Boolean).join(" · "));

  // Engine
  const state = eng.state;
  $("#m-dot").className = "dot " + (state || "");
  setText("m-state", engineLabel(state));
  setKV("kv-engine", [
    ["mon.since", isNum(eng.since) ? fmtDur(now - eng.since) : null],
    ["mon.lastLoad", isNum(eng.last_load_s) ? fmt(eng.last_load_s, 1, " s") : null],
    ["mon.pid", eng.pid != null ? String(eng.pid) : null],
    ["mon.ctx", isNum(s.max_model_len) ? s.max_model_len.toLocaleString() : null],
    ["mon.vision", s.vision == null ? null : s.vision ? "✓" : "✗"],
    ["mon.uptime", fmtDur(s.uptime_s)],
    eng.error ? ["engine.error", String(eng.error)] : [null, undefined],
  ]);
  $("#m-load").disabled = busyAction || !(state === "unloaded" || state === "error");
  $("#m-unload").disabled = busyAction || state !== "loaded";

  // Idle unload countdown
  let idleText;
  if (idle.unload_after_s === 0) idleText = t("mon.never");
  else if (isNum(idle.unload_in_s)) idleText = fmtDur(idle.unload_in_s);
  else if ((req.active || 0) + (req.waiting || 0) > 0) idleText = t("mon.busy");
  else idleText = DASH;
  setText("m-idle", idleText);
  setKV("kv-idle", [
    ["mon.idleFor", fmtDur(idle.idle_s)],
    ["mon.unloadAfter", isNum(idle.unload_after_s) && idle.unload_after_s > 0 ? fmtDur(idle.unload_after_s) : DASH],
    ["mon.prewarm", idle.prewarm ?? null],
    ["mon.minFree", gib(idle.min_free_gib)],
  ]);

  // Memory
  setText("m-mem", isNum(sys.mem_used_gib) ? `${sys.mem_used_gib.toFixed(1)} / ${fmt(sys.mem_total_gib, 0)} GiB` : DASH);
  const total = num(sys.mem_total_gib);
  const bar = $("#m-membar");
  bar.replaceChildren();
  if (total) {
    const css = getComputedStyle(document.documentElement);
    const used = num(sys.mem_used_gib) || 0, cache = num(sys.page_cache_gib) || 0, rss = Math.min(num(sys.engine_rss_gib) || 0, used);
    const seg = (v, color, title) => bar.append(el("span", { style: `width:${Math.max(0, v / total * 100).toFixed(2)}%;background:${color}`, title }));
    seg(rss, css.getPropertyValue("--accent"), t("mon.rss"));
    seg(used - rss, css.getPropertyValue("--info"), t("mon.used"));
    seg(Math.min(cache, total - used), css.getPropertyValue("--warn"), t("mon.cache"));
  }
  setKV("kv-mem", [
    ["mon.used", gib(sys.mem_used_gib)], ["mon.available", gib(sys.mem_available_gib)],
    ["mon.cache", gib(sys.page_cache_gib)], ["mon.rss", gib(sys.engine_rss_gib)], ["mon.swap", gib(sys.swap_used_gib)],
  ]);

  // GPU
  setText("m-gpu", isNum(gpu.util_pct) ? `${Math.round(gpu.util_pct)}%` : DASH);
  setKV("kv-gpu", [
    ["mon.temp", fmt(gpu.temp_c, 0, " °C")], ["mon.power", fmt(gpu.power_w, 1, " W")],
    ["mon.clock", isNum(gpu.clock_mhz) ? `${Math.round(gpu.clock_mhz)} MHz` : DASH],
    ["mon.vram", gib(gpu.mem_used_gib)], ["mon.soc", fmt(sys.soc_power_w, 1, " W")],
    gpu.name ? ["mon.gpu", gpu.name] : [null, undefined],
  ]);

  // CPU
  setText("m-cpu", fmt(sys.cpu_pct, 0, "%"));
  setKV("kv-cpu", [["mon.load1", fmt(sys.load1, 2)], ["mon.temp", fmt(sys.cpu_temp_c, 0, " °C")]]);

  // Requests
  setText("m-req", isNum(req.active) ? `${req.active} ${t("mon.active")}` : DASH);
  setKV("kv-req", [["mon.waiting", fmtInt(req.waiting)], ["mon.total", fmtInt(req.total)], ["mon.errors", fmtInt(req.errors)]]);

  // Last request
  const recent = Array.isArray(s.recent) ? s.recent : [];
  const last = recent[recent.length - 1];
  setText("m-last", last && isNum(last.decode_tok_s) ? `${last.decode_tok_s.toFixed(1)} tok/s` : DASH);
  setKV("kv-last", last ? [
    ["mon.time", fmtTime(last.ts)], ["mon.prefillTs", fmt(last.prefill_tok_s, 0)], ["mon.ttft", fmtMs(last.ttft_ms)],
    ["mon.prompt", fmtInt(last.prompt_tokens)], ["mon.completion", fmtInt(last.completion_tokens)],
    ["mon.accept", fmt(last.accept_per_round, 2)],
    isNum(last.load_ms) && last.load_ms > 0 ? ["badge.load", fmt(last.load_ms / 1000, 1, " s")] : [null, undefined],
  ] : []);
}

function fmtMs(ms) { return !isNum(ms) ? DASH : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`; }

// ---------------------------------------------------------------- table

function renderTable(recent) {
  const body = $("#m-rows");
  if (!recent.length) { body.replaceChildren(el("tr", null, el("td", { class: "empty", colspan: "10", text: t("mon.noRequests") }))); return; }
  const rows = recent.slice().reverse().map(r => el("tr", null,
    el("td", { text: fmtTime(r.ts) + (isNum(r.load_ms) && r.load_ms > 0 ? ` (+${(r.load_ms / 1000).toFixed(1)} s load)` : "") }),
    el("td", { text: fmtInt(r.prompt_tokens) }), el("td", { text: fmtInt(r.completion_tokens) }),
    el("td", { text: fmtInt(r.cached_tokens) }), el("td", { text: fmtMs(r.ttft_ms) }),
    el("td", { text: fmt(r.prefill_tok_s, 0) }), el("td", { text: fmt(r.decode_tok_s, 1) }),
    el("td", { text: fmt(r.accept_per_round, 2) }), el("td", { text: isNum(r.images) ? String(r.images) : DASH }),
    el("td", { class: r.finish && r.finish !== "stop" ? "finish-bad" : "", text: r.finish ?? DASH })));
  body.replaceChildren(...rows);
}

// ---------------------------------------------------------------- charts

function niceCeil(v) {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v))), f = v / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p;
}

// series: [{data: [[t, v], ...], color, dots}]; x range [tmin, tmax] in unix seconds.
function drawChart(cv, series, { tmin, tmax, ymax }) {
  const w = cv.clientWidth, h = cv.clientHeight;
  if (!w || !h) return;
  const dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const css = getComputedStyle(document.documentElement);
  const muted = css.getPropertyValue("--muted").trim(), grid = css.getPropertyValue("--line-soft").trim();
  const L = 42, R = 8, T = 6, B = 18, pw = w - L - R, ph = h - T - B;
  if (ymax == null) {
    let m = 0;
    for (const s of series) for (const [, v] of s.data) if (isNum(v) && v > m) m = v;
    ymax = niceCeil(m * 1.08);
  }
  const X = tt => L + (tt - tmin) / Math.max(1, tmax - tmin) * pw;
  const Y = v => T + ph - Math.min(1, Math.max(0, v / ymax)) * ph;
  ctx.font = "11px system-ui, sans-serif";
  ctx.lineWidth = 1;
  ctx.fillStyle = muted; ctx.strokeStyle = grid;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let k = 0; k <= 4; k++) {
    const v = ymax * k / 4, y = Math.round(Y(v)) + 0.5;
    ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke();
    ctx.fillText(v >= 100 ? Math.round(v) : +v.toFixed(1), L - 6, y);
  }
  ctx.textBaseline = "alphabetic";
  const hm = tt => new Date(tt * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  ctx.textAlign = "left"; ctx.fillText(hm(tmin), L, h - 4);
  ctx.textAlign = "right"; ctx.fillText(hm(tmax), w - R, h - 4);
  ctx.save();
  ctx.beginPath(); ctx.rect(L, T - 4, pw, ph + 8); ctx.clip();
  for (const s of series) {
    ctx.strokeStyle = ctx.fillStyle = s.color;
    if (s.dots) {
      for (const [tt, v] of s.data) if (isNum(v)) { ctx.beginPath(); ctx.arc(X(tt), Y(v), 3, 0, Math.PI * 2); ctx.fill(); }
      continue;
    }
    ctx.lineWidth = 1.8; ctx.lineJoin = "round";
    ctx.beginPath();
    let pen = false, prevT = null;
    for (const [tt, v] of s.data) {
      // Break the line across gaps (missing values or polls that failed for > 3 intervals).
      if (!isNum(v) || (prevT != null && tt - prevT > POLL_MS / 1000 * 3)) pen = false;
      if (isNum(v)) { pen ? ctx.lineTo(X(tt), Y(v)) : ctx.moveTo(X(tt), Y(v)); pen = true; }
      prevT = tt;
    }
    ctx.stroke();
  }
  ctx.restore();
}

function chartHead(id, title, legend) {
  const head = $("#" + id);
  head.replaceChildren(el("b", { text: t(title) }),
    ...legend.map(([label, color, value]) => el("span", { class: "legend" }, el("i", { style: `background:${color}` }), `${label} ${value}`)));
}

function renderCharts() {
  const css = getComputedStyle(document.documentElement);
  const c1 = css.getPropertyValue("--accent").trim(), c2 = css.getPropertyValue("--info").trim();
  const c3 = css.getPropertyValue("--warn").trim(), c4 = css.getPropertyValue("--danger").trim();
  const now = Date.now() / 1000, tmin = now - WINDOW_S;
  const col = key => samples.map(p => [p.t, p[key]]);
  const lastS = samples[samples.length - 1] || {};
  const mem = status?.system?.mem_total_gib;

  chartHead("h-mem", "mon.chartMem", [[t("mon.used"), c2, gib(lastS.used)], [t("mon.available"), c1, gib(lastS.avail)]]);
  drawChart($("#c-mem"), [{ data: col("used"), color: c2 }, { data: col("avail"), color: c1 }], { tmin, tmax: now, ymax: isNum(mem) ? Math.ceil(mem / 20) * 20 : null });

  chartHead("h-gpu", "mon.chartGpu", [[t("mon.util"), c1, fmt(lastS.util, 0, "%")]]);
  drawChart($("#c-gpu"), [{ data: col("util"), color: c1 }], { tmin, tmax: now, ymax: 100 });

  chartHead("h-gputp", "mon.chartGpuTP", [[t("mon.temp"), c4, fmt(lastS.temp, 0, " °C")], [t("mon.power"), c3, fmt(lastS.power, 1, " W")]]);
  drawChart($("#c-gputp"), [{ data: col("temp"), color: c4 }, { data: col("power"), color: c3 }], { tmin, tmax: now });

  // Decode speed per request: span at least the sample window, more if older requests are kept.
  const recent = (status?.recent || []).filter(r => isNum(r.ts) && isNum(r.decode_tok_s));
  const dmin = recent.length ? Math.min(tmin, recent[0].ts - 30) : tmin;
  const lastR = recent[recent.length - 1];
  chartHead("h-decode", "mon.chartDecode", [[t("badge.decode"), c1, lastR ? lastR.decode_tok_s.toFixed(1) : DASH]]);
  drawChart($("#c-decode"), [{ data: recent.map(r => [r.ts, r.decode_tok_s]), color: c1, dots: true }], { tmin: dmin, tmax: now });
}

// ---------------------------------------------------------------- polling + actions

function record(s) {
  const sys = s.system || {}, gpu = sys.gpu || {};
  const now = Date.now() / 1000;
  samples.push({ t: now, used: num(sys.mem_used_gib), avail: num(sys.mem_available_gib), util: num(gpu.util_pct), temp: num(gpu.temp_c), power: num(gpu.power_w ?? sys.soc_power_w) });
  while (samples.length && samples[0].t < now - WINDOW_S) samples.shift();
}

function render() {
  if (!status) return;
  renderTiles(status);
  renderTable(Array.isArray(status.recent) ? status.recent : []);
  renderCharts();
}

async function poll() {
  try {
    status = await apiJSON("/api/status", undefined, { interactive: false });
    record(status);
    render();
    window.onEngineStatus?.(status);       // the header's engine pill
    $("#m-banner").hidden = true;
    setText("m-updated", `${t("mon.updated")} ${new Date().toLocaleTimeString()}`);
  } catch (e) {
    const b = $("#m-banner");
    b.hidden = false;
    b.textContent = e.status ? `${t("err.http")}: ${e.message}` : t("mon.disconnected");
    $("#m-load").disabled = $("#m-unload").disabled = true;
  }
  if (shown) timer = setTimeout(poll, POLL_MS);
}
let shown = false, timer = null, started = false;

async function action(path) {
  busyAction = true;
  $("#m-load").disabled = $("#m-unload").disabled = true;
  try {
    const r = await apiJSON(path, { method: "POST" });
    if (r && r.state && status?.engine) { status.engine.state = r.state; renderTiles(status); }
  } catch (e) { toast(`${t("err.http")}: ${e.message}`, "error"); }
  finally { busyAction = false; }
}

function init() {
  $("#m-load").addEventListener("click", () => action("/api/load"));
  $("#m-unload").addEventListener("click", () => action("/api/unload"));
  onLangChange(render);
  window.addEventListener("resize", () => { if (status) renderCharts(); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", render);
}

return {
  show() {
    if (!started) { started = true; init(); }
    if (shown) return;
    shown = true; render(); poll();
  },
  hide() { shown = false; clearTimeout(timer); },
};
})();
