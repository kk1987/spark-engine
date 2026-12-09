// Chat page: conversations in localStorage, streaming completions, image attachments, Markdown rendering.
"use strict";

// ================================================================ Markdown (escape first, then format)

const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const escHTML = s => String(s).replace(/[&<>"']/g, c => ESC[c]);

// Inline formatting. Code spans and links are swapped for placeholder tokens so that emphasis
// rules never touch their contents; every piece of model text is escaped before it lands in HTML.
function renderInline(src) {
  const slots = [];
  const slot = html => `\u0001${slots.push(html) - 1}\u0001`;
  let s = String(src).replace(/[\u0001]/g, "");
  s = s.replace(/(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)/g, (_, __, code) => slot(`<code>${escHTML(code)}</code>`));
  s = escHTML(s);
  s = s.replace(/\[([^\]\n]+)\]\(\s*([^)\s]+)(?:\s+&quot;[^\n]*?&quot;)?\s*\)/g, (all, text, url) =>
    /^(https?:|mailto:)/i.test(url) ? slot(`<a href="${url}" target="_blank" rel="noopener noreferrer">${text}</a>`) : all);
  s = s.replace(/(^|[\s(（])(https?:\/\/[^\s<>()（）　-〿！-／]+[^\s<>()（）.,;:!?。，；：！？　-〿])/g,
    (_, pre, url) => pre + slot(`<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>`));
  s = s.replace(/\*\*(?=\S)([\s\S]*?\S)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^\w])__(?=\S)([\s\S]*?\S)__(?!\w)/g, "$1<strong>$2</strong>")
    .replace(/(^|[^*\w])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?![*\w])/g, "$1<em>$2</em>")
    .replace(/(^|[^\w])_(?=[^\s_])([^_\n]*?[^\s_])_(?!\w)/g, "$1<em>$2</em>")
    .replace(/~~(?=\S)([\s\S]*?\S)~~/g, "<del>$1</del>");
  // Placeholders may nest (a link inside emphasis), so restore until none are left.
  for (let i = 0; i < 3 && s.includes("\u0001"); i++) s = s.replace(/\u0001(\d+)\u0001/g, (_, n) => slots[+n]);
  return s;
}

const RE_FENCE = /^(\s*)(`{3,}|~{3,})\s*([^\s`]*)/;
const RE_HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const RE_HR = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/;
const RE_QUOTE = /^\s{0,3}>/;
const RE_LIST = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const RE_TABLE_SEP = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const isBlank = l => /^\s*$/.test(l);
const isBlockStart = l => RE_FENCE.test(l) || RE_HEADING.test(l) || RE_HR.test(l) || RE_QUOTE.test(l) || RE_LIST.test(l);

function codeBlockHTML(code, lang) {
  return `<div class="codeblock"><div class="codeblock-head"><span>${escHTML(lang || "")}</span>` +
    `<button class="btn copy-code" type="button">${escHTML(t("msg.copy"))}</button></div>` +
    `<pre><code>${escHTML(code)}</code></pre></div>`;
}

// Split a table row on pipes that are neither escaped nor inside a code span.
function splitRow(row) {
  const s = row.trim().replace(/^\|/, "").replace(/(^|[^\\])\|$/, "$1");
  const cells = [];
  let cur = "", tick = false;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === "\\" && s[i + 1] === "|") { cur += "|"; i++; continue; }
    if (c === "`") tick = !tick;
    if (c === "|" && !tick) { cells.push(cur.trim()); cur = ""; continue; }
    cur += c;
  }
  cells.push(cur.trim());
  return cells;
}

function renderBlocks(lines, depth = 0) {
  let html = "", i = 0, m;
  while (i < lines.length) {
    const line = lines[i];
    if (isBlank(line)) { i++; continue; }

    if ((m = line.match(RE_FENCE))) {              // fenced code (an unterminated fence runs to the end)
      const indent = m[1].length, fence = m[2], body = [];
      const close = new RegExp(`^\\s*\\${fence[0]}{${fence.length},}\\s*$`);
      for (i++; i < lines.length && !close.test(lines[i]); i++) {
        const l = lines[i]; body.push(l.slice(Math.min(indent, l.search(/\S|$/))));
      }
      i++;
      html += codeBlockHTML(body.join("\n"), m[3]);
      continue;
    }
    if ((m = line.match(RE_HEADING))) {
      const n = m[1].length; html += `<h${n}>${renderInline(m[2])}</h${n}>`; i++; continue;
    }
    if (RE_HR.test(line)) { html += "<hr>"; i++; continue; }
    if (RE_QUOTE.test(line)) {
      const q = [];
      while (i < lines.length && RE_QUOTE.test(lines[i])) q.push(lines[i++].replace(/^\s{0,3}>\s?/, ""));
      html += `<blockquote>${depth < 8 ? renderBlocks(q, depth + 1) : escHTML(q.join("\n"))}</blockquote>`;
      continue;
    }
    if (line.includes("|") && i + 1 < lines.length && lines[i + 1].includes("|") && RE_TABLE_SEP.test(lines[i + 1])) {
      const head = splitRow(line);
      const align = splitRow(lines[i + 1]).map(c => c.startsWith(":") && c.endsWith(":") ? "center" : c.endsWith(":") ? "right" : "");
      const cell = (tag, c, k) => `<${tag}${align[k] ? ` style="text-align:${align[k]}"` : ""}>${renderInline(c)}</${tag}>`;
      let tbl = "<thead><tr>" + head.map((c, k) => cell("th", c, k)).join("") + "</tr></thead><tbody>";
      for (i += 2; i < lines.length && lines[i].includes("|") && !isBlank(lines[i]); i++) {
        const cells = splitRow(lines[i]);
        tbl += "<tr>" + head.map((_, k) => cell("td", cells[k] || "", k)).join("") + "</tr>";
      }
      html += `<div class="table-wrap"><table>${tbl}</tbody></table></div>`;
      continue;
    }
    if ((m = line.match(RE_LIST)) && depth < 8) {
      const base = m[1].length, ordered = /\d/.test(m[2]);
      const start = ordered ? parseInt(m[2], 10) : 1;
      const items = [];
      let contentIndent = 0;
      while (i < lines.length) {
        const l = lines[i], mm = l.match(RE_LIST);
        if (mm && mm[1].length <= base + 1) {
          if (/\d/.test(mm[2]) !== ordered) break;
          items.push([mm[3]]); contentIndent = mm[1].length + mm[2].length + 1; i++; continue;
        }
        if (isBlank(l)) {
          const next = lines[i + 1];
          if (next !== undefined && !isBlank(next) && (next.search(/\S/) > base || (RE_LIST.test(next) && next.match(RE_LIST)[1].length <= base + 1 && /\d/.test(next.match(RE_LIST)[2]) === ordered))) {
            items[items.length - 1].push(""); i++; continue;
          }
          break;
        }
        const ind = l.search(/\S/);
        if (ind > base) { items[items.length - 1].push(l.slice(Math.min(ind, contentIndent))); i++; continue; }
        if (!isBlockStart(l)) { items[items.length - 1].push(l); i++; continue; } // lazy continuation
        break;
      }
      const tag = ordered ? "ol" : "ul";
      html += `<${tag}${ordered && start !== 1 ? ` start="${start}"` : ""}>`;
      for (const it of items) {
        const tight = !it.includes("");
        let inner = renderBlocks(it, depth + 1);
        if (tight) inner = inner.replace(/^<p>([\s\S]*?)<\/p>/, "$1");
        html += `<li>${inner}</li>`;
      }
      html += `</${tag}>`;
      continue;
    }
    const p = [];
    while (i < lines.length && !isBlank(lines[i]) && (p.length === 0 || !isBlockStart(lines[i]))) p.push(lines[i++].trim());
    html += `<p>${renderInline(p.join("\n")).replace(/\n/g, "<br>")}</p>`;
  }
  return html;
}

function renderMarkdown(src) { return renderBlocks(String(src).replace(/\r\n?/g, "\n").split("\n")); }

// ================================================================ state

// Each chat is its own localStorage entry (CHAT + id), so tabs that work on different chats never overwrite each other.
const CHAT = "spark_chat:", LEGACY = "spark_chats", CURRENT = "spark_current", SETTINGS = "spark_settings";
const EFFORTS = ["off", "low", "high", "xhigh"];
const MAX_SIDE = 2048;

function loadJSON(key, fallback) {
  try { const v = JSON.parse(localStorage.getItem(key)); return v ?? fallback; } catch (_) { return fallback; }
}
function loadChats() {
  const out = [];
  try {
    const old = loadJSON(LEGACY, null);          // one array of every chat, before per-chat entries
    if (Array.isArray(old)) {
      for (const c of old) if (c && c.id) localStorage.setItem(CHAT + c.id, JSON.stringify(c));
      localStorage.removeItem(LEGACY);
    }
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (!k || !k.startsWith(CHAT)) continue;
      const c = loadJSON(k, null);
      if (c && c.id && Array.isArray(c.messages)) out.push(c);
    }
  } catch (e) { console.error(e); }
  return out;
}
let chats = loadChats();
// The open chat is per tab (sessionStorage survives a reload or a discarded tab coming back); a new tab starts a new
// chat. A shared key made every tab that reloaded open whichever chat another tab had opened last.
let currentId = (() => { try { return JSON.parse(sessionStorage.getItem(CURRENT)); } catch (_) { return null; } })();
try { localStorage.removeItem(CURRENT); } catch (_) { /* ignore */ }
if (!chats.some(c => c.id === currentId)) currentId = null;
const settings = Object.assign({ effort: "high", temperature: "", maxTokens: "", system: "" }, loadJSON(SETTINGS, {}));

let modelId = null;
let pending = [];       // [{url}] images waiting in the composer
let processing = [];    // promises of images still being downscaled
let live = null;        // {msg, chatId, view, controller, t0, note}
let editing = null;     // the user message being edited inline
let quotaWarned = false;

const newId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
const currentChat = () => chats.find(c => c.id === currentId) || null;

function isQuotaError(e) {
  return e && (e.name === "QuotaExceededError" || e.name === "NS_ERROR_DOM_QUOTA_REACHED" || e.code === 22 || e.code === 1014);
}

// Drop the images of one message, oldest chat first, keeping the open chat for last. Returns the chat it changed.
function dropOneImageSet() {
  const order = chats.slice().sort((a, b) => (a.id === currentId) - (b.id === currentId) || a.updated - b.updated);
  for (const c of order) for (const m of c.messages) {
    if (m.images && m.images.length && m !== live?.msg) {
      m.droppedImages = (m.droppedImages || 0) + m.images.length; m.images = []; return c;
    }
  }
  return null;
}

function saveChat(chat) {
  for (;;) {
    try { localStorage.setItem(CHAT + chat.id, JSON.stringify(chat)); return true; } catch (e) {
      if (!isQuotaError(e)) { console.error(e); return false; }
      const freed = dropOneImageSet();
      if (!freed) { toast(t("warn.quotaFail"), "error"); return false; }
      if (freed !== chat) try { localStorage.setItem(CHAT + freed.id, JSON.stringify(freed)); } catch (_) { /* retried with the next set */ }
      if (!quotaWarned) { quotaWarned = true; toast(t("warn.quota")); }
    }
  }
}
function removeChat(chat) { try { localStorage.removeItem(CHAT + chat.id); } catch (_) { /* ignore */ } }
function saveSettings() { try { localStorage.setItem(SETTINGS, JSON.stringify(settings)); } catch (_) { /* ignore */ } }
function setCurrent(id) {
  currentId = id;
  try { sessionStorage.setItem(CURRENT, JSON.stringify(id)); } catch (_) { /* ignore */ }
}

// ================================================================ sidebar

function renderSidebar() {
  const list = $("#conv-list");
  list.replaceChildren();
  for (const c of chats.slice().sort((a, b) => b.updated - a.updated)) {
    const row = el("div", { class: "conv" + (c.id === currentId ? " active" : ""), title: c.title },
      el("span", { class: "conv-title", text: c.title || t("chat.untitled") }),
      el("button", { class: "btn ghost", type: "button", text: "✎", title: t("chat.rename"), "aria-label": t("chat.rename"), onclick: e => { e.stopPropagation(); renameChat(c); } }),
      el("button", { class: "btn ghost", type: "button", text: "✕", title: t("chat.delete"), "aria-label": t("chat.delete"), onclick: e => { e.stopPropagation(); deleteChat(c); } }));
    row.addEventListener("click", () => { selectChat(c.id); closeSidebar(); });
    list.append(row);
  }
}

function selectChat(id) {
  if (editing) editing = null;
  setCurrent(id); renderSidebar(); renderChat(true);
}
function renameChat(c) {
  const title = prompt(t("chat.renamePrompt"), c.title);
  if (title == null) return;
  c.title = title.trim() || c.title; saveChat(c); renderSidebar();
}
function deleteChat(c) {
  if (!confirm(t("chat.deleteConfirm"))) return;
  if (live && live.chatId === c.id) live.controller.abort();
  chats = chats.filter(x => x !== c);
  if (currentId === c.id) setCurrent(null);
  removeChat(c); renderSidebar(); renderChat(true);
}
function openSidebar() { $("#chat-app").classList.add("sidebar-open"); $("#menu-btn").setAttribute("aria-expanded", "true"); }
function closeSidebar() { $("#chat-app").classList.remove("sidebar-open"); $("#menu-btn").setAttribute("aria-expanded", "false"); }

// ================================================================ messages

function nearBottom() { const s = $("#chat-scroll"); return s.scrollHeight - s.scrollTop - s.clientHeight < 80; }
function scrollBottom() { const s = $("#chat-scroll"); s.scrollTop = s.scrollHeight; }

function showLightbox(src) {
  const box = el("div", { class: "lightbox", onclick: () => box.remove() }, el("img", { src, alt: "" }));
  document.body.append(box);
}

function imagesNode(m) {
  if (!m.images?.length && !m.droppedImages) return null;
  const box = el("div", { class: "msg-images" });
  for (const src of m.images || []) box.append(el("img", { src, alt: "", loading: "lazy", onclick: () => showLightbox(src) }));
  if (m.droppedImages) box.append(el("span", { class: "badge", text: `${m.droppedImages} ${t("msg.imagesDropped")}` }));
  return box;
}

function actionButton(label, fn) {
  return el("button", { class: "btn ghost", type: "button", text: label, onclick: fn });
}
function copyButton(getText) {
  const b = actionButton(t("msg.copy"), async () => {
    if (await copyText(getText())) { b.textContent = t("msg.copied"); setTimeout(() => (b.textContent = t("msg.copy")), 1400); }
  });
  return b;
}

// Send / finish time of a message, shown on hover (full date and time as its tooltip).
function timeNode(ts) {
  if (!isNum(ts)) return null;
  const d = new Date(ts), now = new Date();
  const hm = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const text = d.toDateString() === now.toDateString() ? hm
    : d.toLocaleDateString([], { ...(d.getFullYear() !== now.getFullYear() ? { year: "numeric" } : {}), month: "short", day: "numeric" }) + " " + hm;
  return el("span", { class: "msg-time", text, title: d.toLocaleString() });
}

function userNode(m, isLastUser) {
  const node = el("div", { class: "msg user" });
  const imgs = imagesNode(m);
  if (imgs) node.append(imgs);
  if (editing === m) {
    const ta = el("textarea", { class: "input" }); ta.value = m.text;
    const box = el("div", { class: "edit-box" }, ta, el("div", { class: "row" },
      actionButton(t("msg.cancel"), () => { editing = null; renderChat(); }),
      el("button", { class: "btn primary", type: "button", text: t("msg.saveSend"), onclick: () => resendEdited(m, ta.value) })));
    ta.addEventListener("keydown", e => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); resendEdited(m, ta.value); }
      if (e.key === "Escape") { editing = null; renderChat(); }
    });
    node.append(box);
    setTimeout(() => { ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length); }, 0);
    return node;
  }
  if (m.text) node.append(el("div", { class: "bubble", text: m.text }));
  const actions = el("div", { class: "msg-actions" }, timeNode(m.ts), copyButton(() => m.text));
  if (isLastUser && !live) actions.append(actionButton(t("msg.edit"), () => { editing = m; renderChat(); }));
  node.append(actions);
  return node;
}

// An assistant message view: built once, then painted repeatedly while streaming.
function assistantView(m, isLast) {
  const v = { msg: m, isLast, lastText: null, userToggled: false };
  v.root = el("div", { class: "msg assistant" });
  v.think = el("details", { class: "think" });
  v.thinkSum = el("summary");
  v.thinkBody = el("div", { class: "think-body" });
  v.think.append(v.thinkSum, v.thinkBody);
  v.thinkSum.addEventListener("click", () => { v.userToggled = true; });
  v.note = el("div", { class: "note", hidden: true });
  v.err = el("div", { class: "note err", hidden: true });
  v.bubble = el("div", { class: "bubble md" });
  v.actions = el("div", { class: "msg-actions" });
  v.root.append(v.think, v.note, v.bubble, v.err, v.actions);
  v.think.open = m === live?.msg && !m.text;
  paintAssistant(v);
  return v;
}

function statBadges(m) {
  const s = m.stats || {};
  const out = [];
  const b = (text, cls) => out.push(el("span", { class: "badge" + (cls ? " " + cls : ""), text }));
  if (isNum(s.completion_tokens) && isNum(s.decode_ms) && s.decode_ms > 0) b(`${t("badge.decode")} ${(s.completion_tokens / s.decode_ms * 1000).toFixed(1)} tok/s`, "hot");
  if (isNum(s.prompt_tokens) && isNum(s.prefill_ms) && s.prefill_ms > 0) {
    const fresh = s.prompt_tokens - (isNum(s.cached_tokens) ? s.cached_tokens : 0);
    if (fresh > 0) b(`${t("badge.prefill")} ${Math.round(fresh / s.prefill_ms * 1000).toLocaleString()} tok/s`);
  }
  if (isNum(s.ttft_ms)) b(`${t("badge.ttft")} ${s.ttft_ms < 1000 ? Math.round(s.ttft_ms) + " ms" : (s.ttft_ms / 1000).toFixed(2) + " s"}`);
  if (isNum(s.prompt_tokens) || isNum(s.completion_tokens)) b(`${fmtInt(s.prompt_tokens)} → ${fmtInt(s.completion_tokens)} ${t("badge.tokens")}`);
  if (isNum(s.cached_tokens) && s.cached_tokens > 0) b(`${t("badge.cached")} ${fmtInt(s.cached_tokens)}`);
  if (isNum(s.rounds) && s.rounds > 0 && isNum(s.completion_tokens)) b(`${(s.completion_tokens / s.rounds).toFixed(2)} tok/round`);
  if (isNum(s.load_ms) && s.load_ms > 0) b(`${t("badge.load")} ${(s.load_ms / 1000).toFixed(1)} s`, "warn");
  return out;
}

function paintAssistant(v) {
  const m = v.msg, streaming = m === live?.msg;
  // Thinking block
  v.think.hidden = !m.reasoning;
  if (m.reasoning) {
    if (v.thinkBody.textContent.length !== m.reasoning.length) {
      const stick = v.thinkBody.scrollHeight - v.thinkBody.scrollTop - v.thinkBody.clientHeight < 30;
      v.thinkBody.textContent = m.reasoning;
      if (stick) v.thinkBody.scrollTop = v.thinkBody.scrollHeight;
    }
    const thinking = streaming && !m.text;
    const ms = m.thinkMs ?? (thinking && live.tReason ? performance.now() - live.tReason : null);
    const label = `${thinking ? t("msg.thinking") + "…" : t("msg.thought")} · ${m.reasoning.length.toLocaleString()} ${t("msg.chars")}` + (isNum(ms) ? ` · ${(ms / 1000).toFixed(1)} s` : "");
    if (v.thinkSum.textContent !== label) v.thinkSum.textContent = label;
    if (streaming && m.text && !v.userToggled && v.think.open && !v.collapsed) { v.think.open = false; v.collapsed = true; }
  }
  // Answer
  const text = m.text || "";
  if (text !== v.lastText) { v.lastText = text; v.bubble.innerHTML = renderMarkdown(text); }
  v.bubble.classList.toggle("cursor", streaming);
  // Loading / waiting note
  const note = streaming && !text && !m.reasoning ? live.note : null;
  v.note.hidden = !note;
  v.bubble.hidden = !text && (!streaming || !!note);
  if (note) {
    const secs = Math.floor((performance.now() - live.t0) / 1000);
    const label = (note === "loading" ? t("msg.loadingModel") : note === "queued" ? t("msg.queued") : t("msg.waiting"))
      + (secs >= 2 ? ` ${secs} s` : "");
    if (v.note.textContent !== label) v.note.replaceChildren(el("span", { class: "spinner" }), label);
  }
  v.err.hidden = !m.error;
  if (m.error) v.err.textContent = m.error;
  // Actions and badges (only once the message is final)
  if (!streaming && !v.actionsDone) {
    v.actionsDone = true;
    v.actions.replaceChildren(el("div", { class: "badges" }, ...statBadges(m),
      m.stopped ? el("span", { class: "badge warn", text: t("msg.stopped") }) : null,
      m.finish && m.finish !== "stop" ? el("span", { class: "badge warn", text: m.finish }) : null), timeNode(m.ts));
    if (m.text) v.actions.append(copyButton(() => m.text));
    if (v.isLast) v.actions.append(actionButton(t("msg.regen"), regenerate));
  }
}

function emptyState() {
  return el("div", { class: "chat-empty" }, el("h1", { text: t("chat.empty") }), el("p", { class: "muted", text: t("chat.emptySub") }));
}

function renderChat(forceBottom = false) {
  const box = $("#chat"), chat = currentChat();
  const stick = forceBottom || nearBottom();
  box.replaceChildren();
  if (live) live.view = null;
  if (!chat || !chat.messages.length) { box.append(emptyState()); return; }
  const msgs = chat.messages;
  let lastUser = -1;
  msgs.forEach((m, k) => { if (m.role === "user") lastUser = k; });
  msgs.forEach((m, k) => {
    if (m.role === "user") box.append(userNode(m, k === lastUser));
    else {
      const v = assistantView(m, k === msgs.length - 1);
      if (m === live?.msg) live.view = v;
      box.append(v.root);
    }
  });
  if (stick) scrollBottom();
}

// Repaint the live message at most once per animation frame.
let paintQueued = false;
function schedulePaint() {
  if (paintQueued) return;
  paintQueued = true;
  requestAnimationFrame(() => {
    paintQueued = false;
    if (!live?.view) return;
    const stick = nearBottom();
    paintAssistant(live.view);
    if (stick) scrollBottom();
  });
}

// ================================================================ engine status (header dot + loading note)

function setEngine(status) {
  const state = status?.engine?.state;
  $("#engine-dot").className = "dot " + (state || "");
  $("#engine-text").textContent = engineLabel(state);
  $("#engine-pill").title = engineLabel(state);
  if (status?.model && !modelId) setModel(status.model);
}
window.onEngineStatus = setEngine;
function setModel(id) { modelId = id; $("#model-name").textContent = id || ""; }

async function pollEngine() {
  try { setEngine(await apiJSON("/api/status", undefined, { interactive: false })); } catch (_) { setEngine(null); }
}

async function fetchModel() {
  try {
    const r = await apiJSON("/v1/models", undefined, { interactive: false });
    if (r?.data?.[0]?.id) setModel(r.data[0].id);
  } catch (_) { /* status poll fills it in */ }
}

// While a request waits for its first token, poll the engine every 2 s to show a "loading model" note.
function startLoadWatch(l) {
  const tick = async () => {
    if (live !== l || l.firstDelta) return;
    try {
      const s = await apiJSON("/api/status", undefined, { interactive: false });
      if (live !== l) return;
      setEngine(s);
      // the engine's queue: requests waiting for a free sequence slot (all slots busy)
      const st = s?.engine?.state, waiting = s?.requests?.waiting || 0;
      l.note = st === "loading" || st === "unloaded" || st === "unloading" ? "loading" : waiting > 0 ? "queued" : "waiting";
    } catch (_) { /* keep the previous note */ }
    schedulePaint();
    if (live === l && !l.firstDelta) l.timer = setTimeout(tick, 2000);
  };
  l.note = "waiting";
  l.timer = setTimeout(tick, 300);
  l.ticker = setInterval(schedulePaint, 1000); // keep the elapsed seconds moving
}

// ================================================================ requests

function buildMessages(history) {
  const out = [];
  if (settings.system.trim()) out.push({ role: "system", content: settings.system });
  for (const m of history) {
    if (m.role === "user") {
      if (m.images?.length) {
        const parts = m.images.map(url => ({ type: "image_url", image_url: { url } }));
        if (m.text) parts.push({ type: "text", text: m.text });
        out.push({ role: "user", content: parts });
      } else out.push({ role: "user", content: m.text });
    } else if (m.role === "assistant" && (m.text || m.reasoning)) {
      const a = { role: "assistant", content: m.text || "" };
      if (m.reasoning) a.reasoning_content = m.reasoning;
      out.push(a);
    }
  }
  return out;
}

async function readSSE(res, onEvent) {
  const reader = res.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).replace(/\r$/, "");
      buf = buf.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (data === "[DONE]") { reader.cancel().catch(() => {}); return; }
      if (!data) continue;
      let obj;
      try { obj = JSON.parse(data); } catch (_) { continue; }
      onEvent(obj);
    }
  }
}

async function errorFromResponse(res) {
  let msg = `${t("err.http")}: HTTP ${res.status}`;
  try {
    const body = await res.json();
    if (body?.error?.message) msg = `${t("err.http")} (${res.status}): ${body.error.message}`;
  } catch (_) { /* not JSON */ }
  return msg;
}

async function generate(chat) {
  const history = chat.messages.slice();
  const msg = { role: "assistant", text: "", reasoning: "" };
  chat.messages.push(msg);
  chat.updated = Date.now();
  const l = live = { msg, chatId: chat.id, view: null, controller: new AbortController(), t0: performance.now(), note: "waiting" };
  saveChat(chat); renderSidebar(); renderChat(true); setBusy(true);
  startLoadWatch(l);

  if (!modelId) await fetchModel();
  const body = {
    model: modelId || "default", messages: buildMessages(history), stream: true,
    stream_options: { include_usage: true }, reasoning_effort: settings.effort,
  };
  const temp = parseFloat(settings.temperature), maxTok = parseInt(settings.maxTokens, 10);
  if (Number.isFinite(temp)) body.temperature = temp;
  if (Number.isFinite(maxTok) && maxTok > 0) body.max_tokens = maxTok;

  const stats = {};
  try {
    const res = await apiFetch("/v1/chat/completions", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: l.controller.signal,
    });
    if (!res.ok) msg.error = await errorFromResponse(res);
    else await readSSE(res, ev => {
      if (ev.error) { msg.error = ev.error.message || JSON.stringify(ev.error); return; }
      const ch = ev.choices?.[0];
      const d = ch?.delta;
      if (d) {
        const r = d.reasoning_content ?? d.reasoning, c = d.content;
        if ((r || c) && !l.firstDelta) { l.firstDelta = performance.now(); stats.ttft_ms = l.firstDelta - l.t0; }
        if (r) { if (!l.tReason) l.tReason = performance.now(); msg.reasoning += r; }
        if (c) {
          if (!msg.text && l.tReason && msg.thinkMs == null) msg.thinkMs = performance.now() - l.tReason;
          msg.text += c;
        }
      }
      if (ch?.finish_reason) msg.finish = ch.finish_reason;
      if (ev.usage) {
        stats.prompt_tokens = ev.usage.prompt_tokens;
        stats.completion_tokens = ev.usage.completion_tokens;
        stats.cached_tokens = ev.usage.prompt_tokens_details?.cached_tokens;
      }
      const st = ev.spark_timing;
      if (st) {
        Object.assign(stats, { prefill_ms: st.prefill_ms, decode_ms: st.decode_ms, queue_ms: st.queue_ms, load_ms: st.load_ms, rounds: st.rounds });
        if (!isNum(stats.cached_tokens) && isNum(st.prefix_hit_tokens)) stats.cached_tokens = st.prefix_hit_tokens;
      }
      schedulePaint();
    });
  } catch (e) {
    if (e.name === "AbortError") msg.stopped = true;
    else msg.error = `${t("err.network")}: ${e.message}`;
  } finally {
    clearTimeout(l.timer); clearInterval(l.ticker);
    if (msg.reasoning && msg.thinkMs == null && l.tReason) msg.thinkMs = performance.now() - l.tReason;
    msg.stats = stats;
    msg.ts = Date.now();
    if (live === l) live = null;
    chat.updated = Date.now();
    saveChat(chat); setBusy(false); renderSidebar();
    if (currentId === chat.id) renderChat();
    pollEngine();
  }
}

function setBusy(busy) {
  $("#stop-btn").hidden = !busy;
  $("#send-btn").hidden = busy;
}

async function sendFromComposer() {
  if (live) return;
  const input = $("#input");
  const text = input.value.trim();
  if (processing.length) await Promise.all(processing);
  const images = pending.map(p => p.url);
  if (!text && !images.length) return;
  let chat = currentChat();
  if (!chat) {
    chat = { id: newId(), title: "", created: Date.now(), updated: Date.now(), messages: [] };
    chats.push(chat); setCurrent(chat.id);
  }
  if (!chat.title) chat.title = (text.split("\n")[0] || "").slice(0, 60) || t("chat.imageTitle");
  chat.messages.push({ role: "user", text, images, ts: Date.now() });
  input.value = ""; autoGrow(); pending = []; renderThumbs();
  editing = null;
  await generate(chat);
}

function regenerate() {
  const chat = currentChat();
  if (!chat || live) return;
  while (chat.messages.length && chat.messages[chat.messages.length - 1].role === "assistant") chat.messages.pop();
  if (chat.messages.length) generate(chat);
}

function resendEdited(m, text) {
  const chat = currentChat();
  if (!chat || live) return;
  const k = chat.messages.indexOf(m);
  if (k < 0) return;
  m.text = text.trim();
  if (!m.text && !m.images?.length) return;
  m.ts = Date.now();
  chat.messages.length = k + 1;
  if (k === chat.messages.findIndex(x => x.role === "user")) chat.title = (m.text.split("\n")[0] || "").slice(0, 60) || chat.title;
  editing = null;
  generate(chat);
}

// ================================================================ images

function hasAlpha(ctx, w, h) {
  const d = ctx.getImageData(0, 0, w, h).data;
  for (let i = 3; i < d.length; i += 4) if (d[i] < 255) return true;
  return false;
}

// Downscale to at most MAX_SIDE on the long side; JPEG q0.9, except small PNGs with transparency.
async function processImage(file) {
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise((resolve, reject) => {
      const i = new Image();
      i.onload = () => resolve(i); i.onerror = () => reject(new Error("decode failed"));
      i.src = url;
    });
    const w0 = img.naturalWidth, h0 = img.naturalHeight;
    const scale = Math.min(1, MAX_SIDE / Math.max(w0, h0));
    const w = Math.max(1, Math.round(w0 * scale)), h = Math.max(1, Math.round(h0 * scale));
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);
    if (file.type === "image/png" && w * h <= 1024 * 1024 && hasAlpha(ctx, w, h)) return c.toDataURL("image/png");
    ctx.globalCompositeOperation = "destination-over";
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
    return c.toDataURL("image/jpeg", 0.9);
  } finally { URL.revokeObjectURL(url); }
}

function addFiles(files) {
  for (const f of files) {
    if (!f.type.startsWith("image/")) { toast(t("warn.notImage")); continue; }
    const p = processImage(f).then(url => { pending.push({ url }); renderThumbs(); })
      .catch(e => toast(`${f.name}: ${e.message}`, "error"))
      .finally(() => { processing = processing.filter(x => x !== p); });
    processing.push(p);
  }
}

function renderThumbs() {
  const box = $("#thumbs");
  box.hidden = !pending.length;
  box.replaceChildren(...pending.map(p => el("div", { class: "thumb" },
    el("img", { src: p.url, alt: "", onclick: () => showLightbox(p.url) }),
    el("button", { type: "button", text: "×", "aria-label": "remove", onclick: () => { pending = pending.filter(x => x !== p); renderThumbs(); } }))));
}

// ================================================================ composer + settings

function autoGrow() {
  const ta = $("#input");
  ta.style.height = "auto";
  ta.style.height = Math.min(ta.scrollHeight, window.innerHeight * 0.4) + "px";
}

function paintSettings() {
  for (const b of $$("#effort-seg button")) b.setAttribute("aria-pressed", String(b.dataset.v === settings.effort));
  $("#effort-chip").textContent = `${t("set.effort")}: ${t("effort." + settings.effort)}`;
}

function initComposer() {
  const input = $("#input"), form = $("#composer");
  form.addEventListener("submit", e => { e.preventDefault(); sendFromComposer(); });
  input.addEventListener("input", autoGrow);
  input.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); sendFromComposer(); }
  });
  input.addEventListener("paste", e => {
    const files = Array.from(e.clipboardData?.files || []).filter(f => f.type.startsWith("image/"));
    if (!files.length) return;
    if (!e.clipboardData.getData("text/plain")) e.preventDefault();
    addFiles(files);
  });
  $("#attach-btn").addEventListener("click", () => $("#file-input").click());
  $("#file-input").addEventListener("change", e => { addFiles(Array.from(e.target.files)); e.target.value = ""; });
  $("#stop-btn").addEventListener("click", () => live?.controller.abort());

  // Drag and drop anywhere over the chat column.
  const zone = $(".chat-main");
  let depth = 0;
  zone.addEventListener("dragenter", e => { if (e.dataTransfer?.types?.includes("Files")) { depth++; form.classList.add("drag"); } });
  zone.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; form.classList.remove("drag"); } });
  zone.addEventListener("dragover", e => { if (e.dataTransfer?.types?.includes("Files")) e.preventDefault(); });
  zone.addEventListener("drop", e => {
    depth = 0; form.classList.remove("drag");
    if (!e.dataTransfer?.files?.length) return;
    e.preventDefault(); addFiles(Array.from(e.dataTransfer.files));
  });

  // Settings popover
  const pop = $("#settings"), btn = $("#settings-btn");
  const toggle = open => { pop.hidden = !open; btn.setAttribute("aria-expanded", String(open)); };
  btn.addEventListener("click", e => { e.stopPropagation(); toggle(pop.hidden); });
  $("#effort-chip").addEventListener("click", e => { e.stopPropagation(); toggle(pop.hidden); });
  document.addEventListener("click", e => { if (!pop.hidden && !pop.contains(e.target)) toggle(false); });
  document.addEventListener("keydown", e => { if (e.key === "Escape" && !pop.hidden) toggle(false); });
  for (const b of $$("#effort-seg button")) b.addEventListener("click", () => { settings.effort = b.dataset.v; saveSettings(); paintSettings(); });
  const bind = (sel, key) => {
    const n = $(sel); n.value = settings[key];
    n.addEventListener("input", () => { settings[key] = n.value; saveSettings(); });
  };
  bind("#set-temp", "temperature"); bind("#set-max", "maxTokens"); bind("#set-system", "system");
  if (!EFFORTS.includes(settings.effort)) settings.effort = "high";
  paintSettings();
}

// ================================================================ boot

// ================================================================ views
// Chat and monitor are two views of one page: switching does not reload it, so a reply keeps streaming meanwhile.

function showView(view, push) {
  const mon = view === "monitor";
  if (push) history.pushState({ view }, "", mon ? "/monitor" : "/");
  document.body.dataset.view = view;
  $("#chat-app").hidden = mon; $("#mon-view").hidden = !mon;
  $("#menu-btn").hidden = mon;
  for (const a of document.querySelectorAll("nav a[data-view]")) {
    if (a.dataset.view === view) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  document.title = mon ? "Spark Monitor" : "Spark";
  if (mon) { closeSidebar(); window.Monitor.show(); } else { window.Monitor.hide(); renderChat(); }
}

function init() {
  initHeader();
  document.addEventListener("click", e => {
    const a = e.target.closest("a[data-view]");
    if (!a || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    if (document.body.dataset.view !== a.dataset.view) showView(a.dataset.view, true);
  });
  window.addEventListener("popstate", () => showView(location.pathname === "/monitor" ? "monitor" : "chat", false));
  showView(location.pathname === "/monitor" ? "monitor" : "chat", false);
  initComposer();
  $("#new-btn").addEventListener("click", () => { selectChat(null); closeSidebar(); $("#input").focus(); });
  $("#menu-btn").addEventListener("click", () => $("#chat-app").classList.contains("sidebar-open") ? closeSidebar() : openSidebar());
  $("#sidebar-backdrop").addEventListener("click", closeSidebar);
  // Code block copy buttons (delegated: the Markdown HTML is regenerated while streaming).
  $("#chat").addEventListener("click", async e => {
    const b = e.target.closest(".copy-code");
    if (!b) return;
    const code = b.closest(".codeblock")?.querySelector("code")?.textContent ?? "";
    if (await copyText(code)) { b.textContent = t("msg.copied"); setTimeout(() => (b.textContent = t("msg.copy")), 1400); }
  });
  onLangChange(() => { paintSettings(); renderSidebar(); renderChat(); pollEngine(); });
  renderSidebar(); renderChat(true);
  fetchModel();
  pollEngine();
  setInterval(pollEngine, 10000);
  // Follow the chats other tabs add, change or delete; the chat this tab is streaming into stays this tab's.
  window.addEventListener("storage", e => {
    if (e.key === null) { chats = loadChats(); }
    else if (e.key.startsWith(CHAT)) {
      const id = e.key.slice(CHAT.length);
      if (live && live.chatId === id) return;
      const c = e.newValue ? (() => { try { return JSON.parse(e.newValue); } catch (_) { return null; } })() : null;
      const i = chats.findIndex(x => x.id === id);
      if (c && c.id === id && Array.isArray(c.messages)) { if (i >= 0) chats[i] = c; else chats.push(c); }
      else if (!e.newValue && i >= 0) chats.splice(i, 1);
      else return;
      if (id !== currentId) { renderSidebar(); return; }
      if (editing) return;                 // do not throw away an inline edit; the next save wins
    } else return;
    if (!chats.some(c => c.id === currentId)) setCurrent(null);
    renderSidebar(); renderChat();
  });
}

init();
