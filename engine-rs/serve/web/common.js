// Shared helpers for the Spark web UI: i18n, API key handling, fetch wrapper, small DOM utils.
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : v);
    }
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

// ---------------------------------------------------------------- i18n

const I18N = {
  en: {
    "app.sub": "Local inference",
    "nav.chat": "Chat", "nav.monitor": "Monitor",
    "lang.toggle": "中文", "key.button": "API key",
    "key.title": "API key", "key.desc": "The server asked for an API key. It is stored in this browser only.",
    "key.descEdit": "Stored in this browser only. Leave empty if the server has no key.",
    "key.placeholder": "Bearer key", "key.save": "Save", "key.clear": "Clear", "key.cancel": "Cancel",
    "key.wrong": "The key was rejected (401). Try again.",
    "engine.loaded": "Loaded", "engine.loading": "Loading…", "engine.unloaded": "Unloaded",
    "engine.unloading": "Unloading…", "engine.error": "Error", "engine.unknown": "Offline",
    "chat.new": "New chat", "chat.untitled": "New chat", "chat.empty": "Ask anything",
    "chat.emptySub": "The model runs on this machine. Nothing leaves your network.",
    "chat.rename": "Rename", "chat.delete": "Delete", "chat.renamePrompt": "Chat title",
    "chat.deleteConfirm": "Delete this chat?", "chat.chats": "Chats", "chat.imageTitle": "Image",
    "composer.placeholder": "Message… (Enter to send, Shift+Enter for a new line)",
    "composer.attach": "Attach images", "composer.send": "Send", "composer.stop": "Stop",
    "composer.settings": "Settings", "composer.drop": "Drop images here",
    "set.effort": "Reasoning effort", "set.temp": "Temperature", "set.maxTokens": "Max tokens",
    "set.system": "System prompt", "set.default": "server default",
    "effort.off": "off", "effort.low": "low", "effort.high": "high", "effort.xhigh": "xhigh",
    "msg.thinking": "Thinking", "msg.thought": "Thought", "msg.chars": "chars",
    "msg.copy": "Copy", "msg.copied": "Copied", "msg.regen": "Regenerate", "msg.edit": "Edit",
    "msg.saveSend": "Save & send", "msg.cancel": "Cancel", "msg.stopped": "Stopped",
    "msg.loadingModel": "Loading model…", "msg.waiting": "Waiting for the server…",
    "msg.queued": "Queued: the engine runs one request at a time, {n} ahead…",
    "msg.imagesDropped": "image(s) removed to save space",
    "badge.decode": "decode", "badge.prefill": "prefill", "badge.ttft": "TTFT",
    "badge.cached": "cached", "badge.load": "model load", "badge.tokens": "tokens",
    "err.http": "Request failed", "err.network": "Network error",
    "warn.quota": "Browser storage is full: images from older chats were removed.",
    "warn.quotaFail": "Browser storage is full; this chat could not be saved.",
    "warn.notImage": "Only images can be attached.",
    "mon.title": "System monitor", "mon.engine": "Engine", "mon.idle": "Idle unload",
    "mon.memory": "Memory", "mon.gpu": "GPU", "mon.cpu": "CPU", "mon.requests": "Requests",
    "mon.last": "Last request", "mon.load": "Load", "mon.unload": "Unload",
    "mon.since": "in this state", "mon.lastLoad": "last load", "mon.pid": "pid",
    "mon.unloadIn": "unload in", "mon.unloadAfter": "unload after", "mon.idleFor": "idle", "mon.never": "never (disabled)",
    "mon.busy": "in use", "mon.prewarm": "prewarm", "mon.minFree": "min free",
    "mon.used": "used", "mon.available": "available", "mon.cache": "page cache",
    "mon.rss": "engine RSS", "mon.swap": "swap", "mon.util": "util", "mon.temp": "temp",
    "mon.power": "power", "mon.clock": "clock", "mon.vram": "memory", "mon.load1": "load",
    "mon.soc": "SoC power", "mon.active": "active", "mon.waiting": "waiting",
    "mon.total": "total", "mon.errors": "errors", "mon.uptime": "uptime",
    "mon.chartMem": "Memory (GiB)", "mon.chartGpu": "GPU utilization (%)",
    "mon.chartGpuTP": "GPU temperature (°C) / power (W)", "mon.chartDecode": "Decode speed per request (tok/s)",
    "mon.recent": "Recent requests", "mon.time": "Time", "mon.prompt": "Prompt", "mon.completion": "Output",
    "mon.cached": "Cached", "mon.ttft": "TTFT", "mon.prefillTs": "Prefill tok/s",
    "mon.decodeTs": "Decode tok/s", "mon.accept": "Accept/round", "mon.images": "Images",
    "mon.finish": "Finish", "mon.noRequests": "No requests yet.",
    "mon.disconnected": "Cannot reach the server; retrying…", "mon.updated": "updated",
    "mon.vision": "vision", "mon.ctx": "context",
  },
  zh: {
    "app.sub": "本地推理",
    "nav.chat": "对话", "nav.monitor": "监控",
    "lang.toggle": "EN", "key.button": "API 密钥",
    "key.title": "API 密钥", "key.desc": "服务器要求 API 密钥。密钥只保存在本浏览器中。",
    "key.descEdit": "只保存在本浏览器中。服务器没有设置密钥时留空即可。",
    "key.placeholder": "Bearer 密钥", "key.save": "保存", "key.clear": "清除", "key.cancel": "取消",
    "key.wrong": "密钥被拒绝（401），请重试。",
    "engine.loaded": "已加载", "engine.loading": "加载中…", "engine.unloaded": "未加载",
    "engine.unloading": "卸载中…", "engine.error": "错误", "engine.unknown": "离线",
    "chat.new": "新对话", "chat.untitled": "新对话", "chat.empty": "有什么可以帮你？",
    "chat.emptySub": "模型运行在本机，数据不会离开你的网络。",
    "chat.rename": "重命名", "chat.delete": "删除", "chat.renamePrompt": "对话标题",
    "chat.deleteConfirm": "删除这个对话？", "chat.chats": "对话", "chat.imageTitle": "图片",
    "composer.placeholder": "输入消息…（Enter 发送，Shift+Enter 换行）",
    "composer.attach": "添加图片", "composer.send": "发送", "composer.stop": "停止",
    "composer.settings": "设置", "composer.drop": "把图片拖到这里",
    "set.effort": "推理强度", "set.temp": "温度", "set.maxTokens": "最大 token 数",
    "set.system": "系统提示词", "set.default": "服务器默认",
    "effort.off": "关闭", "effort.low": "低", "effort.high": "高", "effort.xhigh": "极高",
    "msg.thinking": "思考中", "msg.thought": "思考", "msg.chars": "字",
    "msg.copy": "复制", "msg.copied": "已复制", "msg.regen": "重新生成", "msg.edit": "编辑",
    "msg.saveSend": "保存并发送", "msg.cancel": "取消", "msg.stopped": "已停止",
    "msg.loadingModel": "正在加载模型…", "msg.waiting": "等待服务器…",
    "msg.queued": "排队中：引擎一次只跑一个请求，前面还有 {n} 个…",
    "msg.imagesDropped": "张图片已为节省空间被移除",
    "badge.decode": "解码", "badge.prefill": "预填充", "badge.ttft": "首字",
    "badge.cached": "缓存", "badge.load": "模型加载", "badge.tokens": "token",
    "err.http": "请求失败", "err.network": "网络错误",
    "warn.quota": "浏览器存储已满：已移除较早对话中的图片。",
    "warn.quotaFail": "浏览器存储已满，这个对话无法保存。",
    "warn.notImage": "只能添加图片。",
    "mon.title": "系统监控", "mon.engine": "引擎", "mon.idle": "空闲卸载",
    "mon.memory": "内存", "mon.gpu": "GPU", "mon.cpu": "CPU", "mon.requests": "请求",
    "mon.last": "最近一次请求", "mon.load": "加载", "mon.unload": "卸载",
    "mon.since": "状态持续", "mon.lastLoad": "上次加载", "mon.pid": "pid",
    "mon.unloadIn": "卸载倒计时", "mon.unloadAfter": "空闲超时", "mon.idleFor": "已空闲", "mon.never": "不卸载（已关闭）",
    "mon.busy": "使用中", "mon.prewarm": "预热", "mon.minFree": "最少空闲",
    "mon.used": "已用", "mon.available": "可用", "mon.cache": "页缓存",
    "mon.rss": "引擎 RSS", "mon.swap": "交换", "mon.util": "占用", "mon.temp": "温度",
    "mon.power": "功耗", "mon.clock": "频率", "mon.vram": "显存", "mon.load1": "负载",
    "mon.soc": "SoC 功耗", "mon.active": "进行中", "mon.waiting": "排队",
    "mon.total": "总计", "mon.errors": "错误", "mon.uptime": "运行时间",
    "mon.chartMem": "内存 (GiB)", "mon.chartGpu": "GPU 占用 (%)",
    "mon.chartGpuTP": "GPU 温度 (°C) / 功耗 (W)", "mon.chartDecode": "每个请求的解码速度 (tok/s)",
    "mon.recent": "最近的请求", "mon.time": "时间", "mon.prompt": "输入", "mon.completion": "输出",
    "mon.cached": "缓存", "mon.ttft": "首字", "mon.prefillTs": "预填充 tok/s",
    "mon.decodeTs": "解码 tok/s", "mon.accept": "接受/轮", "mon.images": "图片",
    "mon.finish": "结束", "mon.noRequests": "还没有请求。",
    "mon.disconnected": "无法连接服务器，正在重试…", "mon.updated": "更新于",
    "mon.vision": "视觉", "mon.ctx": "上下文",
  },
};

let LANG = (() => {
  try {
    const saved = localStorage.getItem("spark_lang");
    if (saved === "zh" || saved === "en") return saved;
  } catch (_) { /* storage blocked */ }
  return /^zh/i.test(navigator.language || "") ? "zh" : "en";
})();

function t(key) { return (I18N[LANG] && I18N[LANG][key]) ?? I18N.en[key] ?? key; }

const langListeners = [];
function onLangChange(fn) { langListeners.push(fn); }

// Fill every element tagged with data-i18n / data-i18n-title / data-i18n-ph.
function applyI18n(root = document) {
  document.documentElement.lang = LANG === "zh" ? "zh-CN" : "en";
  for (const n of $$("[data-i18n]", root)) n.textContent = t(n.dataset.i18n);
  for (const n of $$("[data-i18n-title]", root)) { n.title = t(n.dataset.i18nTitle); n.setAttribute("aria-label", n.title); }
  for (const n of $$("[data-i18n-ph]", root)) n.placeholder = t(n.dataset.i18nPh);
}

function setLang(lang) {
  LANG = lang;
  try { localStorage.setItem("spark_lang", lang); } catch (_) { /* ignore */ }
  applyI18n();
  for (const fn of langListeners) fn();
}

// ---------------------------------------------------------------- formatting

const DASH = "—";
const isNum = v => typeof v === "number" && Number.isFinite(v);
function fmt(v, digits = 1, unit = "") { return isNum(v) ? v.toFixed(digits) + unit : DASH; }
function fmtInt(v) { return isNum(v) ? Math.round(v).toLocaleString() : DASH; }
function fmtDur(s) {
  if (!isNum(s)) return DASH;
  s = Math.max(0, s);
  if (s < 60) return s.toFixed(s < 10 ? 1 : 0) + " s";
  if (s < 3600) return `${Math.floor(s / 60)}m ${String(Math.floor(s % 60)).padStart(2, "0")}s`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}m`;
  return `${Math.floor(s / 86400)}d ${Math.floor((s % 86400) / 3600)}h`;
}
function fmtTime(ts) { return isNum(ts) ? new Date(ts * 1000).toLocaleTimeString() : DASH; }

// ---------------------------------------------------------------- API key + fetch

const KEY_STORE = "spark_api_key";
function getKey() { try { return localStorage.getItem(KEY_STORE) || ""; } catch (_) { return ""; } }
function setKey(k) {
  try { k ? localStorage.setItem(KEY_STORE, k) : localStorage.removeItem(KEY_STORE); } catch (_) { /* ignore */ }
}

let keyDialogPromise = null;   // one modal shared by all concurrent 401s
let keyPromptDismissed = false; // background polls stop prompting once the user cancelled

// Show the key modal. Resolves true if the user saved/cleared a key, false on cancel.
function promptKey({ rejected = false, edit = false } = {}) {
  if (keyDialogPromise) return keyDialogPromise;
  keyDialogPromise = new Promise(resolve => {
    const input = el("input", { type: "password", autocomplete: "off", spellcheck: "false", class: "input", placeholder: t("key.placeholder") });
    input.value = getKey();
    const finish = ok => { overlay.remove(); keyDialogPromise = null; if (!ok) keyPromptDismissed = true; else keyPromptDismissed = false; resolve(ok); };
    const form = el("form", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": t("key.title") },
      el("h2", { text: t("key.title") }),
      el("p", { class: "muted", text: edit ? t("key.descEdit") : t("key.desc") }),
      rejected ? el("p", { class: "error-text", text: t("key.wrong") }) : null,
      input,
      el("div", { class: "modal-actions" },
        el("button", { type: "button", class: "btn", text: t("key.clear"), onclick: () => { setKey(""); finish(true); } }),
        el("span", { class: "spacer" }),
        el("button", { type: "button", class: "btn", text: t("key.cancel"), onclick: () => finish(false) }),
        el("button", { type: "submit", class: "btn primary", text: t("key.save") })));
    form.addEventListener("submit", e => { e.preventDefault(); setKey(input.value.trim()); finish(true); });
    form.addEventListener("keydown", e => { if (e.key === "Escape") finish(false); });
    const overlay = el("div", { class: "modal-overlay" }, form);
    document.body.append(overlay);
    setTimeout(() => input.focus(), 0);
  });
  return keyDialogPromise;
}

// fetch() with the stored key. On 401 asks for a key and retries.
// interactive=false (background polls) prompts only until the user has cancelled once.
async function apiFetch(path, opts = {}, { interactive = true } = {}) {
  let rejected = false;
  for (;;) {
    const key = getKey();
    const headers = Object.assign({}, opts.headers || {});
    if (key) headers.Authorization = `Bearer ${key}`;
    const res = await fetch(path, Object.assign({ cache: "no-store" }, opts, { headers }));
    if (res.status !== 401) return res;
    if (!interactive && keyPromptDismissed) return res;
    const sentKey = key;
    // If another prompt already changed the key while we were in flight, just retry.
    if (getKey() !== sentKey) continue;
    const ok = await promptKey({ rejected: rejected || !!sentKey });
    if (!ok) return res;
    rejected = true;
  }
}

async function apiJSON(path, opts, flags) {
  const res = await apiFetch(path, opts, flags);
  let body = null;
  try { body = await res.json(); } catch (_) { /* non-JSON */ }
  if (!res.ok) {
    const msg = body && body.error && body.error.message ? body.error.message : `HTTP ${res.status}`;
    const err = new Error(msg); err.status = res.status; throw err;
  }
  return body;
}

// ---------------------------------------------------------------- header wiring

// Wire the shared header controls (language toggle, key button) present on both pages.
function initHeader() {
  applyI18n();
  const lang = $("#lang-btn");
  if (lang) lang.addEventListener("click", () => setLang(LANG === "zh" ? "en" : "zh"));
  const key = $("#key-btn");
  if (key) key.addEventListener("click", () => promptKey({ edit: true }));
}

const ENGINE_STATES = ["loaded", "loading", "unloaded", "unloading", "error"];
function engineLabel(state) { return ENGINE_STATES.includes(state) ? t("engine." + state) : t("engine.unknown"); }

function toast(msg, kind = "warn", ms = 5000) {
  let box = $("#toasts");
  if (!box) { box = el("div", { id: "toasts", class: "toasts", role: "status", "aria-live": "polite" }); document.body.append(box); }
  const n = el("div", { class: "toast " + kind, text: msg });
  box.append(n);
  setTimeout(() => n.remove(), ms);
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch (_) {
    // Fallback for http:// LAN origins where the async clipboard API is unavailable.
    const ta = el("textarea", { style: "position:fixed;opacity:0" }); ta.value = text;
    document.body.append(ta); ta.select();
    let ok = false; try { ok = document.execCommand("copy"); } catch (_) { /* ignore */ }
    ta.remove(); return ok;
  }
}
