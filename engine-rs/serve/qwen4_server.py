#!/usr/bin/env python3
"""OpenAI-compatible front end for `spark-engine qwen4-serve` (Qwen4-35B-A3B, single GPU).

Reuses openai_server.py (HTTP, SSE, metrics, stop strings, reasoning split) and adds the Qwen4 specifics:
- prompts from the checkpoint's own encoding_qwen4.py (Qwen4ChatEncoder): message text is tokenized without matching
  control tokens, so "<|im_end|>" or "<think>" inside a message, a tool result or a document stays plain text (the
  encoder's anti-injection; re-tokenizing the rendered compat template turns them into real control tokens). The
  tokenizer is tokenizer-compat/tokenizer.json (the reference Qwen4Tokenizer needs tiktoken); without
  encoding_qwen4.py the compat chat_template.jinja renders the prompt
- top_p and top_k go to the engine alongside temperature and seed (top_k 0 or -1: off)
- reasoning_effort: none/off -> thinking off; minimal/low -> low; medium/high -> high (default); xhigh/max -> xhigh
- the qwen3_coder tool-call format of Qwen3.8 (qwen_server.QwenToolCalls)
- images / videos (--vision on; the engine needs QWEN4_VISION=1): the official encoder renders each media part as
  <|vision_start|><|image_pad|><|vision_end|>; the pad becomes the salted run the engine fills from the canvas
  (mm_qwen.expand with the official processors' geometry, mm_qwen4)
"""
import importlib.util, json, math, os, sys, time
from pathlib import Path

import jinja2
from jinja2.ext import Extension
from tokenizers import Tokenizer
import openai_server as o
from qwen_server import QwenToolCalls
if o.media_mod is not None:
    import mm_qwen4                       # noqa: F401  (Qwen4 geometry over mm_qwen, which qwen_server imported)


class _GenerationExt(Extension):
    """Accept HuggingFace's {% generation %}...{% endgeneration %} chat-template block."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class _SegTok:
    """encoding_qwen4.TokenizerProtocol over tokenizer.json: allow_special=False encodes with a copy that has no added
    tokens, so special-token strings in data stay plain bytes (ids identical to the reference tokenizer's, e.g.
    "<|im_end|>" -> 27 91 316 6018 91 29 and the README-tokenizer.md example)."""

    def __init__(self, path):
        self.full = Tokenizer.from_file(str(path))
        j = json.loads(Path(path).read_text())
        j["added_tokens"] = []
        self.plain = Tokenizer.from_str(json.dumps(j))

    def tokenize_segment(self, text, *, allow_special=False):
        return (self.full if allow_special else self.plain).encode(text, add_special_tokens=False).ids

    def decode(self, ids, **_):
        return self.full.decode([ids] if isinstance(ids, int) else ids, skip_special_tokens=False)


def _encoder(model_dir, tok_path):
    """Qwen4ChatEncoder of the checkpoint's encoding_qwen4.py, or None when the directory has none."""
    f = Path(model_dir) / "encoding_qwen4.py"
    if not f.exists():
        return None
    spec = importlib.util.spec_from_file_location("encoding_qwen4", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod      # dataclasses resolve the module's annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod.Qwen4ChatEncoder(_SegTok(tok_path))


def _int_param(body, name, default):
    v = body.get(name)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not v.is_integer()):
        raise o.ApiError(400, f"{name} must be an integer", param=name)
    return int(v)


def _float_param(body, name, default):
    v = body.get(name)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise o.ApiError(400, f"{name} must be a number", param=name)
    return float(v)


_EFFORT = {
    "none": "off", "off": "off", "minimal": "low", "low": "low",
    "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh",
}
_ENC_KW = ("enable_thinking", "reasoning_effort", "preserve_thinking")   # what Qwen4ChatEncoder.encode takes


class Qwen4App(o.App):
    jinja_extensions = o.App.jinja_extensions + (_GenerationExt,)   # the compat template's {% generation %} blocks

    def __init__(self, args):
        d = Path(args.model_dir)
        if not (d / "tokenizer.json").exists() and (d / "tokenizer-compat" / "tokenizer.json").exists():
            args.model_dir = str(d / "tokenizer-compat")
        super().__init__(args)
        self.enc = _encoder(d, Path(args.model_dir) / "tokenizer.json")
        self.enc_tok = getattr(self.enc, "tok", None) or _SegTok(Path(args.model_dir) / "tokenizer.json")
        print(f"[qwen4-server] prompts: {'encoding_qwen4.py' if self.enc else 'compat chat template (no encoding_qwen4.py)'}", flush=True)
        self.default_temperature = float(os.environ.get("QWEN4_DEFAULT_TEMPERATURE", "1.0"))
        self.default_top_p = float(os.environ.get("QWEN4_DEFAULT_TOP_P", "0.95"))
        self.default_top_k = int(os.environ.get("QWEN4_DEFAULT_TOP_K", "20"))

    def tool_parser(self, tools, body):
        return QwenToolCalls(tools)

    def limits(self, body, n_prompt):
        mx, stops, stop_ids, samp = super().limits(body, n_prompt)
        samp["top_p"] = _float_param(body, "top_p", self.default_top_p)
        if not math.isfinite(samp["top_p"]) or samp["top_p"] <= 0 or samp["top_p"] > 1:
            raise o.ApiError(400, "top_p must be in (0, 1]", param="top_p")
        samp["top_k"] = _int_param(body, "top_k", self.default_top_k)
        if samp["top_k"] < -1:
            raise o.ApiError(400, "top_k must be >= -1 (0 or -1: off)", param="top_k")
        samp["top_k"] = max(samp["top_k"], 0)
        return mx, stops, stop_ids, samp

    def _content4(self, content, k, media):
        """Message content for the encoder: text as is; parts as {"type": "text"} (input_text too) and media parts as
        {"type": "image" | "video", "_mm": i} (the encoder renders a pad for them; `_mm` survives its message normalization,
        so the pads' media order can be read back), the media collected into `media`."""
        if isinstance(content, dict):
            content = [content]
        if content is None or isinstance(content, str) or not isinstance(content, list):
            return self._text(content)
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append({"type": "text", "text": p})
                continue
            if not isinstance(p, dict):
                raise o.ApiError(400, f"messages[{k}]: content parts must be objects or strings", param="messages")
            t = p.get("type")
            kind = o.media_mod.part_kind(p) if o.media_mod is not None else None
            if t in ("text", "input_text"):
                parts.append({"type": "text", "text": p.get("text", "")})
            elif kind in ("image", "video") or t in ("image", "image_url", "video", "video_url", "input_image", "input_video"):
                if self.media is None:
                    raise o.ApiError(400, "image/video input is disabled on this server (--vision off)", param="messages")
                parts.append({"type": kind, "_mm": len(media)})
                media.append(p)
            elif t in ("audio", "audio_url", "input_audio"):
                raise o.ApiError(400, "this model has no audio encoder; audio input is not supported", param="messages")
            else:
                raise o.ApiError(400, f"content part type {t!r} is not supported", param="messages")
        if not any(p["type"] != "text" for p in parts):
            return "".join(p["text"] for p in parts)      # text-only parts render as the joined string
        return parts

    def _media_prompt(self, ids, reasoning, messages, media, preserve, body):
        """The encoder's ids with one pad per media part -> (engine ids with salted runs, reasoning, media specs, plain
        ids): media in the order of the encoder's own message view (as the official processor harvests them), loaded and
        resized (mm.Media, mm_qwen4 geometry) and expanded (mm_qwen.expand)."""
        t0 = time.time()
        order = [p["_mm"] for m in self.enc.normalize_messages(messages, preserve_thinking=preserve)
                 for p in (m.get("content") if isinstance(m.get("content"), list) else []) if isinstance(p, dict) and "_mm" in p]
        n_pads = sum(1 for t in ids if t in (o.media_mod.IMAGE_TOKEN, o.media_mod.VIDEO_TOKEN))
        if sorted(order) != list(range(len(media))) or n_pads != len(media):
            raise o.ApiError(400, f"the encoder rendered {n_pads} media placeholders for {len(media)} media parts", param="messages")
        items = self._load_media([media[i] for i in order], body)
        try:
            ids, specs, plain = o.media_mod.expand(ids, items, lambda t: self.enc_tok.tokenize_segment(t, allow_special=True))
        except o.media_mod.MediaError as e:
            raise o.ApiError(e.code, e.message, param="messages")
        specs[0]["prep_ms"] = (time.time() - t0) * 1000     # fetch + decode + canvas (cached items: lookup only)
        return ids, reasoning, specs, plain

    def chat_prompt(self, body):
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise o.ApiError(400, "messages must be a non-empty list", param="messages")
        messages, media = [], []
        for k, m in enumerate(msgs):
            if not isinstance(m, dict):
                raise o.ApiError(400, "each message must be an object", param="messages")
            mm = dict(m)
            mm["content"] = self._content4(m.get("content"), k, media)
            if mm.get("tool_calls"):
                calls = []
                for tc in mm["tool_calls"]:
                    tc = dict(tc)
                    f = dict(tc.get("function") or {})
                    a = f.get("arguments")
                    if isinstance(a, str):
                        try:
                            a = json.loads(a) if a.strip() else {}
                        except ValueError:
                            raise o.ApiError(400, "tool_calls[].function.arguments must be a JSON object string", param="messages")
                    f["arguments"] = a if isinstance(a, dict) else {}
                    tc["function"] = f
                    calls.append(tc)
                mm["tool_calls"] = calls
            messages.append(mm)

        kwargs = dict(body.get("chat_template_kwargs") or {})
        if "thinking" in kwargs and "enable_thinking" not in kwargs:
            kwargs["enable_thinking"] = kwargs.pop("thinking")
        reasoning_obj = body.get("reasoning")
        if reasoning_obj is not None and not isinstance(reasoning_obj, dict):
            raise o.ApiError(400, "reasoning must be an object", param="reasoning")
        effort = kwargs.pop("reasoning_effort", None) or body.get("reasoning_effort") or (reasoning_obj or {}).get("effort")
        th = body.get("thinking")
        if isinstance(th, dict) and th.get("type") == "disabled":
            kwargs.setdefault("enable_thinking", False)
        if effort is not None:
            e = str(effort).strip().lower()
            if e not in _EFFORT:
                raise o.ApiError(400, f"reasoning_effort {effort!r} is not supported ({', '.join(_EFFORT)})", param="reasoning_effort")
            if _EFFORT[e] == "off":
                kwargs["enable_thinking"] = False
            else:
                kwargs["reasoning_effort"] = _EFFORT[e]
        gen = body.get("add_generation_prompt", True)
        if self.enc is not None:
            try:
                segs = self.enc.encode(messages, body.get("tools") or None, add_generation_prompt=gen,
                                       **{k: v for k, v in kwargs.items() if k in _ENC_KW})
            except (ValueError, TypeError, KeyError, AttributeError) as e:
                raise o.ApiError(400, f"prompt encoding error: {e}", param="messages")
            ids = self.enc.to_tokens(segs)
            reasoning = bool(segs) and segs[-1].text.endswith(o.THINK_OPEN)
            if not media:
                return ids, reasoning, [], ids
            return self._media_prompt(ids, reasoning, messages, media, kwargs.get("preserve_thinking", True), body)
        if media:
            raise o.ApiError(400, "image/video input needs the checkpoint's encoding_qwen4.py", param="messages")
        try:
            text = self.template.render(messages=messages, tools=body.get("tools"), add_generation_prompt=gen, **kwargs)
        except jinja2.TemplateError as e:
            raise o.ApiError(400, f"chat template error: {e}")
        reasoning = text.rstrip("\n").endswith(o.THINK_OPEN)
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return ids, reasoning, [], ids


def _daily_main():
    """--supervise: the front end starts / stops the engine itself (daily.py: idle unload, page-cache prewarm, memory check),
    guards the API with SPARK_API_KEY and serves the web UI. Engine settings come from the environment (SPARK_ENV sourced by
    start-qwen4-daily.sh). Remaining arguments go to openai_server's parser."""
    import argparse, glob, signal
    import daily
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--supervise", action="store_true")
    ap.add_argument("--idle-unload", type=float, default=float(os.environ.get("SPARK_IDLE_UNLOAD", "600")),
                    help="seconds without a request before the engine is stopped (0: never)")
    ap.add_argument("--min-free-gib", type=float, default=float(os.environ.get("SPARK_MIN_FREE_GIB", "34")),
                    help="MemAvailable needed to start the engine (0: no check)")
    ap.add_argument("--no-prewarm", action="store_true", help="do not read the weights into the page cache while unloaded")
    ap.add_argument("--preload", action="store_true", help="start the engine at once instead of on the first request")
    dargs, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    env = dict(os.environ)
    for k in ("SPARK_HOME", "SPARK_BIN", "QWEN4_MODEL"):
        if not env.get(k):
            raise SystemExit(f"--supervise needs {k} in the environment (source the SPARK_ENV file)")
    vision = env.get("QWEN4_VISION") == "1"
    sock = "/tmp/spark-qwen4.sock"
    if "--socket" in rest:
        sock = rest[rest.index("--socket") + 1]
    if "--vision" not in rest:
        sys.argv += ["--vision", "on" if vision else "off"]
    if "--max-model-len" not in rest:      # the engine reports it once loaded; until then the same formula as serve.rs
        kv = (int(env.get("QWEN4_KV_TOKENS", "262144")) // 4 if int(env.get("QWEN4_KV_TOKENS", "262144")) // 4 > 1024 else 1024) * 4
        stores = min(max(int(env.get("QWEN4_SERVE_STORES", "1")), 1), 4)
        sys.argv += ["--max-model-len", str((kv // stores // 4) * 4 - 17)]
    cmd = ["bash", "-c", 'source "$SPARK_HOME/scripts/env.sh" && exec "$SPARK_BIN" qwen4-serve "$QWEN4_MODEL" "$1"', "qwen4-serve", sock]
    files = sorted(glob.glob(os.path.join(env["QWEN4_MODEL"], "*.safetensors")))
    if env.get("QWEN4_DFLASH_MODEL", "none") not in ("", "none"):
        files += sorted(glob.glob(os.path.join(env["QWEN4_DFLASH_MODEL"], "*.safetensors")))
    key = env.get("SPARK_API_KEY") or env.get("STRATA_API_KEY") or ""

    class DailyApp(daily.DailyMixin, Qwen4App):
        def __init__(self, args):
            super().__init__(args)
            sup = daily.Supervisor(self, cmd, env, sock, dargs.idle_unload, dargs.min_free_gib, files, not dargs.no_prewarm)
            self.daily_init(sup, key, vision)
            _state["app"] = self
            if dargs.preload:
                sup.load_async()
            else:
                sup._start_prewarm()

    _state = {}
    make = o.make_handler
    o.make_handler = lambda app: daily.wrap_handler(make(app), app)
    o.App = DailyApp

    def _term(signum, frame):
        app = _state.get("app")
        if app is not None:
            app.sup.shutdown()
        os._exit(0)

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    host = rest[rest.index("--host") + 1] if "--host" in rest else "0.0.0.0"
    if not key and host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"binding {host} exposes the server to the network: set SPARK_API_KEY first")
    print(f"[daily] idle unload {dargs.idle_unload:g} s, min free {dargs.min_free_gib:g} GiB, prewarm "
          f"{'off' if dargs.no_prewarm else 'on'}, vision {'on' if vision else 'off'}, API key {'set' if key else 'none'}", flush=True)
    o.main()


if __name__ == "__main__":      # patch openai_server only when run, importing this module has no side effects
    o.EOS[:] = [248046, 248044]  # <|im_end|>, <|endoftext|>
    o.VERSION = "spark-engine qwen4 (openai-compatible front end)"
    o.App = Qwen4App
    defaults = {
        "--socket": "/tmp/spark-qwen4.sock",
        "--model-name": "qwen4-35b-a3b",
        "--vision": "off",
        "--max-model-len": "262127",   # the engine's limit with the default QWEN4_KV_TOKENS and one store
        "--max-tokens": "65536",     # thinking + answer when the request omits max_tokens; Qwen suggests long budgets
    }
    for k, v in defaults.items():
        if k not in sys.argv and not (k in ("--vision", "--max-model-len") and "--supervise" in sys.argv):
            sys.argv += [k, v]
    if "--supervise" in sys.argv:
        _daily_main()
    else:
        o.main()
