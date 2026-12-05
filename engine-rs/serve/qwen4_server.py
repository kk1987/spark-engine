#!/usr/bin/env python3
"""OpenAI-compatible front end for `spark-engine qwen4-serve` (Qwen4-35B-A3B, single GPU).

Reuses openai_server.py (HTTP, SSE, metrics, stop strings, reasoning split) and adds Qwen4 specifics:
- tokenizer-compat fallback (Qwen4 ships tokenizer.json & chat_template.jinja in tokenizer-compat/)
- forwards top_p and top_k alongside temperature & seed to the engine
- Qwen4 reasoning_effort mapping (off / low / high / xhigh, default high) and XML tool-call parser
"""
import json, math, os, re, sys, uuid
from pathlib import Path

import jinja2
from jinja2.ext import Extension
import openai_server as o

o.EOS[:] = [248046, 248044]  # <|im_end|>, <|endoftext|>
o.VERSION = "spark-engine qwen4 (openai-compatible front end)"
_FN = re.compile(r"<function=([^>\n]+)>")
_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


class _GenerationExt(Extension):
    """Accept HuggingFace's {% generation %}...{% endgeneration %} chat-template block."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


_orig_env = o.jinja2.Environment


def _qwen4_env(*a, **kw):
    exts = list(kw.get("extensions") or [])
    if _GenerationExt not in exts:
        exts.append(_GenerationExt)
    kw["extensions"] = exts
    return _orig_env(*a, **kw)


o.jinja2.Environment = _qwen4_env


class Qwen4ToolCalls(o.ToolCalls):
    def _parse(self, body):
        m = _FN.search(body)
        name = m.group(1).strip() if m else body.strip()
        args = {p.group(1).strip(): self._value(name, p.group(1).strip(), p.group(2)) for p in _PARAM.finditer(body)}
        call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        self.calls.append(call)
        return call


_EFFORT = {
    "none": "off", "off": "off", "minimal": "low", "low": "low",
    "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh",
}


class Qwen4App(o.App):
    def __init__(self, args):
        d = Path(args.model_dir)
        if not (d / "tokenizer.json").exists() and (d / "tokenizer-compat" / "tokenizer.json").exists():
            args.model_dir = str(d / "tokenizer-compat")
        super().__init__(args)
        self.default_temperature = float(os.environ.get("QWEN4_DEFAULT_TEMPERATURE", os.environ.get("GLM53_SERVE_DEFAULT_TEMPERATURE", "1.0")))
        self.default_top_p = float(os.environ.get("QWEN4_DEFAULT_TOP_P", "0.95"))
        self.default_top_k = int(os.environ.get("QWEN4_DEFAULT_TOP_K", "20"))

    def limits(self, body, n_prompt):
        mx, stops, stop_ids, samp = super().limits(body, n_prompt)
        tp = body.get("top_p")
        samp["top_p"] = self.default_top_p if tp is None else float(tp)
        tk = body.get("top_k")
        samp["top_k"] = self.default_top_k if tk is None else int(tk)
        if not math.isfinite(samp["top_p"]) or samp["top_p"] <= 0 or samp["top_p"] > 1:
            raise o.ApiError(400, "top_p must be in (0, 1]", param="top_p")
        if samp["top_k"] < 0:
            raise o.ApiError(400, "top_k must be >= 0", param="top_k")
        return mx, stops, stop_ids, samp

    def chat_prompt(self, body):
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise o.ApiError(400, "messages must be a non-empty list", param="messages")
        messages = []
        for m in msgs:
            mm = dict(m)
            mm["content"] = self._text(m.get("content"))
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
                raise o.ApiError(400, f"reasoning_effort {effort!r} is not supported", param="reasoning_effort")
            if _EFFORT[e] == "off":
                kwargs["enable_thinking"] = False
            else:
                kwargs["reasoning_effort"] = _EFFORT[e]
        try:
            text = self.template.render(
                messages=messages,
                tools=body.get("tools"),
                add_generation_prompt=body.get("add_generation_prompt", True),
                **kwargs,
            )
        except jinja2.TemplateError as e:
            raise o.ApiError(400, f"chat template error: {e}")
        reasoning = text.rstrip("\n").endswith(o.THINK_OPEN)
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return ids, reasoning, [], ids


o.ToolCalls = Qwen4ToolCalls
o.App = Qwen4App

if __name__ == "__main__":
    defaults = {
        "--socket": "/tmp/spark-qwen4.sock",
        "--model-name": "qwen4-35b-a3b",
        "--vision": "off",
        "--max-model-len": "262144",
        "--max-tokens": "8192",
    }
    for k, v in defaults.items():
        if k not in sys.argv:
            sys.argv += [k, v]
    o.main()
