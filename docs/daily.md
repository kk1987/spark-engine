# The `daily` branch: Qwen4-35B-A3B for everyday use

This branch is a long-lived personal fork of the Qwen4 NVFP4 + DFlash2 work (`pr/qwen4`) for running Qwen4-35B-A3B as an
always-available local service on one GB10-class machine (developed on an RTX Spark N1X). It adds:

- **Pictures and videos** through the checkpoint's own vision tower, on the GPU.
- **Idle unload**: the front end owns the engine process, starts it on the first request and stops it when idle.
- **API key** on the HTTP API.
- **Web UI**: a chat page with picture upload and a monitor page, served by the front end at `/` and `/monitor`.

Text generation is unchanged: greedy output is token-for-token identical to `pr/qwen4` (three prompts of 290-600
tokens, 2026-12-08).

## Start

```sh
cargo build --release                       # in engine-rs (as for pr/qwen4)
cp spark.env.example spark.env              # or point SPARK_ENV at your own file; see the Qwen4 settings below
engine-rs/serve/start-qwen4-daily.sh        # foreground; a systemd service can run it as is
```

Settings, in the `SPARK_ENV` file or the environment:

| Variable | Default | Meaning |
|---|---|---|
| `QWEN4_MODEL`, `QWEN4_DFLASH_MODEL`, `QWEN4_*` | | as for `start-qwen4.sh` |
| `QWEN4_VISION` | off | `1` loads the vision tower (0.83 GiB) and accepts pictures and videos |
| `QWEN4_VIS_ATT` | `f16` | vision attention: `f16` (flash) or `f32` (exact, about 2x slower on large pictures) |
| `SPARK_HOST`, `SPARK_PORT` | `127.0.0.1`, 8888 | where the front end listens |
| `SPARK_API_KEY` | none | required for a non-loopback host; clients send `Authorization: Bearer <key>` or `x-api-key` |
| `SPARK_IDLE_UNLOAD` | 600 | seconds without a request before the engine stops; 0 = never |
| `SPARK_MIN_FREE_GIB` | 34 | MemAvailable needed to start the engine; below it requests get 503 |
| `SPARK_SOCKET` | `/tmp/spark-qwen4.sock` | engine socket |

Extra arguments go to `qwen4_server.py`: `--preload` (start the engine at once), `--no-prewarm`, `--idle-unload S`,
`--min-free-gib G`.

## Idle unload and page-cache prewarm

States: `unloaded` -> `loading` (first request, `POST /api/load` or `--preload`) -> `loaded` -> `unloading` (idle timeout
or `POST /api/unload`) -> `unloaded`. Requests that arrive during a load wait for it; the response's `load_ms` timing
(`glm53_timing`, or `spark_timing` in the last chunk of a stream with `include_usage`) says how long. A load is refused
with 503 while MemAvailable is below `SPARK_MIN_FREE_GIB`, so a game or another model keeps its memory; the engine needs
about 27 GiB resident and peaks higher while it loads.

While unloaded, the front end reads the weight files once into the page cache. Measured on the N1X (2026-12-08, weights
on an NTFS partition): engine start 24 s from a cold cache, 13 s from a warm one (18 s with the vision tower and its
warm-up). The page cache is not memory anyone else is denied: the kernel drops clean cache under pressure. The engine
drops the cache of the shards it has loaded (`Checkpoint::release_shards`), so a loaded engine does not hold both. With
`--no-prewarm` every load is a cold load.

## Pictures

The front end takes OpenAI `image_url` / `video_url` parts (data URLs, http(s), allow-listed local files) and the other
shapes of `openai_server._content`. The official encoder (`encoding_qwen4.py`) renders each media part as
`<|vision_start|><|image_pad|><|vision_end|>`; the front end resizes the picture with the official processors' geometry
(`mm_qwen4.py`), expands the pad into salted placeholder ids and sends the canvas to the engine, which runs the vision
tower (`src/qwen4/vision.rs`: the BF16 weights widened to FP32, fp16 flash attention) on the prompt chunks that contain
the placeholders and writes the merged rows into the embedding. Positions follow Qwen3-VL's mRoPE (the table the QSA
kernels already read); prefix reuse and prompt checkpoints work across turns that repeat a picture.

Measured on the N1X: a 640x480 picture (300 tokens) encodes in about 7 ms after the first request; a 2048x1536 picture
(3072 tokens) in 1.8 s with fp16 attention, 3.7 s with FP32 (`qwen4-vision-probe`: merged rows of the two differ by relL2
0.0017, worst row cosine 0.9993). Rounding the linears' activations to bf16 as well brought it to 1.1 s but a worst row
cosine of 0.78, so the linears stay FP32. Checked by asking: colours of a four-quadrant picture, transcribing printed
text, counting shapes, two pictures in one message, and a follow-up turn that reuses the cached picture.

`spark-engine qwen4-vision-probe <model_dir> <canvas.u8> <height> <width>` times the tower on a raw RGB canvas and
compares fp16 and FP32 attention.

## Concurrency

Each store (QWEN4_SERVE_STORES, 1..4, QWEN4_KV_TOKENS / stores positions each) runs one request; more queue in arrival
order. The service runs 4 stores x 262144 (QWEN4_KV_TOKENS=1048576: KV pool 10.8 GiB instead of 2.7, engine RSS
about 39 GiB instead of 28, so SPARK_MIN_FREE_GIB=46), and every request keeps the full context. Every loop turn prefills one piece of the oldest
prompt still prefilling (8192 tokens, 2048 while others decode: they wait for it, about 0.5 s), then runs one decode
round over every decoding request: one target pass over all their verify rows (`BatchDecoder` in `qwen4/graph.rs`,
CUDA graphs captured per set of stores), a commit graph, then one DFlash2 absorb / propose graph for all of them
(segment-aware conv, RoPE, KV append and selector kernels; attention per store). Dense projections and the HC mixes
take tensor-core kernels for 5..16 rows (QWEN4_GEMV_TC=0 / QWEN4_HC_TC=0: CUDA cores), and QSA attention runs one
segmented pass per layer over all sequences (QWEN4_QSA_SEGS=0: one pass per sequence). A lone request runs exactly as
before.

Measured on the N1X (the llm-eval concurrency probe, 1 / 2 / 4 streams of 1024 tokens, three rounds; greedy: four
300-token prompts at once):

| streams | aggregate tok/s | per stream |
|---|---|---|
| 1 | 102 | 104 |
| 2 | 134 | 76 |
| 4 | 170 (203 greedy) | 48 |

The same session with the per-store proposals (a4d84da) gave 101 / 139 / 140 (169 greedy); before batching the 4
streams ran one by one at 98. What remains at 4 x 4 rows is mostly the routed experts: 16 rows touch about 100
distinct experts per layer instead of 30, read at the memory bandwidth. Batched rows sum in another order than a lone
row, so a request's greedy text can change with its batch from a near-tie token on.

## Web UI

`GET /` opens the chat, `GET /monitor` the monitor: two views of one static page in `engine-rs/serve/web/` (no build
step, no external requests), so switching between them does not interrupt a reply that is streaming. The page asks for
the API key when the server answers 401. The chat keeps each conversation in its own localStorage entry, so several tabs
or windows can be open at once; the engine runs up to QWEN4_SERVE_STORES requests at once (see Concurrency), and a
request sent while all of them are busy shows that it is queued. A request without max_tokens (the chat leaves it out unless set) gets 65536 tokens for thinking and answer together. Each tab keeps its own open chat across reloads (sessionStorage); a new tab starts a new one. Hovering a message shows when it was sent or finished. The chat shows the thinking separately, renders Markdown, takes pictures by button, paste or drag-and-drop
(downscaled in the browser to 2048 px), and shows decode / prefill speed, time to first token and model load time per
answer. The monitor polls `GET /api/status` (engine state, idle countdown, memory, GPU from `nvidia-smi`, CPU, the last
100 requests) and has load / unload buttons.

## Archive

Every `/v1/chat/completions` and `/v1/completions` request is archived for good, with no expiry, under
SPARK_ARCHIVE_DIR (default `~/.local/share/spark-engine/archive`): one gzip member per request appended to
`<YYYY-MM-DD>.jsonl.gz` (local date; read with `zcat`). A record holds the request body as sent, the reply (reasoning,
content and the raw generated text with special tokens), finish, usage, timings, the client address and any error.
Inline images are written once each as `images/<sha256>.<ext>` and referenced as `archive:images/...` in the request.
Requests rejected before generation (bad JSON, too long) are not archived.

## Keeping up with upstream

Upstream's own Qwen4 (official FP8 by default, v0.3.17+) lives in the `qwen` module; this branch's `qwen4` module is the
separate NVFP4 + DFlash2 engine. Merging upstream releases mostly touches other files; the Qwen4 serve front end
(`qwen4_server.py`) is this branch's own.
