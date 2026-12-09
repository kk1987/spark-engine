"""Everyday-use layer of the Qwen4 front end (qwen4_server.py --supervise): the front end owns the engine process, loads it on
demand and unloads it when idle, guards the API with a key, and serves a chat / monitor web UI.

Engine lifecycle (Supervisor):
  - unloaded -> loading on the first request (or POST /api/load, or --preload): refused with 503 while MemAvailable is below
    --min-free-gib, so a game or another model keeps its memory. Requests that arrive while it loads wait for it.
  - loaded -> unloading after --idle-unload seconds without a request (0 = never), or POST /api/unload.
  - after an unload (and at start without --preload) the weight files are read once into the page cache in the background
    (--prewarm). Measured on the N1X (2026-12-08): engine start 24 s from a cold cache, 13 s from a warm one; the cache
    costs no memory anyone else needs (the kernel drops clean page cache under pressure), so idle unload frees ~27 GiB
    while a reload stays about half as long. The engine drops the cache of the shards it loaded itself
    (Checkpoint::release_shards), so a loaded engine does not hold both.
Auth: SPARK_API_KEY (or STRATA_API_KEY) set -> /v1/*, /api/*, /metrics and /tokenize need "Authorization: Bearer <key>" or
  "x-api-key: <key>"; the web pages and their assets are public (they hold no data). /health is open.
Web: GET / (chat), GET /monitor, GET /web/<file> (serve/web/), GET /api/status, POST /api/load, POST /api/unload.
Archive: every /v1/chat/completions and /v1/completions request is kept, with no expiry, in SPARK_ARCHIVE_DIR (default
  ~/.local/share/spark-engine/archive): one gzip member per request appended to <YYYY-MM-DD>.jsonl.gz (local date; read with
  zcat), holding the request body, the reply (reasoning, content and the raw generated text), finish, usage, timings and
  any error. Inline images (data: URLs) are stored once each as images/<sha256>.<ext> and referenced as "archive:images/...".
"""
import base64, collections, copy, gzip, hashlib, hmac, json, os, re, shutil, socket, subprocess, threading, time
from pathlib import Path

import openai_server as o

WEB_DIR = Path(__file__).resolve().parent / "web"
WEB_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
             ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon", ".json": "application/json", ".woff2": "font/woff2"}
GIB = 1 << 30
_req = threading.local()        # the request a handler thread is serving: body, path, client (for the archive)


class Archive:
    """Append-only, never-pruned log of every generation request and its reply (see the module docstring)."""

    def __init__(self, root):
        self.root = Path(root).expanduser()
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def _image(self, url):
        m = re.match(r"data:image/([a-zA-Z0-9.+-]+);base64,(.*)", url, re.S)
        if not m:
            return url
        data = base64.b64decode(m.group(2))
        name = f"images/{hashlib.sha256(data).hexdigest()}.{m.group(1).lower().replace('jpeg', 'jpg')}"
        f = self.root / name
        if not f.exists():
            tmp = f.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(f)
        return "archive:" + name

    def _strip(self, v):
        if isinstance(v, dict):
            return {k: self._strip(x) for k, x in v.items()}
        if isinstance(v, list):
            return [self._strip(x) for x in v]
        if isinstance(v, str) and v.startswith("data:image/"):
            return self._image(v)
        return v

    def write(self, rec):
        try:
            if rec.get("request") is not None:
                rec["request"] = self._strip(copy.deepcopy(rec["request"]))
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            path = self.root / (time.strftime("%Y-%m-%d", time.localtime(rec["ts"])) + ".jsonl.gz")
            with self.lock, gzip.open(path, "at", encoding="utf-8") as f:
                f.write(line)
        except Exception as e:      # never fail a request because the archive could not be written
            print(f"[daily] archive write failed: {e!r}", flush=True)


def meminfo():
    out = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


class Supervisor:
    """The engine process and its state machine (see the module doc)."""

    def __init__(self, app, cmd, env, socket_path, idle_s, min_free_gib, prewarm_files, prewarm):
        self.app, self.cmd, self.env, self.socket_path = app, cmd, env, socket_path
        self.idle_s, self.min_free_gib = idle_s, min_free_gib
        self.prewarm_files, self.prewarm_on = prewarm_files, prewarm
        self.cv = threading.Condition()
        self.state, self.since, self.error = "unloaded", time.time(), None
        self.proc, self.last_load_s = None, None
        self.active, self.last_activity = 0, time.time()
        self.prewarm_state = "off" if not prewarm else "idle"
        self._prewarm_stop = threading.Event()
        threading.Thread(target=self._idle_loop, daemon=True, name="idle-unload").start()

    # ---- state
    def _set(self, state, error=None):
        with self.cv:
            self.state, self.since, self.error = state, time.time(), error
            self.cv.notify_all()
        print(f"[daily] engine {state}" + (f": {error}" if error else ""), flush=True)

    def info(self):
        with self.cv:
            idle = None if self.active or self.state != "loaded" else time.time() - self.last_activity
            unload_in = None if idle is None or not self.idle_s else max(0.0, self.idle_s - idle)
            return {"engine": {"state": self.state, "since": self.since, "last_load_s": self.last_load_s,
                               "pid": self.proc.pid if self.proc and self.proc.poll() is None else None, "error": self.error},
                    "idle": {"unload_after_s": self.idle_s, "idle_s": idle, "unload_in_s": unload_in,
                             "prewarm": self.prewarm_state, "min_free_gib": self.min_free_gib},
                    "active": self.active}

    # ---- load / unload
    def load_async(self):
        with self.cv:
            if self.state in ("loaded", "loading"):
                return self.state
            if self.state == "unloading":
                raise o.ApiError(409, "the engine is unloading; try again in a few seconds", "server_error")
            self._check_memory()
            self.state, self.since, self.error = "loading", time.time(), None
            self.cv.notify_all()
        self._prewarm_stop.set()
        threading.Thread(target=self._load, daemon=True, name="engine-load").start()
        return "loading"

    def _check_memory(self):
        avail = meminfo().get("MemAvailable", 0) / GIB
        if self.min_free_gib and avail < self.min_free_gib:
            raise o.ApiError(503, f"not enough free memory to load the model: {avail:.1f} GiB available, "
                                  f"{self.min_free_gib:g} GiB needed (close a game or another model, or lower --min-free-gib)",
                             "server_error")

    def _load(self):
        t0 = time.time()
        print(f"[daily] starting engine: {' '.join(self.cmd)}", flush=True)
        try:
            proc = subprocess.Popen(self.cmd, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    bufsize=1, start_new_session=True)
        except OSError as e:
            return self._set("error", f"engine start failed: {e}")
        self.proc = proc
        ready = threading.Event()

        def pump():
            for line in proc.stdout:
                print(line, end="", flush=True)        # engine log into the front end's (journal)
                if line.startswith("[qwen4-serve] ready on"):
                    m = re.search(r"max_len (\d+)", line)
                    if m:
                        self.app.max_len = int(m.group(1))
                    ready.set()
            proc.wait()
            ready.set()
            self._on_exit(proc)

        threading.Thread(target=pump, daemon=True, name="engine-log").start()
        ready.wait()
        if proc.poll() is not None:
            return       # _on_exit reported it
        self.last_load_s = round(time.time() - t0, 1)
        with self.cv:
            self.last_activity = time.time()
        self._set("loaded")

    def _on_exit(self, proc):
        if proc is not self.proc:
            return
        code = proc.returncode
        with self.cv:
            planned = self.state == "unloading"
        self.proc = None
        if planned:
            self._set("unloaded")
            self._start_prewarm()
        else:
            self._set("error", f"engine exited with code {code} (see the log above); the next request starts it again")

    def unload(self, reason="request"):
        with self.cv:
            if self.state != "loaded" or self.proc is None:
                return self.state
            if self.active:
                raise o.ApiError(409, f"{self.active} request(s) running; not unloading", "server_error")
            self.state, self.since = "unloading", time.time()
            self.cv.notify_all()
            proc = self.proc
        print(f"[daily] unloading the engine ({reason})", flush=True)
        threading.Thread(target=self._stop, args=(proc,), daemon=True, name="engine-stop").start()
        return "unloading"

    def _stop(self, proc):
        try:
            s = socket.socket(socket.AF_UNIX)
            s.settimeout(10)
            s.connect(self.socket_path)
            s.sendall(b'{"shutdown":true}\n')
            s.close()
        except OSError:
            pass
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()

    def shutdown(self):
        """Front end exiting: stop the engine with it."""
        self._prewarm_stop.set()
        proc = self.proc
        if proc is not None and proc.poll() is None:
            with self.cv:
                self.state = "unloading"
            self._stop(proc)

    # ---- requests
    def acquire(self, timeout=600):
        """Called by each generation: start the engine if needed and wait for it; counts the request as active. Returns
        the seconds spent waiting for a load (0 when it was loaded)."""
        t0 = time.time()
        with self.cv:
            self.active += 1
        try:
            while True:
                with self.cv:
                    st = self.state
                    if st == "loaded":
                        return time.time() - t0
                    if st in ("unloaded", "error"):
                        pass
                    elif time.time() - t0 > timeout:
                        raise o.ApiError(503, "timed out waiting for the model to load", "server_error")
                    else:
                        self.cv.wait(1.0)
                        continue
                self.load_async()
        except BaseException:
            self.release()
            raise

    def release(self):
        with self.cv:
            self.active = max(0, self.active - 1)
            self.last_activity = time.time()

    def _idle_loop(self):
        while True:
            time.sleep(5)
            with self.cv:
                due = (self.idle_s and self.state == "loaded" and not self.active
                       and time.time() - self.last_activity >= self.idle_s)
            if due:
                try:
                    self.unload(f"idle {self.idle_s:g} s")
                except o.ApiError:
                    pass

    # ---- page cache
    def _start_prewarm(self):
        if not self.prewarm_on or not self.prewarm_files:
            return
        self._prewarm_stop.clear()
        threading.Thread(target=self._prewarm, daemon=True, name="prewarm").start()

    def _prewarm(self):
        """Read the weight files once (sequential 8 MiB reads, POSIX_FADV_WILLNEED first), so the next load reads RAM."""
        self.prewarm_state = "running"
        t0, n = time.time(), 0
        try:
            for f in self.prewarm_files:
                if self._prewarm_stop.is_set():
                    break
                with open(f, "rb", buffering=0) as fh:
                    try:
                        os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
                    except OSError:
                        pass
                    while not self._prewarm_stop.is_set():
                        b = fh.read(8 << 20)
                        if not b:
                            break
                        n += len(b)
        except OSError as e:
            print(f"[daily] prewarm stopped: {e}", flush=True)
        stopped = self._prewarm_stop.is_set()
        self.prewarm_state = "idle" if stopped else "done"
        print(f"[daily] prewarm {'stopped' if stopped else 'done'}: {n / GIB:.1f} GiB in {time.time() - t0:.1f} s", flush=True)


class SysStats:
    """CPU / memory / GPU numbers for /api/status (GPU from nvidia-smi, cached for 1.5 s)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.prev_cpu, self.gpu, self.gpu_t = None, None, 0.0
        self.smi = shutil.which("nvidia-smi")

    def cpu_pct(self):
        try:
            f = [int(x) for x in open("/proc/stat").readline().split()[1:]]
        except OSError:
            return None
        idle, total = f[3] + f[4], sum(f)
        with self.lock:
            prev, self.prev_cpu = self.prev_cpu, (idle, total)
        if not prev or total == prev[1]:
            return None
        return round(100.0 * (1 - (idle - prev[0]) / (total - prev[1])), 1)

    def gpu_info(self, pid):
        now = time.time()
        with self.lock:
            if now - self.gpu_t < 1.5:
                return self.gpu
        g = None
        if self.smi:
            try:
                r = subprocess.run([self.smi, "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw,clocks.sm",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
                name, util, temp, power, clock = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
                num = lambda x: float(x) if re.fullmatch(r"[\d.]+", x) else None
                g = {"name": name, "util_pct": num(util), "temp_c": num(temp), "power_w": num(power), "clock_mhz": num(clock),
                     "mem_used_gib": None}
                if pid:
                    r = subprocess.run([self.smi, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=3)
                    for line in r.stdout.splitlines():
                        p, mem = [x.strip() for x in line.split(",")]
                        if p == str(pid) and re.fullmatch(r"\d+", mem):
                            g["mem_used_gib"] = round(int(mem) / 1024, 2)
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                g = None
        with self.lock:
            self.gpu, self.gpu_t = g, now
        return g

    @staticmethod
    def cpu_temp():
        best = None
        for z in Path("/sys/class/thermal").glob("thermal_zone*"):
            try:
                t = int((z / "temp").read_text()) / 1000
            except (OSError, ValueError):
                continue
            if 0 < t < 150:
                best = t if best is None else max(best, t)
        return best

    def snapshot(self, pid):
        mi = meminfo()
        g = lambda k: round(mi.get(k, 0) / GIB, 2)
        rss = None
        if pid:
            try:
                for line in open(f"/proc/{pid}/status"):
                    if line.startswith("VmRSS:"):
                        rss = round(int(line.split()[1]) * 1024 / GIB, 2)
            except OSError:
                pass
        try:
            load1 = os.getloadavg()[0]
        except OSError:
            load1 = None
        return {"mem_total_gib": g("MemTotal"), "mem_available_gib": g("MemAvailable"),
                "mem_used_gib": round((mi.get("MemTotal", 0) - mi.get("MemAvailable", 0)) / GIB, 2),
                "page_cache_gib": round((mi.get("Cached", 0) - mi.get("Shmem", 0)) / GIB, 2),
                "swap_used_gib": round((mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / GIB, 2),
                "engine_rss_gib": rss, "cpu_pct": self.cpu_pct(), "load1": load1, "cpu_temp_c": self.cpu_temp(),
                "gpu": self.gpu_info(pid), "soc_power_w": None}


class DailyMixin:
    """Mixed into the front end's App: supervised engine, request log for the monitor."""

    def daily_init(self, sup, key, vision):
        self.sup, self.api_key, self.vision_on = sup, key, vision
        self.recent = collections.deque(maxlen=100)
        self.sys = SysStats()
        self.t_start = time.time()
        self.n_total = self.n_errors = 0
        self.archive = Archive(os.environ.get("SPARK_ARCHIVE_DIR") or "~/.local/share/spark-engine/archive")
        print(f"[daily] archiving requests to {self.archive.root}", flush=True)

    def _archive(self, t0, stream_text, out=None, finish=None, usage=None, timing=None, error=None):
        self.archive.write({
            "ts": t0, "end": time.time(), "path": getattr(_req, "path", None), "client": getattr(_req, "client", None),
            "request": getattr(_req, "body", None),
            "reply": {"reasoning": getattr(stream_text, "reasoning", None), "content": getattr(stream_text, "content", None),
                      "text": self.tok.decode(list(out), skip_special_tokens=False) if out is not None else None},
            "finish": finish, "usage": usage, "timing": timing, "error": error})

    def run(self, ids, max_new, stop_ids, stream_text, on_text=None, alive=None, mm=None):
        t0 = time.time()
        try:
            waited = self.sup.acquire()
        except Exception as e:
            self._archive(t0, stream_text, error=repr(e))
            raise
        t0 = time.time()
        try:
            out, finish, usage, timing = super().run(ids, max_new, stop_ids, stream_text, on_text, alive, mm)
        except Exception as e:
            with self.mlock:
                self.n_total += 1
                self.n_errors += 1
            self._archive(t0, stream_text, error=repr(e))
            raise
        finally:
            self.sup.release()
        timing["load_ms"] = round(waited * 1000, 1)
        pf, dc = timing.get("prefill_ms") or 0.0, timing.get("decode_ms") or 0.0
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        rounds = timing.get("rounds") or 0
        self.recent.append({
            "ts": t0, "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "cached_tokens": cached, "ttft_ms": round((timing.get("queue_ms") or 0.0) + pf + waited * 1000, 1),
            "prefill_ms": round(pf, 1), "decode_ms": round(dc, 1),
            "decode_tok_s": round(max(usage["completion_tokens"] - 1, 0) / (dc / 1000), 1) if dc > 0 else None,
            "prefill_tok_s": round((usage["prompt_tokens"] - cached) / (pf / 1000), 1) if pf > 0 else None,
            "accept_per_round": round((timing.get("accepted_drafts") or 0) / rounds, 2) if rounds else None,
            "images": len(mm or []), "finish": finish, "load_ms": timing["load_ms"]})
        with self.mlock:
            self.n_total += 1
        self._archive(t0, stream_text, out, finish, usage, timing)
        return out, finish, usage, timing

    def status(self):
        i = self.sup.info()
        pid = i["engine"]["pid"]
        stats = self.engine.stats(timeout=0.5) if i["engine"]["state"] == "loaded" else None
        return {"model": self.name, "version": o.VERSION, "server_time": time.time(), "uptime_s": round(time.time() - self.t_start, 1),
                "max_model_len": self.max_len, "vision": self.vision_on, "engine": i["engine"], "idle": i["idle"],
                "requests": {"active": i["active"], "waiting": (stats or {}).get("waiting", 0), "total": self.n_total,
                             "errors": self.n_errors},
                "recent": list(self.recent), "engine_stats": stats, "system": self.sys.snapshot(pid)}


def wrap_handler(H, app):
    """The front end's request handler plus auth, the web UI and the /api routes."""

    class D(H):
        def _authorized(self):
            if not app.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            got = auth[7:].strip() if auth[:7].lower() == "bearer " else self.headers.get("x-api-key", "")
            return bool(got) and hmac.compare_digest(got.encode(), app.api_key.encode())

        def _guard(self, p):
            if p == "/health" or p == "/" or p == "/monitor" or p.startswith("/web/") or p == "/favicon.ico":
                return True
            if self._authorized():
                return True
            self._send(401, {"error": {"message": "missing or wrong API key (Authorization: Bearer <key> or x-api-key)",
                                       "type": "authentication_error", "code": 401}})
            return False

        def _static(self, name):
            f = (WEB_DIR / name).resolve()
            if WEB_DIR.resolve() not in f.parents or not f.is_file() or f.suffix not in WEB_TYPES:
                return self._error(o.ApiError(404, f"/{name} not found", "not_found"))
            data = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", WEB_TYPES[f.suffix])
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            p = self.path.split("?")[0]
            if not self._guard(p):
                return
            if p == "/":
                return self._static("index.html")
            if p == "/monitor":             # the same page, opened on its monitor view
                return self._static("index.html")
            if p == "/favicon.ico":
                return self._static("favicon.svg")
            if p.startswith("/web/"):
                return self._static(p[5:])
            if p == "/health":
                return self._send(200, {"status": "ok", "engine": app.sup.info()["engine"]["state"]})
            if p == "/api/status":
                return self._send(200, app.status())
            return super().do_GET()

        def chat(self, body):
            return self._archived("/v1/chat/completions", body, super().chat)

        def completions(self, body):
            return self._archived("/v1/completions", body, super().completions)

        def _archived(self, path, body, fn):
            _req.body, _req.path, _req.client = body, path, self.client_address[0]
            try:
                return fn(body)
            finally:
                _req.body = _req.path = _req.client = None

        def do_POST(self):
            p = self.path.split("?")[0]
            if not self._guard(p):
                return
            if p in ("/api/load", "/api/unload"):
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
                try:
                    st = app.sup.load_async() if p == "/api/load" else app.sup.unload("POST /api/unload")
                except o.ApiError as e:
                    return self._error(e)
                return self._send(200, {"ok": True, "state": st})
            return super().do_POST()

    return D
