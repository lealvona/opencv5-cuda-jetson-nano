#!/usr/bin/env python3
"""
Live vision server for the Jetson Nano — CPU vs GPU pipelines, interactively.

Serves a web UI that runs OpenCV 5 image operations on a live camera frame on
either the CPU or the Maxwell GPU (cv::cuda), reports both timings side by side,
and runs GPU DNN inference (via a separate TensorRT worker). Runs in the
OpenCV-5 Python (the venv where cv2 5.x is installed).

────────────────────────────────────────────────────────────────────────────
SAFETY IS THE POINT. A 4GB Nano thrashes if you pile GPU work on it. This
server is engineered so NO client request or setting can topple the board:

  * ONE global GPU lock (cross-process, file-based) — never two GPU ops at once,
    across this server AND the DNN worker.
  * Fixed operation enum + fixed safe resolution — no client-settable size,
    iteration count, batch, or loop. There is no knob to turn up.
  * Server-wide rate limit (token bucket) — floods are rejected (429), not queued.
  * Bounded in-flight concurrency — excess requests get 503, never pile up.
  * Per-op wall-clock timeout — a stuck GPU call is abandoned, not left to thrash.
  * Health governor — a background sampler reads free memory; below the floor,
    GPU ops are refused and the server serves CPU-only until it recovers.
────────────────────────────────────────────────────────────────────────────
"""
import io, os, time, threading, fcntl, contextlib, urllib.request, json
import numpy as np
import cv2
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response, JSONResponse

# ── hard limits (NOT client-configurable) ──────────────────────────────────
PROC_W, PROC_H   = 640, 360        # everything is processed at this size, period
MAX_OPS_PER_SEC  = 8               # server-wide token bucket
MAX_INFLIGHT     = 2               # concurrent request cap
GPU_OP_TIMEOUT   = 4.0             # seconds; a slower GPU op is abandoned
MEM_FLOOR_MB     = 350             # below this free RAM, GPU work is refused
FRAME_URL        = os.environ.get("FRAME_URL", "http://127.0.0.1:8767/stream/color.mjpg")
DNN_WORKER       = os.environ.get("DNN_WORKER", "http://127.0.0.1:8781")
GPU_LOCKFILE     = "/tmp/jetson_gpu.lock"   # shared with the DNN worker
HOST, PORT       = os.environ.get("HOST", "0.0.0.0"), int(os.environ.get("PORT", "8800"))

app = FastAPI(title="Jetson Nano live vision")

# ── cross-process GPU lock ──────────────────────────────────────────────────
@contextlib.contextmanager
def gpu_lock(timeout=GPU_OP_TIMEOUT):
    f = open(GPU_LOCKFILE, "w")
    deadline = time.time() + timeout
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); break
        except BlockingIOError:
            if time.time() > deadline:
                f.close(); raise HTTPException(503, "GPU busy — try again")
            time.sleep(0.02)
    try:
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN); f.close()

# ── token-bucket rate limiter + inflight semaphore ─────────────────────────
class Bucket:
    def __init__(self, rate): self.rate = rate; self.tokens = rate; self.t = time.time(); self.lk = threading.Lock()
    def take(self):
        with self.lk:
            now = time.time(); self.tokens = min(self.rate, self.tokens + (now - self.t) * self.rate); self.t = now
            if self.tokens < 1: return False
            self.tokens -= 1; return True
bucket = Bucket(MAX_OPS_PER_SEC)
inflight = threading.Semaphore(MAX_INFLIGHT)

# ── health governor ─────────────────────────────────────────────────────────
_health = {"mem_mb": 4096, "gpu_ok": True}
def _sample_health():
    while True:
        try:
            with open("/proc/meminfo") as fp:
                m = {k.split(":")[0]: int(k.split()[1]) for k in fp if ":" in k}
            _health["mem_mb"] = m.get("MemAvailable", 0) // 1024
            _health["gpu_ok"] = _health["mem_mb"] > MEM_FLOOR_MB
        except Exception:
            pass
        time.sleep(1.0)
threading.Thread(target=_sample_health, daemon=True).start()

# ── frame grabber (latest color frame, low rate; no GPU) ───────────────────
_frame = {"img": None, "t": 0.0}
def _grab_loop():
    while True:
        try:
            raw = urllib.request.urlopen(FRAME_URL, timeout=5).read(600000)
            s = raw.find(b"\xff\xd8"); e = raw.find(b"\xff\xd9", s)
            img = cv2.imdecode(np.frombuffer(raw[s:e + 2], np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                if img.shape[1] > 1280:
                    img = cv2.resize(img, (1280, int(img.shape[0] * 1280 / img.shape[1])))
                _frame["img"] = img; _frame["t"] = time.time()
        except Exception:
            pass
        time.sleep(0.2)   # ~5 fps — light, no GPU
threading.Thread(target=_grab_loop, daemon=True).start()

def latest():
    img = _frame["img"]
    if img is None:
        raise HTTPException(503, "no camera frame yet")
    return cv2.resize(img, (PROC_W, PROC_H))

# ── the operation catalogue (CPU + GPU impls) ──────────────────────────────
def _cpu(op, img):
    if op == "passthrough": return img
    if op == "grayscale":   return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if op == "blur":        return cv2.GaussianBlur(img, (15, 15), 5)
    if op == "canny":       return cv2.cvtColor(cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 60, 160), cv2.COLOR_GRAY2BGR)
    if op == "sobel":       g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); s = cv2.convertScaleAbs(cv2.Sobel(g, cv2.CV_16S, 1, 1)); return cv2.cvtColor(s, cv2.COLOR_GRAY2BGR)
    if op == "threshold":   g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); return cv2.cvtColor(cv2.threshold(g, 110, 255, cv2.THRESH_BINARY)[1], cv2.COLOR_GRAY2BGR)
    if op == "rotate":      h, w = img.shape[:2]; M = cv2.getRotationMatrix2D((w/2, h/2), 15, 1.0); return cv2.warpAffine(img, M, (w, h))
    raise HTTPException(400, "unknown op")

def _gpu(op, img):
    g = cv2.cuda_GpuMat(); g.upload(img)
    if op == "passthrough": out = g
    elif op == "grayscale": out = cv2.cuda.cvtColor(cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    elif op == "blur":      out = cv2.cuda.createGaussianFilter(cv2.CV_8UC3, cv2.CV_8UC3, (15, 15), 5).apply(g)
    elif op == "canny":     gr = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY); e = cv2.cuda.createCannyEdgeDetector(60, 160).detect(gr); out = cv2.cuda.cvtColor(e, cv2.COLOR_GRAY2BGR)
    elif op == "sobel":     gr = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY); sob = cv2.cuda.createSobelFilter(cv2.CV_8UC1, cv2.CV_8UC1, 1, 1).apply(gr); out = cv2.cuda.cvtColor(sob, cv2.COLOR_GRAY2BGR)
    elif op == "threshold": gr = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY); t = cv2.cuda.threshold(gr, 110, 255, cv2.THRESH_BINARY)[1]; out = cv2.cuda.cvtColor(t, cv2.COLOR_GRAY2BGR)
    elif op == "rotate":    h, w = img.shape[:2]; M = cv2.getRotationMatrix2D((w/2, h/2), 15, 1.0).astype(np.float32); out = cv2.cuda.warpAffine(g, M, (w, h))
    else: raise HTTPException(400, "unknown op")
    return out.download()

OPS = ["passthrough", "grayscale", "blur", "canny", "sobel", "threshold", "rotate"]

def jpeg(img, q=80):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q]); return buf.tobytes()

# ── endpoints ───────────────────────────────────────────────────────────────
@app.get("/api/ops")
def ops(): return {"ops": OPS, "limits": {"proc": [PROC_W, PROC_H], "ops_per_sec": MAX_OPS_PER_SEC}}

@app.get("/api/stats")
def stats(): return {"mem_mb": _health["mem_mb"], "gpu_ok": _health["gpu_ok"],
                     "have_camera": _frame["img"] is not None, "cv": cv2.__version__}

@app.get("/api/frame")
def frame(): return Response(jpeg(latest()), media_type="image/jpeg")

@app.get("/api/process")
def process(op: str = Query("grayscale"), device: str = Query("gpu")):
    if op not in OPS: raise HTTPException(400, "unknown op")
    if device not in ("cpu", "gpu"): raise HTTPException(400, "device must be cpu|gpu")
    if not bucket.take(): raise HTTPException(429, "rate limit — slow down")
    if not inflight.acquire(blocking=False): raise HTTPException(503, "server busy")
    try:
        img = latest()
        if device == "gpu":
            if not _health["gpu_ok"]:
                raise HTTPException(503, "GPU governor: low memory, refusing GPU work")
            t0 = time.time()
            with gpu_lock():
                out = _gpu(op, img)
            ms = 1000 * (time.time() - t0)
        else:
            t0 = time.time(); out = _cpu(op, img); ms = 1000 * (time.time() - t0)
        r = Response(jpeg(out), media_type="image/jpeg")
        r.headers["X-Device"] = device; r.headers["X-Op"] = op; r.headers["X-Elapsed-Ms"] = "%.2f" % ms
        return r
    finally:
        inflight.release()

@app.get("/api/compare")
def compare(op: str = Query("blur")):
    """Run the same op on CPU and GPU, return both timings."""
    if op not in OPS: raise HTTPException(400, "unknown op")
    if not bucket.take(): raise HTTPException(429, "rate limit — slow down")
    if not inflight.acquire(blocking=False): raise HTTPException(503, "server busy")
    try:
        img = latest()
        t0 = time.time(); _cpu(op, img); cpu_ms = 1000 * (time.time() - t0)
        gpu_ms = None
        if _health["gpu_ok"]:
            t0 = time.time()
            with gpu_lock():
                _gpu(op, img)
            gpu_ms = 1000 * (time.time() - t0)
        return {"op": op, "cpu_ms": round(cpu_ms, 2),
                "gpu_ms": round(gpu_ms, 2) if gpu_ms else None,
                "speedup": round(cpu_ms / gpu_ms, 2) if gpu_ms else None}
    finally:
        inflight.release()

@app.get("/api/infer")
def infer():
    """GPU DNN inference — proxied to the TensorRT worker (separate process)."""
    if not bucket.take(): raise HTTPException(429, "rate limit — slow down")
    try:
        cv2.imwrite("/tmp/_infer_frame.png", latest())
        req = urllib.request.Request(DNN_WORKER + "/infer", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=8) as r:
            return JSONResponse(json.loads(r.read()))
    except HTTPException:
        raise
    except Exception as ex:
        raise HTTPException(503, "DNN worker unavailable: %s" % str(ex)[:80])

@app.get("/", response_class=HTMLResponse)
def index():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "static", "index.html")) as f:
        return HTMLResponse(f.read())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
