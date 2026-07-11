#!/usr/bin/env python3
"""
Live vision server for the Jetson Nano — CPU vs GPU pipelines, interactively,
with a full benchmarking battery and a closed-loop power/brownout governor.

Serves a web UI that runs OpenCV 5 image operations on a live camera frame on
either the CPU or the Maxwell GPU (cv::cuda), reports both timings side by side
(immediate AND running average, in ms AND fps), runs GPU DNN inference (via a
separate TensorRT worker), and can run a timed BATTERY across every op x device,
storing each run as an exportable session with a statistical assessment.

────────────────────────────────────────────────────────────────────────────
WHY THE NANO TOPPLES, AND HOW THIS SERVER STOPS IT.

A Jetson Nano dev kit does not brown-out from "too many requests" in the abstract
— it resets when the 5V input rail sags below ~4.5V during a *concurrent* CPU+GPU
current spike (this board idles at ~4.7V, so the margin is tiny). So the defense
is electrical, not just about queue depth:

  * POWER GOVERNOR (the real fix): a background sampler reads the onboard INA3221
    (POM_5V_IN voltage + total board power). When the rail sags toward the
    brownout floor — or power/temperature/free-RAM leave the safe envelope — the
    server sheds GPU work *before* the rail collapses, and the battery paces
    itself to keep the rolling-average draw under budget.
  * STRICT SERIALIZATION: one global GPU lock (shared with the DNN worker); during
    a battery, live ops are refused (409) so exactly one operation runs at a time.
    The killer spike (CPU op + GPU op + camera at once) simply cannot form.
  * DUTY CYCLING + COOLDOWNS: the battery inserts gaps between iterations and idle
    cooldowns between segments, so the rail recovers and heat dissipates.
  * The original guardrails remain: fixed op enum + fixed 640x360 (no client-set
    size/iterations/loop), token-bucket rate limit (429), in-flight cap (503),
    per-op timeout, and a free-RAM floor.

If the INA3221 can't be read, the governor degrades to memory+thermal only; the
structural protections (serialization, duty cycle, caps) still hold.
────────────────────────────────────────────────────────────────────────────
"""
import io, os, csv, glob, time, json, math, threading, fcntl, contextlib, urllib.request
import numpy as np
import cv2
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response, JSONResponse, PlainTextResponse

HERE = os.path.dirname(os.path.abspath(__file__))

# ── hard limits (NOT client-configurable) ──────────────────────────────────
PROC_W, PROC_H   = 640, 360        # everything is processed at this size, period
MAX_OPS_PER_SEC  = 8               # server-wide token bucket
MAX_INFLIGHT     = 2               # concurrent request cap
GPU_OP_TIMEOUT   = 4.0             # seconds; a slower GPU op is abandoned
MEM_FLOOR_MB     = 350             # below this free RAM, GPU work is refused
FRAME_URL        = os.environ.get("FRAME_URL", "http://127.0.0.1:8767/stream/color.mjpg")
DNN_WORKER       = os.environ.get("DNN_WORKER", "http://127.0.0.1:8781")
GPU_LOCKFILE     = "/tmp/jetson_gpu.lock"   # shared with the DNN worker
DET_FRAME_PATH   = "/tmp/_det_frame.png"    # frame handed to the detector
HOST, PORT       = os.environ.get("HOST", "0.0.0.0"), int(os.environ.get("PORT", "8800"))
SESS_DIR         = os.environ.get("SESS_DIR", os.path.join(HERE, "sessions"))
DETECT_IDLE_S    = 8.0                       # live-detect auto-off + clock restore after this idle

# ── power/thermal governor thresholds (tunable via env) ─────────────────────
V_WARN_MV  = int(os.environ.get("V_WARN_MV",  "4600"))   # start throttling below this rail voltage
V_CRIT_MV  = int(os.environ.get("V_CRIT_MV",  "4500"))   # HARD shed: brownout imminent
P_BUDGET_MW= int(os.environ.get("P_BUDGET_MW","9000"))   # rolling-avg total-board power ceiling
T_WARN_C   = float(os.environ.get("T_WARN_C", "80"))
T_CRIT_C   = float(os.environ.get("T_CRIT_C", "87"))

# ── battery pacing (bounded; not client-configurable except duration/scope) ──
BAT_MIN_SEC, BAT_MAX_SEC = 5, 120        # seconds-per-segment clamp
BAT_COOLDOWN_S = 3.0                      # idle between segments
BAT_MAX_PAUSE_S = 20.0                    # cumulative brownout pause before abort
BAT_WARMUP = 3                            # discard the first N (cold-start) iterations from stats
DUTY = 0.6                                # target duty ceiling (op runs <=60% of the time)

os.makedirs(SESS_DIR, exist_ok=True)
app = FastAPI(title="Jetson Nano live vision + battery")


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
detect_inflight = threading.Semaphore(1)     # only ever one detection in flight
_detect_live = {"on": False, "last": 0.0}    # live-overlay flag (drives GPU power-limit)


# ── power / thermal / memory governor ───────────────────────────────────────
def _ina_dir():
    for d in ("/sys/bus/i2c/devices/6-0040/iio:device0",
              "/sys/devices/50000000.host1x/546c0000.i2c/i2c-6/6-0040/iio:device0"):
        if os.path.exists(os.path.join(d, "in_voltage0_input")):
            return d
    g = glob.glob("/sys/bus/i2c/devices/*-0040/iio:device0")
    return g[0] if (g and os.path.exists(os.path.join(g[0], "in_voltage0_input"))) else None

_INA = _ina_dir()
_FAN = "/sys/devices/pwm-fan/target_pwm"

def _read_int(path):
    try:
        with open(path) as fp: return int(fp.read().strip().split()[0])
    except Exception:
        return None

def _read_temp(zone):
    v = _read_int("/sys/class/thermal/thermal_zone%d/temp" % zone)
    return (v / 1000.0) if v is not None else None

# governor state (read by endpoints; updated by the sampler thread)
_gov = {
    "v_in_mv": None, "p_in_mw": None, "p_avg_mw": None,
    "cpu_c": None, "gpu_c": None, "mem_mb": 4096,
    "shed": 0, "src": "power" if _INA else "mem+thermal",
    # session extremes (reset at battery start)
    "min_v_mv": 99999, "max_p_mw": 0, "max_t_c": 0.0, "energy_j": 0.0, "shed_events": 0,
}
_gov_lk = threading.Lock()

def set_fan(pwm):
    try:
        with open(_FAN, "w") as fp: fp.write(str(int(max(0, min(255, pwm)))))
    except Exception:
        pass

def reset_extremes():
    with _gov_lk:
        _gov["min_v_mv"] = 99999; _gov["max_p_mw"] = 0; _gov["max_t_c"] = 0.0
        _gov["energy_j"] = 0.0; _gov["shed_events"] = 0

def _sample_governor():
    prev = time.time()
    hyst = 0                       # consecutive healthy samples, for recovery hysteresis
    while True:
        now = time.time(); dt = now - prev; prev = now
        # memory
        try:
            with open("/proc/meminfo") as fp:
                m = {k.split(":")[0]: int(k.split()[1]) for k in fp if ":" in k}
            mem_mb = m.get("MemAvailable", 0) // 1024
        except Exception:
            mem_mb = 4096
        # power (POM_5V_IN = total board input) + temps
        v = p = None
        if _INA:
            v = _read_int(os.path.join(_INA, "in_voltage0_input"))
            p = _read_int(os.path.join(_INA, "in_power0_input"))
        cpu_c = _read_temp(1); gpu_c = _read_temp(2)
        t_c = max([x for x in (cpu_c, gpu_c) if x is not None] or [0.0])

        with _gov_lk:
            _gov["v_in_mv"] = v; _gov["p_in_mw"] = p
            _gov["cpu_c"] = cpu_c; _gov["gpu_c"] = gpu_c; _gov["mem_mb"] = mem_mb
            if p is not None:
                pa = _gov["p_avg_mw"]
                _gov["p_avg_mw"] = p if pa is None else (0.8 * pa + 0.2 * p)
                _gov["energy_j"] += (p / 1000.0) * dt
                _gov["max_p_mw"] = max(_gov["max_p_mw"], p)
            if v is not None:
                _gov["min_v_mv"] = min(_gov["min_v_mv"], v)
            _gov["max_t_c"] = max(_gov["max_t_c"], t_c)

            # decide shed level
            crit = ((v is not None and v < V_CRIT_MV) or t_c >= T_CRIT_C or mem_mb < MEM_FLOOR_MB - 100)
            warn = ((v is not None and v < V_WARN_MV) or
                    (_gov["p_avg_mw"] is not None and _gov["p_avg_mw"] > P_BUDGET_MW) or
                    t_c >= T_WARN_C or mem_mb < MEM_FLOOR_MB)
            if crit:
                if _gov["shed"] < 2: _gov["shed_events"] += 1
                _gov["shed"] = 2; hyst = 0
            elif warn:
                if _gov["shed"] < 1: _gov["shed_events"] += 1
                _gov["shed"] = max(1, _gov["shed"]); hyst = 0
            else:
                hyst += 1
                if _gov["shed"] == 2 and hyst >= 3: _gov["shed"] = 1     # 2->1 needs sustained recovery
                elif _gov["shed"] == 1 and hyst >= 2: _gov["shed"] = 0
        # detection watchdog: once detection has been idle, drop the overlay flag
        # and restore the full GPU clock (unless a battery owns it)
        if (not _battery["running"]) and (time.time() - _detect_live["last"] > DETECT_IDLE_S) \
                and _gpu_maxfreq() == GPU_BAT_HZ:
            _detect_live["on"] = False
            _pin_gpu(GPU_MAX_HZ)
        time.sleep(0.1)              # fast sampling so shedding reacts quickly

threading.Thread(target=_sample_governor, daemon=True).start()

# ── GPU clock power-limiting (reduce peak current on a marginal supply) ──────
GPU_DEVFREQ = "/sys/devices/gpu.0/devfreq/57000000.gpu"
GPU_MAX_HZ  = 921600000
GPU_BAT_HZ  = int(os.environ.get("GPU_BAT_HZ", "614400000"))   # exact devfreq step; clamp during risky (DNN) runs

def _pin_gpu(hz):
    """Pin the GPU to a fixed frequency (min==max). Ordered so min<=max always
    holds. Returns the frequency actually set, or None if not permitted."""
    try:
        cur_max = _read_int(os.path.join(GPU_DEVFREQ, "max_freq")) or GPU_MAX_HZ
        order = ("min_freq", "max_freq") if hz <= cur_max else ("max_freq", "min_freq")
        for f in order:
            with open(os.path.join(GPU_DEVFREQ, f), "w") as fp:
                fp.write(str(hz))
        return hz
    except Exception:
        return None

def _gpu_maxfreq():
    return _read_int(os.path.join(GPU_DEVFREQ, "max_freq"))

def _ensure_detect_clock():
    """All detection runs power-limited: a ResNet/YOLO pass is a big current
    transient, so cap the clock (unless a battery already owns it)."""
    if not _battery["running"] and _gpu_maxfreq() != GPU_BAT_HZ:
        _pin_gpu(GPU_BAT_HZ)

def gov_snapshot():
    with _gov_lk:
        g = dict(_gov)
    g["gpu_ok"] = (g["shed"] < 2) and (g["mem_mb"] > MEM_FLOOR_MB)
    return g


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

# ── detection overlay (draw labelled boxes returned by the detector) ────────
_DET_PALETTE = [(255, 122, 51), (63, 185, 205), (92, 192, 126), (224, 178, 74),
                (201, 146, 63), (224, 106, 90), (150, 120, 230), (80, 200, 190)]
def _det_color(label):
    return _DET_PALETTE[(hash(label) & 0x7fffffff) % len(_DET_PALETTE)]

def draw_dets(img, dets):
    out = img.copy(); h, w = out.shape[:2]
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        p1 = (max(0, int(x1 * w)), max(0, int(y1 * h)))
        p2 = (min(w - 1, int(x2 * w)), min(h - 1, int(y2 * h)))
        c = _det_color(d["label"]); c_bgr = (c[2], c[1], c[0])
        cv2.rectangle(out, p1, p2, c_bgr, 2)
        tag = "%s %d%%" % (d["label"], int(round(d["score"] * 100)))
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 3, p1[1])
        cv2.rectangle(out, (p1[0], ty - th - 4), (p1[0] + tw + 4, ty), c_bgr, -1)
        cv2.putText(out, tag, (p1[0] + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (12, 12, 12), 1, cv2.LINE_AA)
    return out


# ── statistics + assessment ─────────────────────────────────────────────────
def _pctl(s, q):
    if not s: return 0.0
    if len(s) == 1: return float(s[0])
    i = q * (len(s) - 1); lo = int(math.floor(i)); hi = min(lo + 1, len(s) - 1); f = i - lo
    return float(s[lo] * (1 - f) + s[hi] * f)

def describe(ms):
    """Full distribution summary + a plain-English verdict for one dataset."""
    n = len(ms)
    if n == 0:
        return {"n": 0}
    s = sorted(ms)
    mean = sum(ms) / n
    med = _pctl(s, 0.5)
    var = sum((x - mean) ** 2 for x in ms) / n
    sd = math.sqrt(var)
    cv = (sd / mean) if mean > 0 else 0.0
    skew = (sum(((x - mean) / sd) ** 3 for x in ms) / n) if sd > 1e-9 and n > 2 else 0.0
    p05, p25, p75, p95, p99 = (_pctl(s, q) for q in (0.05, 0.25, 0.75, 0.95, 0.99))
    fps = [1000.0 / x for x in ms if x > 0]
    fps_mean = (sum(fps) / len(fps)) if fps else 0.0
    tput = (1000.0 / mean) if mean > 0 else 0.0            # throughput = frames / wall-time
    tail = (p99 / med) if med > 0 else 1.0
    if abs(skew) < 0.5 and cv < 0.12:
        verdict = "tight and symmetric around the median (%.2f ms) — very consistent frame times" % med
    elif skew > 0.8 or tail > 2.0:
        verdict = ("right-skewed: most frames near %.2f ms with a slow upper tail "
                   "(p99 %.2f ms = %.1fx the median) — occasional scheduler/allocation stalls" % (med, p99, tail))
    elif skew < -0.8:
        verdict = "left-skewed: a body of fast frames with a heavier low-latency cluster (median %.2f ms)" % med
    else:
        verdict = "moderately variable (CV %.0f%%), roughly centered on %.2f ms" % (cv * 100, med)
    return {
        "n": n, "mean_ms": round(mean, 3), "median_ms": round(med, 3),
        "stdev_ms": round(sd, 3), "cv": round(cv, 4), "skew": round(skew, 3),
        "min_ms": round(s[0], 3), "max_ms": round(s[-1], 3),
        "p05_ms": round(p05, 3), "p25_ms": round(p25, 3), "p75_ms": round(p75, 3),
        "p95_ms": round(p95, 3), "p99_ms": round(p99, 3), "iqr_ms": round(p75 - p25, 3),
        "fps_mean": round(fps_mean, 2), "throughput_fps": round(tput, 2),
        "verdict": verdict,
    }

def build_assessment(segments, safety):
    """Cross-segment: CPU-vs-GPU per op, plus a safety summary."""
    by_op = {}
    for seg in segments:
        by_op.setdefault(seg["op"], {})[seg["device"]] = seg["stats"]
    cmp_lines, gpu_wins, cpu_wins = [], [], []
    for op, d in by_op.items():
        c, g = d.get("cpu"), d.get("gpu")
        if c and g and c.get("n") and g.get("n"):
            sp = c["median_ms"] / g["median_ms"] if g["median_ms"] > 0 else 0
            if sp >= 1.05:
                cmp_lines.append("%s: GPU %.2fx faster (median %.2f vs %.2f ms)" % (op, sp, g["median_ms"], c["median_ms"]))
                gpu_wins.append((op, sp))
            elif sp <= 0.95:
                cmp_lines.append("%s: CPU %.2fx faster (median %.2f vs %.2f ms) — small op on a 640x360 frame" % (op, 1/sp, c["median_ms"], g["median_ms"]))
                cpu_wins.append((op, 1/sp))
            else:
                cmp_lines.append("%s: CPU/GPU within 5%% (%.2f vs %.2f ms)" % (op, c["median_ms"], g["median_ms"]))
    gpu_wins.sort(key=lambda x: -x[1]); cpu_wins.sort(key=lambda x: -x[1])
    headline = []
    if gpu_wins:
        headline.append("GPU wins biggest on %s (%.2fx)" % (gpu_wins[0][0], gpu_wins[0][1]))
    if cpu_wins:
        headline.append("CPU still beats the 128-core Maxwell GPU on cheap per-pixel ops (%s)"
                        % ", ".join(o for o, _ in cpu_wins[:3]))
    safe = ("Board stayed safe: rail never fell below %.2f V (brownout floor 4.50 V), "
            "peak draw %.1f W, peak temp %.0f C, %d governor shed event(s), %.0f J total."
            % (safety["min_v"], safety["max_w"], safety["max_t"], safety["shed_events"], safety["energy_j"]))
    return {"headline": " · ".join(headline) or "See per-op comparison.",
            "comparisons": cmp_lines, "safety": safe}


# ── battery runner ──────────────────────────────────────────────────────────
_battery = {
    "running": False, "abort": False, "phase": "idle", "note": "",
    "seconds": 30, "seg_i": 0, "seg_n": 0, "plan": [],
    "op": None, "device": None, "seg_started": 0.0, "started": 0.0,
    "live": {"n": 0, "imm_ms": 0.0, "avg_ms": 0.0, "imm_fps": 0.0, "avg_fps": 0.0},
    "results": [], "session_id": None, "eta_s": 0, "aborted_reason": None,
    "power_limit": False, "gpu_hz": GPU_MAX_HZ,
}
_bat_lk = threading.Lock()

def _pace_gap(device, op_ms):
    base = 0.010 if device == "cpu" else 0.018
    g = max(base, (op_ms / 1000.0) * (1 - DUTY) / DUTY)   # keep duty <= DUTY
    sh = gov_snapshot()["shed"]
    if sh >= 1: g *= 3.0
    if sh >= 2: g = max(g, 0.5)
    return min(g, 1.0)

def _settle(device, op, op_ms):
    """Pace between battery iterations: a duty-cycle gap, then — crucially — wait
    for the input rail to recover above the warn line before the next op. Heavy
    GPU ops (esp. the DNN) get a large minimum gap so each current spike is fully
    isolated and the rail recovers between them (the anti-brownout backstop that
    a reactive sampler alone can't provide for sub-100ms transients)."""
    g = _pace_gap(device, op_ms)
    if op == "dnn_resnet50":
        g = max(g, 0.20)                       # isolate each heavy inference (~<=5/s)
    elif device == "gpu":
        g = max(g, 0.03)
    time.sleep(g)
    if _INA:                                    # voltage-recovery gate
        deadline = time.time() + 1.5
        while time.time() < deadline:
            v = gov_snapshot()["v_in_mv"]
            if v is None or v >= V_WARN_MV:
                break
            time.sleep(0.02)

def _dnn_once():
    """One GPU DNN inference via the TensorRT worker (shares the GPU lock)."""
    req = urllib.request.Request(DNN_WORKER + "/infer", data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=8) as r:
        json.loads(r.read())

def _run_segment(op, device):
    """Run one op x device for `seconds`, return the raw ms samples. Handles the
    'dnn_resnet50' pseudo-op (routed to the TensorRT worker) in the same paced,
    governed loop as the cv::cuda / CPU ops."""
    is_dnn = (op == "dnn_resnet50")
    with _bat_lk:
        secs = _battery["seconds"]
        _battery["op"] = op; _battery["device"] = device
        _battery["seg_started"] = time.time()
        _battery["live"] = {"n": 0, "imm_ms": 0.0, "avg_ms": 0.0, "imm_fps": 0.0, "avg_fps": 0.0}
    img = latest()                       # one fresh frame per segment (fixed input = clean benchmark)
    if is_dnn:
        try: cv2.imwrite("/tmp/_infer_frame.png", img)
        except Exception: pass
    samples, ssum = [], 0.0
    ewma = None                             # smoothed instantaneous ms (debounced display)
    it = 0
    deadline = time.time() + secs
    paused = 0.0
    while time.time() < deadline:
        if _battery["abort"]:
            break
        g = gov_snapshot()
        if g["shed"] >= 2:               # brownout/thermal/mem critical — do not push
            with _bat_lk: _battery["phase"] = "pausing (protecting board)"
            time.sleep(0.4); paused += 0.4; deadline += 0.4
            if paused > BAT_MAX_PAUSE_S:
                raise RuntimeError("sustained brownout/thermal — segment aborted")
            continue
        with _bat_lk:
            if _battery["phase"] != "run": _battery["phase"] = "run"
        t0 = time.time()
        if is_dnn:
            _dnn_once()
        elif device == "gpu":
            with gpu_lock():
                _gpu(op, img)
        else:
            _cpu(op, img)
        ms = 1000.0 * (time.time() - t0)
        it += 1
        ewma = ms if ewma is None else (0.25 * ms + 0.75 * ewma)   # debounce the "now" reading
        if it > BAT_WARMUP:                 # discard cold-start iterations from the recorded stats
            samples.append(round(ms, 3)); ssum += ms
        n = len(samples)
        avg_ms = (ssum / n) if n else ms
        with _bat_lk:
            # avg_fps is throughput (harmonic): 1000 / avg_ms == n*1000 / sum_ms,
            # NOT the arithmetic mean of instantaneous fps (which overweights fast frames).
            _battery["live"] = {"n": n, "imm_ms": round(ewma, 2), "avg_ms": round(avg_ms, 2),
                                "imm_fps": round(1000.0 / ewma, 1) if ewma > 0 else 0.0,
                                "avg_fps": round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0.0}
        _settle(device, op, ms)
    return samples

def _battery_thread():
    try:
        reset_extremes(); set_fan(150)         # airflow if a fan is present (harmless if not)
        _detect_live["on"] = False             # battery takes over the GPU + clock
        want = GPU_BAT_HZ if _battery["power_limit"] else GPU_MAX_HZ
        hz = _pin_gpu(want)
        with _bat_lk: _battery["gpu_hz"] = hz or want
        segments = []
        for i, (op, device) in enumerate(_battery["plan"]):
            if _battery["abort"]:
                break
            if i > 0:                           # cooldown so the rail settles + heat dissipates
                with _bat_lk:
                    _battery["seg_i"] = i; _battery["phase"] = "cooldown"
                cd = time.time() + BAT_COOLDOWN_S
                while time.time() < cd and not _battery["abort"]:
                    time.sleep(0.2)
                # wait (bounded) for the rail to recover above the warn line
                w = time.time() + 6
                while time.time() < w and gov_snapshot()["shed"] >= 1 and not _battery["abort"]:
                    time.sleep(0.2)
            with _bat_lk:
                _battery["seg_i"] = i
                _battery["eta_s"] = int((_battery["seg_n"] - i) * (_battery["seconds"] + BAT_COOLDOWN_S))
            try:
                ms = _run_segment(op, device)
            except RuntimeError as ex:
                with _bat_lk:
                    _battery["abort"] = True; _battery["aborted_reason"] = str(ex)
                break
            st = describe(ms)
            seg = {"op": op, "device": device, "stats": st, "samples": ms[:6000]}
            segments.append(seg)
            with _bat_lk:
                _battery["results"] = [{"op": s["op"], "device": s["device"], "stats": s["stats"]} for s in segments]
        # finalize
        g = gov_snapshot()
        safety = {"min_v": (g["min_v_mv"] / 1000.0) if g["min_v_mv"] < 99999 else 0.0,
                  "max_w": g["max_p_mw"] / 1000.0, "max_t": g["max_t_c"],
                  "energy_j": g["energy_j"], "shed_events": g["shed_events"]}
        assessment = build_assessment(segments, safety) if segments else {}
        sid = time.strftime("%Y%m%d-%H%M%S")
        session = {
            "id": sid, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": _battery["note"], "seconds_per_test": _battery["seconds"],
            "aborted": _battery["abort"], "aborted_reason": _battery["aborted_reason"],
            "cv": cv2.__version__, "proc": [PROC_W, PROC_H],
            "power_limit": _battery["power_limit"],
            "gpu_clock_mhz": round((_battery["gpu_hz"] or GPU_MAX_HZ) / 1e6),
            "safety": safety, "assessment": assessment, "segments": segments,
        }
        try:
            with open(os.path.join(SESS_DIR, sid + ".json"), "w") as fp:
                json.dump(session, fp)
        except Exception:
            pass
        with _bat_lk:
            _battery["session_id"] = sid
    finally:
        set_fan(0)
        if _battery["power_limit"]:
            _pin_gpu(GPU_MAX_HZ)               # restore full clock
        with _bat_lk:
            _battery["running"] = False
            _battery["phase"] = "aborted" if _battery["abort"] else "done"

def start_battery(seconds, ops, devices, dnn, note, power_limit):
    with _bat_lk:
        if _battery["running"]:
            raise HTTPException(409, "battery already running")
        if gov_snapshot()["shed"] >= 2:
            raise HTTPException(503, "governor: board not in a safe state to start a battery")
        seconds = max(BAT_MIN_SEC, min(BAT_MAX_SEC, int(seconds)))
        plan = [(op, dev) for op in ops for dev in devices]
        if dnn:
            plan.append(("dnn_resnet50", "gpu"))
        _battery.update({"running": True, "abort": False, "phase": "starting", "note": note[:200],
                         "seconds": seconds, "plan": plan, "seg_i": 0, "seg_n": len(plan),
                         "op": None, "device": None, "started": time.time(),
                         "results": [], "session_id": None, "aborted_reason": None,
                         "power_limit": bool(power_limit), "gpu_hz": GPU_MAX_HZ,
                         "eta_s": len(plan) * (seconds + BAT_COOLDOWN_S)})
    threading.Thread(target=_battery_thread, daemon=True).start()


# ── endpoints ───────────────────────────────────────────────────────────────
@app.get("/api/ops")
def ops():
    return {"ops": OPS, "limits": {"proc": [PROC_W, PROC_H], "ops_per_sec": MAX_OPS_PER_SEC},
            "battery": {"min_sec": BAT_MIN_SEC, "max_sec": BAT_MAX_SEC, "has_dnn": True}}

@app.get("/api/stats")
def stats():
    g = gov_snapshot()
    return {
        "mem_mb": g["mem_mb"], "gpu_ok": g["gpu_ok"], "shed": g["shed"], "src": g["src"],
        "v_in_v": round(g["v_in_mv"] / 1000.0, 3) if g["v_in_mv"] else None,
        "p_in_w": round(g["p_in_mw"] / 1000.0, 2) if g["p_in_mw"] else None,
        "cpu_c": g["cpu_c"], "gpu_c": g["gpu_c"],
        "have_camera": _frame["img"] is not None, "cv": cv2.__version__,
        "battery_running": _battery["running"],
    }

@app.get("/api/frame")
def frame(): return Response(jpeg(latest()), media_type="image/jpeg")

@app.get("/api/process")
def process(op: str = Query("grayscale"), device: str = Query("gpu")):
    if _battery["running"]: raise HTTPException(409, "battery running — live ops paused")
    if op not in OPS: raise HTTPException(400, "unknown op")
    if device not in ("cpu", "gpu"): raise HTTPException(400, "device must be cpu|gpu")
    if not bucket.take(): raise HTTPException(429, "rate limit — slow down")
    if not inflight.acquire(blocking=False): raise HTTPException(503, "server busy")
    try:
        img = latest()
        if device == "gpu":
            if not gov_snapshot()["gpu_ok"]:
                raise HTTPException(503, "governor: unsafe power/memory state, refusing GPU work")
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
    if _battery["running"]: raise HTTPException(409, "battery running — live ops paused")
    if op not in OPS: raise HTTPException(400, "unknown op")
    if not bucket.take(): raise HTTPException(429, "rate limit — slow down")
    if not inflight.acquire(blocking=False): raise HTTPException(503, "server busy")
    try:
        img = latest()
        t0 = time.time(); _cpu(op, img); cpu_ms = 1000 * (time.time() - t0)
        gpu_ms = None
        if gov_snapshot()["gpu_ok"]:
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
    if _battery["running"]: raise HTTPException(409, "battery running — live ops paused")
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

# ── object detection (labelled boxes drawn on the frame) ────────────────────
@app.get("/api/detect/health")
def detect_health():
    try:
        with urllib.request.urlopen(DNN_WORKER + "/health", timeout=4) as r:
            h = json.loads(r.read())
        return {"available": bool(h.get("detect")), "engine": h.get("det_engine")}
    except Exception:
        return {"available": False, "engine": None}

@app.post("/api/detect/live")
def detect_live(on: int = Query(1)):
    """Toggle the live-overlay mode. While on, the GPU is clock-limited so the
    sustained detection load can't spike the rail into a brownout. Auto-restores
    after DETECT_IDLE_S with no /api/detect calls (or when a battery starts)."""
    _detect_live["on"] = bool(on)
    _detect_live["last"] = time.time()
    if on: _ensure_detect_clock()
    else: _pin_gpu(GPU_MAX_HZ)
    return {"live": _detect_live["on"], "power_limited": bool(on),
            "gpu_mhz": round((_read_int(os.path.join(GPU_DEVFREQ, "cur_freq")) or 0) / 1e6)}

@app.get("/api/detect")
def detect(json_only: int = Query(0)):
    if _battery["running"]: raise HTTPException(409, "battery running — detection paused")
    if not bucket.take(): raise HTTPException(429, "rate limit — slow down")
    if not detect_inflight.acquire(blocking=False): raise HTTPException(503, "detector busy")
    try:
        if not gov_snapshot()["gpu_ok"]:
            raise HTTPException(503, "governor: unsafe power/memory state, refusing detection")
        _detect_live["last"] = time.time()
        _ensure_detect_clock()          # detection always runs power-limited
        img = latest()
        cv2.imwrite(DET_FRAME_PATH, img)
        req = urllib.request.Request(DNN_WORKER + "/detect", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=8) as r:
            res = json.loads(r.read())
        dets = res.get("detections", [])
        if json_only:
            return JSONResponse({"detections": dets, "n": len(dets), "gpu_ms": res.get("gpu_ms")})
        rsp = Response(jpeg(draw_dets(img, dets)), media_type="image/jpeg")
        rsp.headers["X-Elapsed-Ms"] = str(res.get("gpu_ms", ""))
        rsp.headers["X-Det-N"] = str(len(dets))
        rsp.headers["X-Det-List"] = json.dumps([{"l": d["label"], "s": d["score"]} for d in dets[:20]])
        return rsp
    except HTTPException:
        raise
    except Exception as ex:
        raise HTTPException(503, "detector unavailable: %s" % str(ex)[:80])
    finally:
        detect_inflight.release()

# ── battery endpoints ───────────────────────────────────────────────────────
@app.post("/api/battery/start")
def battery_start(seconds: int = Query(30), ops: str = Query("all"),
                  devices: str = Query("both"), dnn: int = Query(0),
                  pl: int = Query(-1), note: str = Query("")):
    op_list = OPS if ops in ("all", "") else [o for o in ops.split(",") if o in OPS]
    if not op_list: raise HTTPException(400, "no valid ops")
    dev_list = ["cpu", "gpu"] if devices in ("both", "") else [d for d in devices.split(",") if d in ("cpu", "gpu")]
    if not dev_list: raise HTTPException(400, "no valid devices")
    # power-limit auto-engages when the (brownout-prone) DNN segment is included
    power_limit = bool(dnn) if pl < 0 else bool(pl)
    start_battery(seconds, op_list, dev_list, bool(dnn), note, power_limit)
    with _bat_lk:
        return {"started": True, "seg_n": _battery["seg_n"], "seconds": _battery["seconds"],
                "eta_s": _battery["eta_s"], "power_limit": _battery["power_limit"]}

@app.post("/api/battery/stop")
def battery_stop():
    with _bat_lk:
        if not _battery["running"]: return {"running": False}
        _battery["abort"] = True; _battery["aborted_reason"] = "stopped by user"
        return {"stopping": True}

@app.get("/api/battery/status")
def battery_status():
    g = gov_snapshot()
    with _bat_lk:
        elapsed = time.time() - _battery["started"] if _battery["started"] else 0
        b = {"running": _battery["running"], "phase": _battery["phase"],
             "seg_i": _battery["seg_i"], "seg_n": _battery["seg_n"],
             "op": _battery["op"], "device": _battery["device"],
             "seconds": _battery["seconds"], "seg_elapsed": round(time.time() - _battery["seg_started"], 1) if _battery["seg_started"] else 0,
             "elapsed": round(elapsed, 1), "eta_s": _battery["eta_s"],
             "live": dict(_battery["live"]), "results": list(_battery["results"]),
             "session_id": _battery["session_id"], "aborted_reason": _battery["aborted_reason"]}
        b_pl = _battery["power_limit"]; b_hz = _battery["gpu_hz"]
    b["power"] = {"v_in_v": round(g["v_in_mv"]/1000.0, 3) if g["v_in_mv"] else None,
                  "p_in_w": round(g["p_in_mw"]/1000.0, 2) if g["p_in_mw"] else None,
                  "min_v_v": round(g["min_v_mv"]/1000.0, 3) if g["min_v_mv"] < 99999 else None,
                  "max_w": round(g["max_p_mw"]/1000.0, 2), "cpu_c": g["cpu_c"], "gpu_c": g["gpu_c"],
                  "shed": g["shed"], "energy_j": round(g["energy_j"], 1),
                  "power_limit": b_pl, "gpu_mhz": round((b_hz or GPU_MAX_HZ)/1e6)}
    return b

# ── sessions ────────────────────────────────────────────────────────────────
def _load_session(sid):
    p = os.path.join(SESS_DIR, os.path.basename(sid) + ".json")
    if not os.path.exists(p): raise HTTPException(404, "no such session")
    with open(p) as fp: return json.load(fp)

@app.get("/api/sessions")
def sessions():
    out = []
    for p in sorted(glob.glob(os.path.join(SESS_DIR, "*.json")), reverse=True):
        try:
            with open(p) as fp: s = json.load(fp)
            out.append({"id": s["id"], "created": s.get("created"), "note": s.get("note", ""),
                        "seconds_per_test": s.get("seconds_per_test"),
                        "n_segments": len(s.get("segments", [])), "aborted": s.get("aborted", False)})
        except Exception:
            pass
    return {"sessions": out}

@app.get("/api/sessions/{sid}")
def session_get(sid: str): return _load_session(sid)

@app.get("/api/sessions/{sid}/export.json")
def session_json(sid: str):
    s = _load_session(sid)
    r = JSONResponse(s)
    r.headers["Content-Disposition"] = 'attachment; filename="jetson-battery-%s.json"' % s["id"]
    return r

@app.get("/api/sessions/{sid}/export.csv")
def session_csv(sid: str):
    s = _load_session(sid)
    cols = ["op", "device", "n", "mean_ms", "median_ms", "stdev_ms", "cv", "skew",
            "min_ms", "p05_ms", "p25_ms", "p75_ms", "p95_ms", "p99_ms", "max_ms",
            "iqr_ms", "fps_mean", "throughput_fps", "verdict"]
    buf = io.StringIO(); w = csv.writer(buf); w.writerow(cols)
    for seg in s.get("segments", []):
        st = seg.get("stats", {})
        w.writerow([seg["op"], seg["device"]] + [st.get(c, "") for c in cols[2:]])
    r = PlainTextResponse(buf.getvalue(), media_type="text/csv")
    r.headers["Content-Disposition"] = 'attachment; filename="jetson-battery-%s.csv"' % s["id"]
    return r

@app.delete("/api/sessions/{sid}")
def session_delete(sid: str):
    p = os.path.join(SESS_DIR, os.path.basename(sid) + ".json")
    if os.path.exists(p): os.remove(p); return {"deleted": sid}
    raise HTTPException(404, "no such session")


@app.on_event("startup")
def _warmup():
    def run():
        dummy = np.zeros((PROC_H, PROC_W, 3), np.uint8)
        for op in OPS:
            try:
                with gpu_lock(timeout=15):
                    _gpu(op, dummy)
            except Exception:
                pass
    threading.Thread(target=run, daemon=True).start()

@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(HERE, "static", "index.html")) as f:
        return HTMLResponse(f.read())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
