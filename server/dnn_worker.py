#!/usr/bin/env python3
"""
TensorRT DNN worker for the live server (Jetson Nano, CUDA 10.2).

Runs under system python3.6 (where the JetPack tensorrt + pycuda bindings live).
Loads a serialized engine ONCE, then answers POST /infer by classifying the
frame the main server dropped at /tmp/_infer_frame.png.

Shares ONE cross-process GPU lock (/tmp/jetson_gpu.lock) with the main server,
so a DNN inference and a cv::cuda op can never hit the GPU at the same time —
the single most important guardrail against thrashing the board.

  python3 dnn_worker.py <engine.trt> [--port 8781] [--labels imagenet_classes.txt]
"""
import os, sys, json, time, argparse, fcntl, contextlib, urllib.request
import numpy as np
from http.server import BaseHTTPRequestHandler, HTTPServer

# NOTE: single-threaded on purpose. pycuda binds the CUDA context to the thread
# that created it (the main thread at import). Serving inference from worker
# threads would run it on no/other context and return garbage. GPU work is
# serialized by the cross-process lock anyway, so threading buys nothing here.

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gpu-dnn"))
from trt_infer import TRTInfer, preprocess  # noqa: E402
import cv2  # noqa: E402

GPU_LOCKFILE = "/tmp/jetson_gpu.lock"
FRAME_PATH = "/tmp/_infer_frame.png"


@contextlib.contextmanager
def gpu_lock(timeout=5.0):
    f = open(GPU_LOCKFILE, "w")
    deadline = time.time() + timeout
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); break
        except BlockingIOError:
            if time.time() > deadline:
                f.close(); raise TimeoutError("GPU busy")
            time.sleep(0.02)
    try:
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN); f.close()


def load_labels(path):
    for p in (path, "imagenet_classes.txt"):
        if p and os.path.exists(p):
            return open(p).read().splitlines()
    try:
        return urllib.request.urlopen(
            "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt",
            timeout=6).read().decode().splitlines()
    except Exception:
        return None


ENGINE = None
LABELS = None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"ok": True, "engine": os.path.basename(ENGINE_PATH)})
        else:
            self._json(404, {"error": "POST /infer"})

    def do_POST(self):
        if self.path != "/infer":
            return self._json(404, {"error": "POST /infer"})
        try:
            img = cv2.imread(FRAME_PATH)
            if img is None:
                return self._json(503, {"error": "no frame"})
            x = preprocess(img)
            t0 = time.time()
            with gpu_lock():
                out = ENGINE.infer(x)[0].ravel()
            ms = 1000 * (time.time() - t0)
            top = out.argsort()[-5:][::-1]
            top5 = [{"label": (LABELS[i] if LABELS else str(int(i))), "score": round(float(out[i]), 4)}
                    for i in top]
            self._json(200, {"top5": top5, "gpu_ms": round(ms, 2), "fps": round(1000.0 / ms, 1)})
        except TimeoutError:
            self._json(503, {"error": "GPU busy"})
        except Exception as ex:
            self._json(500, {"error": str(ex)[:120]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("--port", type=int, default=8781)
    ap.add_argument("--labels", default=None)
    args = ap.parse_args()
    ENGINE_PATH = args.engine
    ENGINE = TRTInfer(args.engine)
    LABELS = load_labels(args.labels)
    print("DNN worker ready on :%d (engine %s, labels %s)" % (
        args.port, os.path.basename(args.engine), "yes" if LABELS else "no"))
    HTTPServer(("127.0.0.1", args.port), H).serve_forever()
