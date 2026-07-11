#!/usr/bin/env python3
"""
TensorRT DNN worker for the live server (Jetson Nano, CUDA 10.2).

Runs under system python3.6 (where the JetPack tensorrt + pycuda bindings live).
Loads serialized engines ONCE, then answers:
  * POST /infer  — classify the frame at /tmp/_infer_frame.png (ResNet50)
  * POST /detect — object detection on /tmp/_det_frame.png (SSD-MobileNet), returns
                   labelled boxes (normalized coords) for the server to draw

Shares ONE cross-process GPU lock (/tmp/jetson_gpu.lock) with the main server,
so a DNN inference and a cv::cuda op can never hit the GPU at the same time —
the single most important guardrail against thrashing the board.

  python3 dnn_worker.py <classify.trt> [--det-engine ssd.trt] [--port 8781]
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
DET_FRAME_PATH = "/tmp/_det_frame.png"

# SSD-MobileNet (pytorch-ssd / qfgaohao) — Pascal VOC 20 classes (+ background)
SSD_SIZE = 300
SSD_MEAN = 127.0
SSD_STD = 128.0
VOC_CLASSES = ["BACKGROUND", "aeroplane", "bicycle", "bird", "boat", "bottle",
               "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
               "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]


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


# ── SSD detection helpers ───────────────────────────────────────────────────
def ssd_preprocess(img_bgr):
    img = cv2.resize(img_bgr, (SSD_SIZE, SSD_SIZE)).astype(np.float32)
    img = img[:, :, ::-1]                       # BGR -> RGB
    img = (img - SSD_MEAN) / SSD_STD
    return np.transpose(img, (2, 0, 1))[None]   # NCHW

def _nms(boxes, scores, iou_thresh=0.45, top=100):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1][:top]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2 - xx1); h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thresh]
    return keep

def ssd_decode(scores, boxes, conf=0.40, iou=0.45, max_out=50):
    """scores [1,N,C] softmax probs, boxes [1,N,4] normalized corners -> detections."""
    scores = scores[0]; boxes = boxes[0]
    n_classes = scores.shape[1]
    dets = []
    for c in range(1, n_classes):                # skip background (0)
        probs = scores[:, c]
        mask = probs > conf
        if not mask.any():
            continue
        b = boxes[mask]; p = probs[mask]
        for k in _nms(b, p, iou):
            x1, y1, x2, y2 = b[k]
            dets.append({"label": VOC_CLASSES[c] if c < len(VOC_CLASSES) else str(c),
                         "score": round(float(p[k]), 3),
                         "box": [round(float(x1), 4), round(float(y1), 4),
                                 round(float(x2), 4), round(float(y2), 4)]})
    dets.sort(key=lambda d: -d["score"])
    return dets[:max_out]


# ── YOLOv5 detection helpers (COCO 80) ──────────────────────────────────────
YOLO_SIZE = 640
COCO_CLASSES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog",
    "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"]

def yolo_letterbox(img_bgr):
    """Aspect-preserving resize to 640x640 with gray padding (as YOLOv5 trains).
    Returns the NCHW tensor and the (scale, pad_x, pad_y, W, H) needed to map
    boxes back to the original frame."""
    H, W = img_bgr.shape[:2]
    s = min(YOLO_SIZE / W, YOLO_SIZE / H)
    nw, nh = int(round(W * s)), int(round(H * s))
    px, py = (YOLO_SIZE - nw) // 2, (YOLO_SIZE - nh) // 2
    canvas = np.full((YOLO_SIZE, YOLO_SIZE, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img_bgr, (nw, nh))
    x = canvas[:, :, ::-1].astype(np.float32) / 255.0   # BGR -> RGB, 0..1
    return np.transpose(x, (2, 0, 1))[None], (s, px, py, W, H)

def yolo_decode(out, meta, conf=0.35, iou=0.45, max_out=50):
    """YOLOv5 output [1,25200,85] (cx,cy,w,h in 640px, obj, 80 class probs).
    Un-letterboxes boxes back to normalized [0,1] coords on the original frame."""
    s, px, py, W, H = meta
    p = out[0]
    if p.ndim == 2 and p.shape[0] < p.shape[1]:  # [85,25200] -> [25200,85]
        p = p.T
    obj = p[:, 4]
    cls = p[:, 5:]
    cid = cls.argmax(1)
    cconf = cls[np.arange(cls.shape[0]), cid]
    scores = obj * cconf
    keep = scores > conf
    if not keep.any():
        return []
    p = p[keep]; scores = scores[keep]; cid = cid[keep]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([((cx - w / 2) - px) / s / W, ((cy - h / 2) - py) / s / H,
                      ((cx + w / 2) - px) / s / W, ((cy + h / 2) - py) / s / H], 1)
    dets = []
    for c in np.unique(cid):
        m = cid == c
        bb = boxes[m]; ss = scores[m]
        for k in _nms(bb, ss, iou):
            dets.append({"label": COCO_CLASSES[int(c)] if int(c) < len(COCO_CLASSES) else str(int(c)),
                         "score": round(float(ss[k]), 3),
                         "box": [round(float(bb[k, 0]), 4), round(float(bb[k, 1]), 4),
                                 round(float(bb[k, 2]), 4), round(float(bb[k, 3]), 4)]})
    dets.sort(key=lambda d: -d["score"])
    return dets[:max_out]


ENGINE = None
DET = None
DET_TYPE = None       # "yolo" or "ssd", inferred from the engine input size
LABELS = None
ENGINE_PATH = ""
DET_PATH = ""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"ok": True, "engine": os.path.basename(ENGINE_PATH),
                             "detect": bool(DET), "det_engine": os.path.basename(DET_PATH) if DET else None})
        else:
            self._json(404, {"error": "POST /infer or /detect"})

    def do_POST(self):
        if self.path == "/infer":
            return self._infer()
        if self.path == "/detect":
            return self._detect()
        return self._json(404, {"error": "POST /infer or /detect"})

    def _infer(self):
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

    def _detect(self):
        if DET is None:
            return self._json(501, {"error": "no detection engine loaded"})
        try:
            img = cv2.imread(DET_FRAME_PATH)
            if img is None:
                return self._json(503, {"error": "no frame"})
            meta = None
            if DET_TYPE == "yolo":
                x, meta = yolo_letterbox(img)
            else:
                x = ssd_preprocess(img)
            t0 = time.time()
            with gpu_lock():
                outs = DET.infer(x)
            ms = 1000 * (time.time() - t0)
            if DET_TYPE == "yolo":
                dets = yolo_decode(outs[0], meta)
            else:
                boxes = next(o for o in outs if o.shape[-1] == 4)
                scores = next(o for o in outs if o.shape[-1] != 4)
                dets = ssd_decode(scores, boxes)
            self._json(200, {"detections": dets, "n": len(dets), "model": DET_TYPE,
                             "gpu_ms": round(ms, 2), "fps": round(1000.0 / ms, 1)})
        except TimeoutError:
            self._json(503, {"error": "GPU busy"})
        except Exception as ex:
            self._json(500, {"error": str(ex)[:150]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("--det-engine", default=None)
    ap.add_argument("--port", type=int, default=8781)
    ap.add_argument("--labels", default=None)
    args = ap.parse_args()
    ENGINE_PATH = args.engine
    ENGINE = TRTInfer(args.engine)
    LABELS = load_labels(args.labels)
    if args.det_engine and os.path.exists(args.det_engine):
        DET_PATH = args.det_engine
        DET = TRTInfer(args.det_engine)
        ishape = DET.in0["shape"]
        DET_TYPE = "yolo" if (len(ishape) == 4 and ishape[2] >= 512) else "ssd"
    print("DNN worker ready on :%d (classify %s, labels %s, detect %s[%s])" % (
        args.port, os.path.basename(args.engine), "yes" if LABELS else "no",
        os.path.basename(DET_PATH) if DET else "no", DET_TYPE or "-"))
    HTTPServer(("127.0.0.1", args.port), H).serve_forever()
