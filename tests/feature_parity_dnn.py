#!/usr/bin/env python3
"""
Feature-parity test: GPU DNN inference on the Jetson Nano via TensorRT.

This is the capability OpenCV 5's engine CANNOT do on the Nano (its GPU DNN path
needs CUDA 11+). TensorRT provides it natively on CUDA 10.2 — so the feature is
present with 1:1 parity, just via a different (properly-compiled) engine.

Runs under system python3.6 (the JetPack tensorrt/pycuda interpreter). Classifies
a saved camera frame, writes an annotated artifact + a JSON result.

  python3 feature_parity_dnn.py <engine.trt> --frame-file color.png --out ./artifacts
"""
import argparse, json, os, sys, time, urllib.request
import numpy as np
import cv2

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "..", "gpu-dnn"))
sys.path.insert(0, _here)  # also allow flat deployment (trt_infer.py alongside)
from trt_infer import TRTInfer, preprocess  # noqa: E402


def load_labels():
    try:
        u = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
        return urllib.request.urlopen(u, timeout=8).read().decode().splitlines()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("--frame-file", required=True)
    ap.add_argument("--out", default="./artifacts")
    ap.add_argument("--bench", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    m = TRTInfer(args.engine)
    img = cv2.imread(args.frame_file)
    assert img is not None, "cannot read frame"

    # pure GPU inference throughput
    x = preprocess(img)
    for _ in range(10):
        m.infer(x)
    t0 = time.time()
    for _ in range(args.bench):
        m.infer(x)
    ms = 1000.0 * (time.time() - t0) / args.bench

    out = m.infer(x)[0].ravel()
    labels = load_labels()
    top = out.argsort()[-5:][::-1]
    top5 = [{"id": int(i), "label": (labels[i] if labels else str(i)),
             "score": round(float(out[i]), 4)} for i in top]

    # annotated artifact
    ann = img.copy()
    txt = "%s (%.2f)" % (top5[0]["label"], top5[0]["score"])
    cv2.rectangle(ann, (0, 0), (ann.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(ann, "GPU-DNN (TensorRT): " + txt, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(args.out, "09_gpu_dnn_classification.png"), ann)

    result = {"feature": "GPU DNN inference (TensorRT)",
              "modern_hw_expectation": "GPU neural-net inference (OpenCV5-DNN-GPU / TensorRT)",
              "nano_ok": True, "engine": os.path.basename(args.engine),
              "gpu_ms_per_infer": round(ms, 2), "fps": round(1000.0 / ms, 1),
              "top5": top5, "artifact": "09_gpu_dnn_classification.png"}
    with open(os.path.join(args.out, "dnn_result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("GPU DNN: %.1f fps, top-1 = %s (%.2f)" % (result["fps"], top5[0]["label"], top5[0]["score"]))


if __name__ == "__main__":
    main()
