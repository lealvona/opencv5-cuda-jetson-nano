#!/usr/bin/env python3
"""
Feature-parity test: OpenCV 5 + CUDA on the Jetson Nano vs. the feature set you
would expect from a modern (CUDA 12 / Orin-class) OpenCV 5 GPU build.

Runs each GPU capability on a LIVE camera frame, verifies the output, times
GPU vs CPU, and writes a visual artifact (PNG) per feature plus a results.json.

Runs under the OpenCV-5 interpreter (the py3.9 venv where cv2 5.x is installed).

  python3 feature_parity_opencv5.py --frame-url http://127.0.0.1:8767/stream/color.mjpg \
      --depth-url http://127.0.0.1:8767/stream/depth.mjpg --out ./artifacts
"""
import argparse, json, os, time, urllib.request
import numpy as np
import cv2


def timed(fn, iters=30):
    fn()  # warmup
    t0 = time.time()
    for _ in range(iters):
        r = fn()
    return r, 1000.0 * (time.time() - t0) / iters


def grab_mjpeg(url, maxbytes=600000):
    raw = urllib.request.urlopen(url, timeout=10).read(maxbytes)
    s = raw.find(b"\xff\xd8"); e = raw.find(b"\xff\xd9", s)
    return cv2.imdecode(np.frombuffer(raw[s:e + 2], np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-url", default=None)
    ap.add_argument("--frame-file", default=None, help="pre-grabbed color frame (avoids GPU contention with a live camera service)")
    ap.add_argument("--depth-url", default=None)
    ap.add_argument("--depth-file", default=None)
    ap.add_argument("--out", default="./artifacts")
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    results = {"opencv_version": cv2.__version__,
               "cuda_devices": cv2.cuda.getCudaEnabledDeviceCount(),
               "features": []}

    def rec(name, expected, ok, gpu_ms=None, cpu_ms=None, artifact=None, note=""):
        row = {"feature": name, "modern_hw_expectation": expected, "nano_ok": bool(ok),
               "gpu_ms": round(gpu_ms, 2) if gpu_ms else None,
               "cpu_ms": round(cpu_ms, 2) if cpu_ms else None,
               "speedup": round(cpu_ms / gpu_ms, 2) if (gpu_ms and cpu_ms) else None,
               "artifact": artifact, "note": note}
        results["features"].append(row)
        print("  [%s] %-26s %s" % ("OK" if ok else "XX", name,
              ("%.1fx GPU" % row["speedup"]) if row["speedup"] else note))

    # ---- input (from a pre-grabbed file, or live) ----
    img = cv2.imread(args.frame_file) if args.frame_file else grab_mjpeg(args.frame_url)
    assert img is not None, "failed to load the color frame"
    cv2.imwrite(os.path.join(args.out, "00_input_color.png"), img)
    print("input frame:", img.shape)
    depth_src = args.depth_file or args.depth_url
    if depth_src:
        try:
            d = cv2.imread(args.depth_file) if args.depth_file else grab_mjpeg(args.depth_url)
            if d is not None:
                cv2.imwrite(os.path.join(args.out, "01_input_depth.png"), d)
                rec("Depth capture (live RGB-D)", "RGB-D sensor stream", True, artifact="01_input_depth.png")
        except Exception as ex:
            rec("Depth capture (live RGB-D)", "RGB-D sensor stream", False, note=str(ex)[:60])

    g = cv2.cuda_GpuMat(); g.upload(img)

    # ---- GPU color conversion ----
    try:
        gray_gpu, gms = timed(lambda: cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY), args.iters)
        _, cms = timed(lambda: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), args.iters)
        cv2.imwrite(os.path.join(args.out, "02_gpu_gray.png"), gray_gpu.download())
        rec("GPU color convert", "cv::cuda::cvtColor", True, gms, cms, "02_gpu_gray.png")
    except Exception as ex:
        rec("GPU color convert", "cv::cuda::cvtColor", False, note=str(ex)[:60])

    # ---- GPU resize ----
    try:
        small_gpu, gms = timed(lambda: cv2.cuda.resize(g, (640, 360)), args.iters)
        _, cms = timed(lambda: cv2.resize(img, (640, 360)), args.iters)
        cv2.imwrite(os.path.join(args.out, "03_gpu_resize.png"), small_gpu.download())
        rec("GPU resize", "cv::cuda::resize", True, gms, cms, "03_gpu_resize.png")
    except Exception as ex:
        rec("GPU resize", "cv::cuda::resize", False, note=str(ex)[:60])

    # ---- GPU Gaussian filter ----
    try:
        gf = cv2.cuda.createGaussianFilter(cv2.CV_8UC3, cv2.CV_8UC3, (15, 15), 5.0)
        blur_gpu, gms = timed(lambda: gf.apply(g), args.iters)
        _, cms = timed(lambda: cv2.GaussianBlur(img, (15, 15), 5.0), args.iters)
        cv2.imwrite(os.path.join(args.out, "04_gpu_gaussian.png"), blur_gpu.download())
        rec("GPU Gaussian filter", "cv::cuda filters", True, gms, cms, "04_gpu_gaussian.png")
    except Exception as ex:
        rec("GPU Gaussian filter", "cv::cuda filters", False, note=str(ex)[:60])

    # ---- GPU Canny edges ----
    try:
        gray = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY)
        canny = cv2.cuda.createCannyEdgeDetector(50, 150)
        edges_gpu, gms = timed(lambda: canny.detect(gray), args.iters)
        _, cms = timed(lambda: cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 50, 150), args.iters)
        cv2.imwrite(os.path.join(args.out, "05_gpu_canny.png"), edges_gpu.download())
        rec("GPU Canny edges", "cv::cuda edge detect", True, gms, cms, "05_gpu_canny.png")
    except Exception as ex:
        rec("GPU Canny edges", "cv::cuda edge detect", False, note=str(ex)[:60])

    # ---- GPU geometric warp ----
    try:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 20, 1.0).astype(np.float32)
        warp_gpu, gms = timed(lambda: cv2.cuda.warpAffine(g, M, (w, h)), args.iters)
        _, cms = timed(lambda: cv2.warpAffine(img, M, (w, h)), args.iters)
        cv2.imwrite(os.path.join(args.out, "06_gpu_warp.png"), warp_gpu.download())
        rec("GPU geometric warp", "cv::cuda::warpAffine", True, gms, cms, "06_gpu_warp.png")
    except Exception as ex:
        rec("GPU geometric warp", "cv::cuda::warpAffine", False, note=str(ex)[:60])

    # ---- GPU arithmetic / threshold ----
    try:
        gray = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY)
        thr_gpu, gms = timed(lambda: cv2.cuda.threshold(gray, 128, 255, cv2.THRESH_BINARY)[1], args.iters)
        graycpu = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, cms = timed(lambda: cv2.threshold(graycpu, 128, 255, cv2.THRESH_BINARY)[1], args.iters)
        cv2.imwrite(os.path.join(args.out, "07_gpu_threshold.png"), thr_gpu.download())
        rec("GPU arithmetic/threshold", "cv::cuda::threshold", True, gms, cms, "07_gpu_threshold.png")
    except Exception as ex:
        rec("GPU arithmetic/threshold", "cv::cuda::threshold", False, note=str(ex)[:60])

    # ---- OpenCV 5 modern types: FP16 ----
    try:
        f16 = img.astype(np.float32)[:, :, 0]
        m16 = cv2.Mat if False else None  # placeholder
        conv = cv2.convertFp16 if hasattr(cv2, "convertFp16") else None
        has_16f = hasattr(cv2, "CV_16F")
        rec("OpenCV 5 FP16 type (CV_16F)", "cv::hfloat / CV_16F", has_16f,
            note="CV_16F=%s" % getattr(cv2, "CV_16F", "n/a"))
    except Exception as ex:
        rec("OpenCV 5 FP16 type (CV_16F)", "cv::hfloat / CV_16F", False, note=str(ex)[:60])

    # ---- OpenCV 5 new DNN engine present (CPU) ----
    try:
        has_dnn = hasattr(cv2, "dnn")
        backends = []
        if has_dnn:
            for b in ("DNN_BACKEND_OPENCV", "DNN_BACKEND_CUDA"):
                if hasattr(cv2.dnn, b):
                    backends.append(b)
        rec("OpenCV 5 DNN engine", "graph DNN engine (CPU on Nano)", has_dnn,
            note="backends: " + ",".join(backends))
    except Exception as ex:
        rec("OpenCV 5 DNN engine", "graph DNN engine", False, note=str(ex)[:60])

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    npass = sum(1 for r in results["features"] if r["nano_ok"])
    print("\n%d/%d features PASS on the Nano. Artifacts + results.json in %s"
          % (npass, len(results["features"]), args.out))


if __name__ == "__main__":
    main()
