# Feature-parity tests — run them on your own hardware

Prove, on **your** Jetson, that this stack reaches feature parity with a modern
OpenCV 5 + CUDA + GPU-DNN box — and generate a report with **your** numbers and
**your** camera frames.

> Your camera frames and the report you generate are **git-ignored**. They stay
> on your machine unless you choose to share them. The maintainers' own test
> photos are never committed to this repo.

## What it checks

| Test | Covers |
|---|---|
| `feature_parity_opencv5.py` | OpenCV 5 `cv::cuda` GPU ops (color/resize/filter/edges/warp/threshold), FP16 type, RGB-D capture — each on a live frame, with GPU-vs-CPU timing + a saved artifact |
| `feature_parity_dnn.py` | GPU DNN inference via TensorRT (classifies your frame; the capability OpenCV 5's engine can't do on the Nano) |
| `generate_report.py` | Builds a standalone HTML report from the artifacts above — your data, your images embedded |

## Quick start

```bash
# 1. Build a TensorRT engine once (optional, for the DNN row):
/usr/src/tensorrt/bin/trtexec --onnx=/usr/src/tensorrt/data/resnet50/ResNet50.onnx \
  --fp16 --saveEngine=resnet50_fp16.trt

# 2. Run the whole thing. Point it at a saved frame or a live camera MJPEG URL.
#    CV_PY  = the Python that has OpenCV 5 (cv2.cuda)
#    TRT_PY = the Python that has the tensorrt binding (usually system python3)
CV_PY=~/venv/bin/python TRT_PY=python3 \
ENGINE=./resnet50_fp16.trt \
FRAME_URL=http://127.0.0.1:8767/stream/color.mjpg \
./run_parity.sh
```

Open the printed `artifacts/parity-report.html`.

## Important: don't run GPU tests while a camera service hammers the GPU

A 4GB Nano can't run the GPU tests **and** a live-capture service on the GPU at
the same time — it will thrash. Grab your frame first, stop the camera service,
then run the tests:

```bash
# grab one frame while the camera runs, then free the GPU
curl -s http://127.0.0.1:8767/stream/color.mjpg --max-time 3 -o - | \
  <extract-one-jpeg> > color.png       # or use the node's snapshot endpoint
sudo systemctl stop your-camera.service
FRAME_FILE=./color.png ENGINE=./resnet50_fp16.trt ./run_parity.sh
sudo systemctl start your-camera.service
```

## Interpreting results honestly

- The `cv::cuda` **image** ops are all present, but on the Nano's small Maxwell
  GPU they are typically **not faster** than the 4-core CPU for single frames —
  the GPU's real win here is **DNN inference** and keeping data GPU-resident
  across a longer pipeline. The report shows the true GPU-vs-CPU ratios.
- Run `sudo jetson_clocks` first for best-case GPU timings (higher power draw).
