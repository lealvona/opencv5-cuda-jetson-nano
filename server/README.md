# Live vision server — CPU vs GPU, benchmarked, on a Jetson Nano

A web interface over the whole stack: run OpenCV 5 image operations on a live
camera frame on the **CPU or the Maxwell GPU**, watch **immediate and running‑average
latency and FPS** in real time, run a full **benchmark battery** across every
operation × device with a statistical assessment, save/export **sessions**, and
run **GPU DNN inference** via TensorRT — all from a browser.

**It cannot be pushed over — and now that is enforced electrically.** A Jetson
Nano dev kit doesn't crash from "too many requests" in the abstract; it *brown‑out
resets* when its 5 V input rail sags below ~4.5 V during a concurrent CPU+GPU
current spike. So the server closes the loop on the real signal.

## Architecture

```
 browser ──▶ live_server.py  (OpenCV 5, your cv2 venv, :8800)
                 │  cv::cuda + CPU ops · battery runner · stats · sessions · UI
                 │  power/brownout GOVERNOR  ◀── INA3221 (5V rail V + total W)
                 └─▶ dnn_worker.py  (TensorRT + pycuda, system py3.6, :8781)
                        GPU DNN inference
       one cross-process GPU lock (/tmp/jetson_gpu.lock) serializes ALL GPU work
```

Two processes because, on JetPack 4.6, `cv2` (OpenCV 5, built per the parent
repo) and the `tensorrt` binding live in different Pythons. They coordinate
through a single file‑based GPU lock, so a `cv::cuda` op and a DNN inference can
never hit the GPU at the same time.

## Why it doesn't topple the board

| Guardrail | Effect |
|---|---|
| **Power governor** (INA3221) | reads `POM_5V_IN` voltage + total draw at 10 Hz; sheds GPU work *before* the rail reaches the ~4.5 V brownout floor |
| **Strict serialization** | one cross-process GPU lock; during a battery, live ops are refused (409) so exactly one operation runs at a time |
| **Duty cycling + voltage-recovery gating** | gaps between iterations; the next op waits until the rail recovers above the warn line |
| **Cool-downs between tests** | the battery idles ~3 s between segments so heat dissipates and the rail settles |
| **GPU power-limiting** | the (current-heavy) DNN path caps the GPU clock to 614 MHz and isolates each inference |
| Fixed op enum + fixed 640×360 | no client-settable size, iterations, batch, or loop |
| Token-bucket rate limit (8/s) | floods get `429`, they are not queued |
| In-flight cap (2) | excess gets `503`, never piles up |
| Memory governor (350 MB floor) | below the floor, GPU work is refused; CPU still serves |

If the INA3221 can't be read, the governor degrades to memory+thermal only and
the structural protections (serialization, duty cycle, caps) still hold.

### The honest caveat about power
The cv::cuda + CPU battery is **proven safe** on a bare barrel-jack supply — over
a full ~5-minute run the rail held above 4.8 V and peak draw was ~6 W. A
**ResNet50 DNN pass is a categorically larger GPU current transient**, and on a
*marginal* 5 V supply (one that idles below ~4.8 V) that sub-100 ms spike can sag
the rail faster than any i2c sampler can react. The DNN battery is therefore
**opt-in** and auto-engages GPU power-limiting — but the real fix for sustained
DNN is a stronger 5 V/≥4 A supply with a short, thick cable. Measure your idle
rail voltage on the `V in` chip: comfortably above 4.9 V means real headroom.

## What the battery gives you

- Every op × {CPU, GPU} (DNN optional) run for **N seconds each** (default 30,
  adjustable 5–120), one at a time, paced and governed.
- Per dataset: **n, mean, median, stdev, CV, skewness, p05/p25/p75/p95/p99, IQR,
  mean FPS and throughput**, plus a plain-English verdict (e.g. *"tight and
  symmetric around the median"* vs *"right-skewed with a slow tail"*).
- A cross **CPU-vs-GPU** comparison per op and an overall assessment, including a
  **safety proof**: minimum rail voltage, peak power/temperature, energy, and any
  governor shed events.
- Everything saved as a **session** (list / view / export **JSON** or **CSV** /
  delete). Session data is timings only — no images.

## Object detection (labelled boxes)

Beyond whole-frame classification, the worker also serves **object detection** —
**YOLOv5-nano** (TensorRT FP16, COCO 80 classes). The UI has a **Detect once**
button and a **Live boxes** toggle; labelled boxes are drawn on the frame. Because
a detection pass is a large GPU current transient (the exact thing that brown-out
reset this board), **all detection runs power-limited** — the GPU clock is capped
to 614 MHz, governor-gated, rate-capped, and one inference at a time. Validated to
hold the rail above 4.7 V under a sustained hammer.

> SSD-MobileNet was the first choice (lighter) but can't be cleanly sourced on this
> frozen CUDA-10.2 / TensorRT-8.2 stack: the TF-SSD ONNX fails to parse (uint8 input
> + baked-in NMS) and a pytorch-SSD ONNX needs a torch export the JetPack py3.6
> wheels no longer provide. YOLOv5n's ONNX builds directly with `trtexec`. The
> worker auto-detects SSD vs YOLO from the engine's input size, so an SSD engine can
> be dropped in later with no code change.

## Run

```bash
# build a TensorRT engine once (see ../gpu-dnn), then:
CV_PY=~/venv/bin/python \
ENGINE=~/resnet50_fp16.trt \
FRAME_URL=http://127.0.0.1:8767/stream/color.mjpg \
./run_server.sh
# open http://<jetson>:8800
```

On a Jetson this is best installed as the systemd units in `deploy/` so it
survives reboots and re-applies the power-sensor/fan/clock access on boot.
**Use an adequate power supply** — the barrel jack (5 V/≥4 A), not micro-USB.

## What you'll see

The GPU is **not** always faster. On the Nano's 128-core Maxwell GPU, trivial
per-pixel ops (grayscale, threshold) lose to the 4-core CPU on a single 640×360
frame; compute-heavy ops (blur) win; and DNN inference is where the GPU decisively
matters. The battery quantifies all of it honestly, with the distribution shape,
not just an average.
