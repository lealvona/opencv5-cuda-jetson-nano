# Live vision server — CPU vs GPU, interactively, on a Jetson Nano

A web interface over the whole stack: run OpenCV 5 image operations on a live
camera frame on the **CPU or the Maxwell GPU**, compare their timings in real
time, and run **GPU DNN inference** via TensorRT — all from a browser.

**It cannot be pushed over.** The server is engineered so no client request or
UI setting can pile enough work on a 4GB Nano to crash it (validated under a
60-request concurrent flood: excess is rejected, the board stays up).

## Architecture

```
 browser ──▶ live_server.py  (OpenCV 5, your cv2 venv, :8800)
                 │  cv::cuda + CPU image ops, /api/compare, UI
                 └─▶ dnn_worker.py  (TensorRT + pycuda, system py3.6, :8781)
                        GPU DNN inference
       one cross-process GPU lock (/tmp/jetson_gpu.lock) serializes ALL GPU work
```

Two processes because, on JetPack 4.6, `cv2` (OpenCV 5, built per the parent
repo) and the `tensorrt` binding live in different Pythons. They coordinate
through a single file-based GPU lock, so a `cv::cuda` op and a DNN inference can
never hit the GPU at the same time.

## The guardrails (why it can't topple the board)

| Guardrail | Effect |
|---|---|
| One cross-process GPU lock | never two GPU ops at once, server + worker combined |
| Fixed op enum + fixed 640×360 | no client-settable size, iterations, batch, or loop |
| Token-bucket rate limit (8/s) | floods get `429`, they are not queued |
| In-flight cap (2) | excess gets `503`, never piles up |
| Per-op timeout (4s) | a stuck GPU call is abandoned, not left to thrash |
| Memory governor (350MB floor) | below the floor, GPU work is refused; CPU still serves |

## Run

```bash
# build a TensorRT engine once (see ../gpu-dnn), then:
CV_PY=~/venv/bin/python \
ENGINE=~/resnet50_fp16.trt \
FRAME_URL=http://127.0.0.1:8767/stream/color.mjpg \
./run_server.sh
# open http://<jetson>:8800
```

`run_server.sh` pins max clocks with `jetson_clocks` (GPU ops need it to beat the
CPU) and frees RAM. **Use an adequate power supply** — on a Nano that means the
**barrel jack (5V/4A)**, not micro-USB, when running the GPU flat out.

## What you'll see

- The GPU is **not** always faster. On the Nano's 128-core Maxwell GPU, trivial
  ops (grayscale, threshold) lose to the 4-core CPU; compute-heavy ops (blur)
  win; and **DNN inference is where the GPU decisively matters** (~30 fps
  ResNet50, which the CPU can't touch). The `Compare` button shows the honest
  ratio for each op.
