# GPU DNN on the Jetson Nano (CUDA 10.2) — via TensorRT

The companion to the OpenCV 5 build. OpenCV 5's new DNN engine has **no native GPU
backend on the Nano** (its GPU path needs CUDA 11+, which this board can't have).
So for *GPU neural-net inference* on the Nano, the answer is **TensorRT** — NVIDIA's
CUDA-10.2-native inference engine that ships with JetPack 4.6. This directory has a
minimal, reusable TensorRT inference wrapper and the recipe to use it.

## Validated result

Benchmarked on a real Jetson Nano (JetPack 4.6 / CUDA 10.2 / Maxwell sm_53):

```
ResNet50, TensorRT FP16, on the GPU:
  engine build (one-time):  ~253 s   (trtexec)
  inference (trt_infer.py): ~31 ms/infer  ->  ~32 fps
  host<->device transfer:   0.06 ms   (the GPU does the work, not the bus)
```

~32 fps on a full ResNet50 (25M params) is real GPU DNN on 2019 hardware —
measured with the `trt_infer.py` wrapper in this directory (100-iteration
benchmark on the saved engine).

## Build an engine

TensorRT ships `trtexec`. Convert any ONNX model to an optimized FP16 engine for
the Nano's GPU:

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=model.onnx --fp16 --workspace=512 \
  --saveEngine=model_fp16.trt
```

(The Nano even ships a ready `ResNet50.onnx` under `/usr/src/tensorrt/data/resnet50/`.)

## Run inference

```bash
# throughput benchmark on the saved engine (pure GPU inference, no rebuild)
python3 trt_infer.py model_fp16.trt --bench 100

# classify a real image
python3 trt_infer.py model_fp16.trt --image /path/to/image.jpg
```

`trt_infer.py` is a ~70-line reusable wrapper: it deserializes the engine, manages
pinned host + device buffers with `pycuda`, and runs async inference on a CUDA
stream. Bring your own model.

## The Python-version note (important on JetPack 4.6)

Every GPU-DNN component that is **properly compiled for CUDA 10.2 / aarch64**
(`tensorrt`, `pycuda`, `onnxruntime-gpu`, `torch<=1.10`) targets **Python 3.6** —
JetPack 4.6's system Python. Modern stacks (e.g. an OpenCV 5 built per the parent
repo) live in a newer Python (3.9+). Rather than fight to rebuild everything into
one interpreter, the clean design is to run the **DNN inference as a Python-3.6
service** that consumes frames from your camera/app over a socket or HTTP — using
the components as they were compiled for this architecture.

## Requirements

- Jetson Nano, JetPack 4.6 (TensorRT 8.2, cuDNN 8.2 — both preinstalled)
- `pip3 install --user pycuda` (CUDA-10.2-native; **stop other heavy workloads and
  run on the barrel-jack supply while it compiles** — the 4GB Nano browns out under
  MAXN + concurrent load)
- numpy, and opencv-python for image I/O (the stock `python3-opencv` is fine)
