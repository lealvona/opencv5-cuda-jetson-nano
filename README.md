# OpenCV 5 + CUDA on the Jetson Nano

**Cutting-edge computer vision on a six-year-old $99 board.** This is, as far as we can tell, the **first working recipe for building OpenCV 5.x with CUDA acceleration on the original NVIDIA Jetson Nano** — the 2019 Maxwell board that is permanently frozen on JetPack 4.6 / L4T R32.7 / CUDA 10.2 / Ubuntu 18.04 / gcc 7.5.

Everyone assumes this is impossible. It isn't. One `./build-opencv5-cuda-nano.sh` gets you `cv2` 5.x with the `cv::cuda` GPU modules running on the Nano's GPU.

> **The thesis:** you can get 80% of the way to a modern vision stack for 10% of the cost. Old hardware, when you actually understand its constraints, still does cutting-edge work.

---

## Why people think it can't be done

OpenCV 5 (released mid-2026) **requires C++17**. The Jetson Nano's CUDA toolkit is stuck at **10.2**, whose `nvcc` has **no `c++17` mode at all** — its `-std` accepts only `c++03/11/14`. So "OpenCV 5 needs C++17" meets "the Nano's CUDA compiler can't do C++17," and every forum thread stops there.

## Why it actually works

The two halves of a CUDA build use **different compilers**:

| Code | Compiler | Standard used | Notes |
|------|----------|---------------|-------|
| C++ **host** | gcc 7.5 | **C++17** | gcc 7 is the official C++17 floor — the Nano qualifies |
| CUDA **device** (`.cu`) | nvcc 10.2 | **C++14** | nvcc's maximum; set independently |

The build pins `CMAKE_CXX_STANDARD=17` and `CMAKE_CUDA_STANDARD=14` separately. It turns out **OpenCV 5's `.cu` device code is C++14-clean** — it compiles under nvcc 10.2 for Maxwell `sm_53` with **no source changes and no backporting**. Verified: `libopencv_cudaarithm.so.5.1.0` links `libnppc`/`libcublas` (CUDA 10.2) and exports 100+ `cv::cuda` symbols.

## Verified end-to-end on real hardware

Built and run on an actual Jetson Nano (JetPack 4.6 / CUDA 10.2), a **live USB depth-camera frame pushed through the GPU**:

```
OpenCV: 5.1.0
Device 0: "NVIDIA Tegra X1"  3964 MB, sm_53, Driver/Runtime 10.2
CUDA devices: 1
# live 1280x720 camera frame -> cv2.cuda cvtColor + resize + Gaussian filter
# executed on the Maxwell GPU -> 640x360 output, OK
```

Not "it compiles" — it *runs*, on the GPU, with a real camera in the loop.

## Requirements

- Original **Jetson Nano** (4GB), JetPack 4.6 / L4T R32.7.x, CUDA 10.2
- **~8 GB of temporary swap** — the 4GB Nano *cannot* build OpenCV without it (the script creates it for you)
- **~1–2 hours** of build time
- **Do not raise the job count.** The script uses `-j2` deliberately: on a 4GB board, more parallel `nvcc` processes exhaust RAM + swap and hard-freeze the device. `-j2` is the difference between a clean build and a power-cycle. (Ask us how we know.)

## Quick start

```bash
git clone https://github.com/lealvona/opencv5-cuda-jetson-nano.git
cd opencv5-cuda-jetson-nano
./build-opencv5-cuda-nano.sh
```

Bind `cv2` into a specific interpreter (e.g. a virtualenv):

```bash
PYTHON_BIN=/path/to/venv/bin/python ./build-opencv5-cuda-nano.sh
```

Everything is env-overridable — `OPENCV_BRANCH`, `CUDA_ARCH`, `JOBS`, `SRC_DIR`, `BUILD_LIST`, `BUILD_PYTHON`. See the top of the script.

## Verify

```bash
python3 -c "import cv2; print(cv2.__version__, 'CUDA devices:', cv2.cuda.getCudaEnabledDeviceCount())"
# -> 5.x.0 CUDA devices: 1
```

GPU round-trip:

```python
import cv2, numpy as np
g = cv2.cuda_GpuMat()
g.upload(np.zeros((1080, 1920, 3), np.uint8))
small = cv2.cuda.resize(g, (640, 360))   # runs on the Maxwell GPU
print(small.size())
```

## What you get (and honest limits)

**You get:** the `cv::cuda` GPU image-processing modules (`cudaarithm`, `cudaimgproc`, `cudafilters`, `cudawarping`) — GPU-accelerated resize, color conversion, remap/undistort, filtering — plus OpenCV 5's rewritten CPU stack (new graph DNN engine, FP16/BF16 and N-D types, ARM NEON optimizations).

**Honest limit:** OpenCV 5's **new DNN engine has no native GPU backend yet**, and its GPU path (the ONNX-Runtime execution provider) needs **CUDA 11+**, which the Nano can't have. So on the Nano this is a **GPU image-processing + modern-CPU** upgrade, not GPU neural-net inference. For GPU DNN on the Nano, use **TensorRT** — see the [`gpu-dnn/`](gpu-dnn/) companion (a reusable TensorRT inference wrapper; benchmarked at ~27 fps on ResNet50 FP16). The full OpenCV-5-with-GPU-DNN experience needs an Orin-class board (CUDA 12).

## Credits

- [OpenCV](https://github.com/opencv/opencv) — the library.
- [Qengineering/Install-OpenCV-Jetson-Nano](https://github.com/Qengineering/Install-OpenCV-Jetson-Nano) — the canonical prior art for OpenCV **4.x** on the Nano. This project is the OpenCV **5** successor.

## License

MIT — see [LICENSE](LICENSE). Use it for anything.
