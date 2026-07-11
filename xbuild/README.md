# Cross-build OpenCV 5 + CUDA for the Jetson Nano on an x86_64 host

The 4 GB Nano is RAM-capped to `-j2` and can brown out under a long build. This
pipeline builds the **exact same aarch64 / CUDA-10.2 binaries** on any x86_64
machine with Docker, using **qemu-aarch64 emulation** — at `-j$(nproc)` with
real RAM, and **zero load on the Nano**.

## How it stays binary-compatible

The build environment is made an *exact* match to the Nano, not an approximation:

- Base image is NVIDIA's **L4T r32.7 aarch64 rootfs** (`l4t-base:r32.7.1` =
  Ubuntu 18.04.6, the Nano's userspace) run under qemu.
- The Nano's **own CUDA 10.2 toolkit** and its **pyenv Python 3.9** are copied
  into the image (see `build-and-ship.sh`, which `tar`s them off the Nano), plus
  the matching **numpy**. So `nvcc`, the CUDA libs, the Python ABI, and gcc 7.5
  are identical to the device.

The same `build-opencv5-cuda-nano.sh` from the repo root runs inside the
container (with `SKIP_SWAP=1`, and `WITH_VIDEOIO=1` for `cv2.VideoCapture`).

## Files

| File | Role |
|---|---|
| `Dockerfile` | aarch64 builder image: L4T base + Nano CUDA + Nano Python 3.9 + deps |
| `container-build.sh` | runs *inside* the container: build + pack libs & the `cv2` module into `/out` |
| `build-and-ship.sh` | orchestrator on the x86 host: stage → build image → build OpenCV → ship to Nano → verify |

## Use

```bash
# once, on the x86 host:
docker run --privileged --rm tonistiigi/binfmt --install arm64

# then — point it at your Nano and the Python you want cv2 for:
#   PY_PREFIX = that Python's prefix AS IT EXISTS ON THE NANO (CPython bakes it in)
NANO=pi@nano.local PY_PREFIX=/usr PY_VER=3.6 ./build-and-ship.sh              # system Python
NANO=pi@nano.local PY_PREFIX='$HOME/.pyenv/versions/3.9.19' PY_VER=3.9 ./build-and-ship.sh   # pyenv
```

It pulls the Nano's CUDA + Python into the builder, compiles under emulation, and
writes `opencv5-libs.tgz` + `cv2-py<X.Y>.tgz` to `xbuild/out/`. Add `SHIP=1` to
also scp + install onto the Nano and print `cv2.__version__ / VideoCapture / CUDA`.
All paths are env-var parameterised — nothing personal is baked in.

**Note:** emulated `nvcc` makes the CUDA-kernel compile the slow part, so this
isn't 6× faster — the win is the RAM (no `-j2` cap), reproducibility, and never
risking the Nano. The container is kept (not `--rm`) so artifacts can be
`docker cp`-ed out if packaging ever fails.
