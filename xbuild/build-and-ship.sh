#!/usr/bin/env bash
# ============================================================================
#  build-and-ship.sh — cross-build OpenCV 5 + CUDA (+ optional videoio) for a
#  Jetson Nano on a fast x86_64 host via qemu-aarch64, then (optionally) ship the
#  result back to the Nano and install it. Run this ON the x86 build host.
#
#  Why: the 4 GB Nano is RAM-capped to -j2 and can brown out under a long build.
#  A big-RAM x86 host runs the same aarch64 / CUDA-10.2 build under emulation at
#  -j$(nproc) with no brownout risk. The binaries are made an EXACT match to the
#  Nano by copying the Nano's own CUDA toolkit + Python into the builder image.
#
#  Everything is parameterised via env vars — no personal paths are baked in.
#
#    NANO        user@host of your Nano over SSH (pull its toolchain, ship back).
#                  e.g. NANO=pi@nano.local
#    PY_PREFIX   Absolute path, AS IT EXISTS ON THE NANO, of the Python you are
#                building cv2 for. CPython bakes this prefix into its build, so
#                the builder image must recreate the SAME path.
#                  pyenv example : PY_PREFIX=$HOME/.pyenv/versions/3.9.19
#                  system python : PY_PREFIX=/usr           (Python 3.6 on JetPack)
#    PY_VER      Python X.Y of that interpreter (default 3.9).
#    WITH_VIDEOIO 1 to build the videoio module so cv2.VideoCapture exists (default 1).
#    JOBS        parallel compile jobs (default: nproc).
#    SHIP        1 to scp + install onto the Nano at the end (default 0 = just build).
#
#  Prereqs (once):  docker run --privileged --rm tonistiigi/binfmt --install arm64
#  Usage:           NANO=pi@nano.local PY_PREFIX=/usr PY_VER=3.6 ./build-and-ship.sh
# ============================================================================
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
CTX="$here/ctx"; OUT="$here/out"
NANO="${NANO:?set NANO=user@host of your Jetson Nano, e.g. pi@nano.local}"
PY_PREFIX="${PY_PREFIX:?set PY_PREFIX to the Nano Python prefix, e.g. \$HOME/.pyenv/versions/3.9.19 or /usr}"
PY_VER="${PY_VER:-3.9}"
WITH_VIDEOIO="${WITH_VIDEOIO:-1}"
JOBS="${JOBS:-$(nproc)}"
SHIP="${SHIP:-0}"
IMAGE="opencv5-nano-builder"
mkdir -p "$CTX" "$OUT"

# --- 1. stage the Nano's toolchain into the build context (once) -------------
if [ ! -s "$CTX/cuda.tar" ]; then
  echo "[stage] pulling the CUDA toolkit from the Nano ($NANO)"
  ssh "$NANO" "tar --ignore-failed-read -cf - --exclude=samples --exclude=doc --exclude='nsight*' --exclude=libnvvp -C /usr/local \$(cd /usr/local && ls -d cuda-* | head -1)" > "$CTX/cuda.tar"
fi
if [ ! -s "$CTX/python.tar" ]; then
  echo "[stage] pulling Python $PY_VER ($PY_PREFIX) from the Nano"
  ssh "$NANO" "tar -cf - -C '$(dirname "$PY_PREFIX")' '$(basename "$PY_PREFIX")'" > "$CTX/python.tar"
fi
cp "$here/Dockerfile" "$here/../build-opencv5-cuda-nano.sh" "$CTX/"

# --- 2. build the prep image (deps + CUDA + Python + cmake) -------------------
echo "[build] docker build prep image ($IMAGE)"
docker build --platform=linux/arm64 \
  --build-arg PY_PREFIX="$PY_PREFIX" --build-arg PY_VER="$PY_VER" \
  -t "$IMAGE" "$CTX"

# --- 3. run the emulated OpenCV build, emit artifacts to ./out ---------------
#     container-build.sh does the build + robust packaging. The container is kept
#     (not --rm) so artifacts can be `docker cp`-ed out if packaging ever fails.
echo "[build] running OpenCV 5 + CUDA build (WITH_VIDEOIO=$WITH_VIDEOIO, -j$JOBS)"
docker rm -f opencv5build 2>/dev/null || true
docker run --name opencv5build --platform=linux/arm64 \
  -v "$OUT:/out" -v "$here/container-build.sh:/opt/container-build.sh:ro" \
  -e WITH_VIDEOIO="$WITH_VIDEOIO" -e SKIP_SWAP=1 -e JOBS="$JOBS" \
  -e CUDA_ARCH=5.3 -e BUILD_PYTHON=1 \
  -e PYTHON_BIN="$PY_PREFIX/bin/python$PY_VER" \
  -e SRC_DIR=/build \
  "$IMAGE" bash /opt/container-build.sh

echo "[out] artifacts:"; ls -la "$OUT"
[ "$SHIP" = "1" ] || { echo "[done] built. Set SHIP=1 to install onto the Nano."; exit 0; }

# --- 4. ship to the Nano + install (opt-in) ---------------------------------
echo "[ship] copying artifacts to the Nano"
scp "$OUT/opencv5-libs.tgz" "$OUT/cv2-py$PY_VER.tgz" "$NANO:/tmp/"
ssh "$NANO" "PY_PREFIX='$PY_PREFIX' PY_VER='$PY_VER' bash -s" <<'REMOTE'
set -e
TARGET_PY="$PY_PREFIX/bin/python$PY_VER"
SP=$("$TARGET_PY" -c 'import site;print(site.getsitepackages()[0])')
echo "[nano] installing OpenCV libs into /usr/local"
sudo tar xzf /tmp/opencv5-libs.tgz -C /usr/local && sudo ldconfig
echo "[nano] installing cv2 into $SP"
sudo rm -rf "$SP/cv2" "$SP"/cv2*.so
sudo tar xzf "/tmp/cv2-py$PY_VER.tgz" -C "$SP"
"$TARGET_PY" -c 'import cv2; print("cv2", cv2.__version__, "VideoCapture:", hasattr(cv2,"VideoCapture"), "CUDA:", cv2.cuda.getCudaEnabledDeviceCount())'
REMOTE
echo "[done] OpenCV 5 installed on the Nano."
