#!/usr/bin/env bash
# ============================================================================
#  build-opencv5-cuda-nano.sh
#
#  Build OpenCV 5.x WITH CUDA on the original NVIDIA Jetson Nano
#  (JetPack 4.6 / L4T R32.7 / CUDA 10.2 / Ubuntu 18.04 / gcc 7.5).
#
#  This is the combination the internet says is impossible. It isn't.
#  The trick: compile the C++ HOST side as C++17 (gcc 7.5 supports it) while
#  forcing the CUDA DEVICE side to C++14 (nvcc 10.2's maximum). OpenCV 5's
#  .cu device code is C++14-clean enough to compile with no source changes.
#
#  Fully self-contained and parameter-driven — no hardcoded paths, users, or
#  hosts. Override any UPPERCASE var via the environment.
#
#  License: MIT. Prior art for OpenCV 4.x on Jetson: Qengineering's
#  Install-OpenCV-Jetson-Nano (this project is the OpenCV 5 successor).
# ============================================================================
set -euo pipefail

# ---- Tunables (override via env) -------------------------------------------
OPENCV_BRANCH="${OPENCV_BRANCH:-5.x}"        # git branch/tag of opencv + opencv_contrib
CUDA_ARCH="${CUDA_ARCH:-5.3}"                # Jetson Nano GPU = Maxwell, sm_53
JOBS="${JOBS:-2}"                            # KEEP LOW. A 4GB Nano OOM-freezes above -j2.
SRC_DIR="${SRC_DIR:-$HOME/opencv5-build}"    # where sources + build tree live
SWAP_GB="${SWAP_GB:-8}"                       # temp swap; the Nano cannot build OpenCV without it
SWAP_FILE="${SWAP_FILE:-/var/opencv5.swap}"
BUILD_PYTHON="${BUILD_PYTHON:-1}"            # 1 = build cv2 bindings for $PYTHON_BIN
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || true)}"  # interpreter to bind cv2 into
# Modules: image-processing + the cv::cuda GPU set. The OpenCV 5 native DNN
# engine has no GPU backend on the Nano (CUDA 10.2 blocks the ONNX-Runtime EP),
# so DNN is intentionally omitted here; add it if you only want CPU DNN.
BUILD_LIST="${BUILD_LIST:-core,imgproc,imgcodecs,calib3d,features2d,video,python3,cudev,cudaarithm,cudaimgproc,cudafilters,cudawarping}"

log() { printf '\n\033[1;36m[opencv5-nano] %s\033[0m\n' "$*"; }

# ---- 0. sanity -------------------------------------------------------------
[ -x /usr/local/cuda/bin/nvcc ] || { echo "ERROR: nvcc not found at /usr/local/cuda/bin"; exit 1; }
export PATH="/usr/local/cuda/bin:$PATH"
export CUDACXX="/usr/local/cuda/bin/nvcc"
log "CUDA: $(nvcc --version | grep -oE 'release [0-9.]+')  |  GPU arch: sm_${CUDA_ARCH//./}"

# ---- 1. swap (or the build OOM-freezes the board) --------------------------
if ! swapon --show 2>/dev/null | grep -q "$SWAP_FILE"; then
  log "Creating ${SWAP_GB}G swap at $SWAP_FILE (temporary; remove when done)"
  sudo fallocate -l "${SWAP_GB}G" "$SWAP_FILE" 2>/dev/null \
    || sudo dd if=/dev/zero of="$SWAP_FILE" bs=1M count=$((SWAP_GB*1024)) status=none
  sudo chmod 600 "$SWAP_FILE"; sudo mkswap "$SWAP_FILE" >/dev/null; sudo swapon "$SWAP_FILE"
fi
free -h | awk '/Swap:/{print "  swap total: "$2}'

# ---- 2. build deps + a modern CMake (Nano ships 3.10; OpenCV 5 needs >=3.13)-
log "Installing build dependencies"
sudo apt-get update -q
sudo apt-get install -y -q build-essential git pkg-config python3-pip \
  libgtk-3-dev libavcodec-dev libavformat-dev libswscale-dev libv4l-dev \
  libjpeg-dev libpng-dev libtiff-dev gfortran libatlas-base-dev

CMAKE="$(command -v cmake || true)"
if ! "$CMAKE" --version 2>/dev/null | head -1 | grep -qE '3\.(1[3-9]|[2-9][0-9])|[4-9]\.'; then
  log "Installing a modern CMake into a local venv (system CMake too old)"
  python3 -m venv "$SRC_DIR/.tools" 2>/dev/null || true
  "$SRC_DIR/.tools/bin/pip" -q install --upgrade pip "cmake>=3.20" ninja
  CMAKE="$SRC_DIR/.tools/bin/cmake"; NINJA="$SRC_DIR/.tools/bin/ninja"
else
  NINJA="$(command -v ninja || echo ninja)"
fi
mkdir -p "$SRC_DIR"; log "CMake: $("$CMAKE" --version | head -1)"

# ---- 3. sources ------------------------------------------------------------
cd "$SRC_DIR"
[ -d opencv ]         || git clone --depth 1 --branch "$OPENCV_BRANCH" https://github.com/opencv/opencv.git
[ -d opencv_contrib ] || git clone --depth 1 --branch "$OPENCV_BRANCH" https://github.com/opencv/opencv_contrib.git

# ---- 4. python binding target (auto-derived; no hardcoded paths) -----------
PY_ARGS=()
if [ "$BUILD_PYTHON" = "1" ] && [ -n "$PYTHON_BIN" ]; then
  PY_INC="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
  PY_LIBDIR="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
  PY_LDVER="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_config_var("LDVERSION"))')"
  PY_LIB="$PY_LIBDIR/libpython${PY_LDVER}.so"
  PY_NUMPY="$("$PYTHON_BIN" -c 'import numpy; print(numpy.get_include())' 2>/dev/null || true)"
  PY_SITE="$("$PYTHON_BIN" -c 'import site; print(site.getsitepackages()[0])')"
  if [ -z "$PY_NUMPY" ]; then echo "ERROR: numpy not installed in $PYTHON_BIN"; exit 1; fi
  # OpenCV's FindPythonInterp caches the wrong (system) python if you reconfigure
  # in place — always configure a FRESH build dir, and pin every python var.
  PY_ARGS=(
    -DBUILD_opencv_python3=ON
    -DPYTHON_DEFAULT_EXECUTABLE="$PYTHON_BIN"
    -DPYTHON3_EXECUTABLE="$PYTHON_BIN"
    -DPYTHON3_INCLUDE_PATH="$PY_INC"
    -DPYTHON3_LIBRARY="$PY_LIB"
    -DPYTHON3_NUMPY_INCLUDE_DIRS="$PY_NUMPY"
    -DPYTHON3_PACKAGES_PATH="$PY_SITE"
  )
  log "cv2 bindings -> $("$PYTHON_BIN" --version 2>&1)  (site: $PY_SITE)"
fi

# ---- 5. configure: HOST C++17 (gcc) + DEVICE C++14 (nvcc 10.2) --------------
rm -rf "$SRC_DIR/build"; mkdir -p "$SRC_DIR/build"
log "Configuring (host C++17 / CUDA device C++14 / arch ${CUDA_ARCH})"
"$CMAKE" -S "$SRC_DIR/opencv" -B "$SRC_DIR/build" -GNinja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_BUILD_TYPE=Release \
  -DOPENCV_EXTRA_MODULES_PATH="$SRC_DIR/opencv_contrib/modules" \
  -DBUILD_LIST="$BUILD_LIST" \
  -DWITH_CUDA=ON \
  -DCUDA_ARCH_BIN="$CUDA_ARCH" -DCUDA_ARCH_PTX= \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CXX_STANDARD=17 \
  -DCMAKE_CUDA_STANDARD=14 \
  -DWITH_CUDNN=OFF \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF \
  "${PY_ARGS[@]}"

# ---- 6. build + install ----------------------------------------------------
log "Building with -j${JOBS} (this takes ~1-2h on the Nano; do not raise JOBS)"
cd "$SRC_DIR/build"
nice -n 10 "$NINJA" -j"$JOBS"
sudo "$NINJA" install
sudo ldconfig

log "DONE. Verify:  $PYTHON_BIN -c 'import cv2; print(cv2.__version__, cv2.cuda.getCudaEnabledDeviceCount())'"
log "Remove the temporary swap when finished:  sudo swapoff $SWAP_FILE && sudo rm -f $SWAP_FILE"
