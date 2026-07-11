#!/usr/bin/env bash
# ============================================================================
#  install-prebuilt.sh — install the prebuilt OpenCV 5.1 + CUDA 10.2 binaries
#  (from this repo's GitHub Release) onto a Jetson Nano running JetPack 4.x.
#
#    * libs  -> /usr/local        (the C++ libraries; usable from any language)
#    * cv2   -> your Python's site-packages   (Python module; Python 3.9 build)
#
#  Requires: a Jetson Nano (aarch64) with JetPack 4.x = CUDA 10.2 / cuDNN 8.
#  The cv2 module matches CPython 3.9 only; the C++ libs work regardless.
#
#  Usage (run in the folder holding the downloaded release assets):
#     sudo ./install-prebuilt.sh                 # C++ libs only
#     PY=python3.9 ./install-prebuilt.sh         # libs + cv2 for that interpreter
#     PY=$HOME/venv/bin/python ./install-prebuilt.sh
# ============================================================================
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
LIBS="$(ls "$here"/opencv-*-libs.tgz 2>/dev/null | head -1 || true)"
CV2="$(ls "$here"/opencv-*-cv2-python3.9.tgz 2>/dev/null | head -1 || true)"
[ -n "$LIBS" ] || { echo "ERROR: opencv-*-libs.tgz not found next to this script."; exit 1; }

echo "[1/2] installing OpenCV libraries -> /usr/local"
sudo tar xzf "$LIBS" -C /usr/local
sudo ldconfig

PY="${PY:-}"
if [ -n "$PY" ] && [ -n "$CV2" ]; then
  command -v "$PY" >/dev/null 2>&1 || { echo "ERROR: PY=$PY not found"; exit 1; }
  SP="$("$PY" -c 'import site;print(site.getsitepackages()[0])')"
  echo "[2/2] installing cv2 -> $SP   (for $PY)"
  sudo rm -rf "$SP/cv2" "$SP"/cv2*.so
  sudo tar xzf "$CV2" -C "$SP"
  "$PY" -c 'import cv2; print("OK: cv2", cv2.__version__, "| VideoCapture:", hasattr(cv2,"VideoCapture"), "| CUDA devices:", cv2.cuda.getCudaEnabledDeviceCount())'
else
  echo "[2/2] cv2 skipped — set PY=python3.9 (or a venv python) to install the Python module"
fi
echo "[done]"
