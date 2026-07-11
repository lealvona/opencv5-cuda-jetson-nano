#!/usr/bin/env bash
# ============================================================================
#  run_server.sh — launch the live vision server on a Jetson Nano, safely.
#
#  Starts the TensorRT DNN worker (python3.6) and the main OpenCV-5 server
#  (your cv2 venv) in the recommended low-risk operating mode. Everything is
#  parameter-driven; nothing here can be set in a way that crashes the board —
#  the server's own guardrails are the backstop.
# ============================================================================
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"

CV_PY="${CV_PY:-python3}"   # Python that has OpenCV 5 (override: CV_PY=/path/to/venv/bin/python)
TRT_PY="${TRT_PY:-python3}"                                # Python with tensorrt
ENGINE="${ENGINE:-$HOME/dnn/resnet50_fp16.trt}"          # TensorRT engine for DNN
PORT="${PORT:-8800}"
PIN_CLOCKS="${PIN_CLOCKS:-1}"   # jetson_clocks: pin max clocks (needs adequate power — barrel jack)
FREE_RAM="${FREE_RAM:-1}"                 # 1 = stop heavy GPU/RAM services for headroom
FREE_SERVICES="${FREE_SERVICES:-ollama}"  # space-separated services to stop when FREE_RAM=1 (edit to taste)

echo "[run] pinning performance + freeing headroom"
[ "$FREE_RAM" = "1" ] && sudo systemctl stop $FREE_SERVICES 2>/dev/null || true
# GPU ops need max clocks to beat the CPU; the guardrails keep load bounded.
[ "$PIN_CLOCKS" = "1" ] && sudo jetson_clocks 2>/dev/null || true

# If another GPU-heavy capture node (e.g. a depth-camera pipeline) is running,
# prefer color-only there so it doesn't compete with this server for the GPU.

echo "[run] starting DNN worker (TensorRT, py3.6) on :8781"
( cd "$here" && PATH="/usr/local/cuda/bin:$PATH" "$TRT_PY" dnn_worker.py "$ENGINE" --port 8781 \
    > "$here/worker.log" 2>&1 & echo $! > "$here/.worker.pid" )
sleep 10   # engine deserialization

echo "[run] starting live server (OpenCV 5) on :$PORT"
cd "$here"
LD_LIBRARY_PATH="/usr/local/lib:${LD_LIBRARY_PATH:-}" PORT="$PORT" \
  exec "$CV_PY" live_server.py
