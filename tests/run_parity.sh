#!/usr/bin/env bash
# ============================================================================
#  run_parity.sh — reproduce the feature-parity report on YOUR OWN hardware.
#
#  Grabs (or takes) a camera frame, runs the OpenCV 5 GPU feature suite and the
#  TensorRT GPU-DNN test against it, and generates a standalone HTML report with
#  YOUR numbers and YOUR frame embedded. The report + images are git-ignored —
#  they never leave your machine unless you share them yourself.
#
#  Everything is parameter-driven (override via env). Two Python interpreters
#  are supported because, on JetPack 4.6, cv2 (built per the parent repo) and
#  the TensorRT binding usually live in different Pythons.
# ============================================================================
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"

CV_PY="${CV_PY:-python3}"                 # interpreter with OpenCV 5 (cv2.cuda)
TRT_PY="${TRT_PY:-python3}"               # interpreter with the tensorrt binding
OUT="${OUT:-$here/artifacts}"            # artifacts + report land here (git-ignored)
ITERS="${ITERS:-10}"
ENGINE="${ENGINE:-}"                       # optional: a .trt engine for the DNN test
# Provide EITHER a saved frame, OR a camera MJPEG URL to grab one from:
FRAME_FILE="${FRAME_FILE:-}"
FRAME_URL="${FRAME_URL:-}"
DEPTH_FILE="${DEPTH_FILE:-}"
DEPTH_URL="${DEPTH_URL:-}"

mkdir -p "$OUT"

# Tip: if you have a live camera service, grab the frame FIRST and stop the
# service before the GPU tests — a 4GB Nano can't run both on the GPU at once.
frame_args=()
[ -n "$FRAME_FILE" ] && frame_args+=(--frame-file "$FRAME_FILE")
[ -n "$FRAME_URL" ]  && frame_args+=(--frame-url "$FRAME_URL")
[ -n "$DEPTH_FILE" ] && frame_args+=(--depth-file "$DEPTH_FILE")
[ -n "$DEPTH_URL" ]  && frame_args+=(--depth-url "$DEPTH_URL")
if [ ${#frame_args[@]} -eq 0 ]; then
  echo "ERROR: give a frame — set FRAME_FILE=path or FRAME_URL=http://host:port/stream.mjpg"; exit 1
fi

echo "== [1/3] OpenCV 5 GPU feature suite =="
LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-} \
  "$CV_PY" "$here/feature_parity_opencv5.py" "${frame_args[@]}" --out "$OUT" --iters "$ITERS" || exit 1

if [ -n "$ENGINE" ]; then
  # the DNN test needs a color frame file; grab-mode saved it as 00_input_color.png
  CF="$FRAME_FILE"; [ -z "$CF" ] && CF="$OUT/00_input_color.png"
  echo "== [2/3] TensorRT GPU-DNN test =="
  PATH="/usr/local/cuda/bin:$PATH" \
    "$TRT_PY" "$here/feature_parity_dnn.py" "$ENGINE" --frame-file "$CF" --out "$OUT" || \
    echo "  (DNN test skipped/failed — check the tensorrt+pycuda interpreter)"
else
  echo "== [2/3] TensorRT GPU-DNN test SKIPPED (set ENGINE=path/to/model.trt to include it) =="
fi

echo "== [3/3] build report =="
"$CV_PY" "$here/generate_report.py" --artifacts "$OUT" --out "$OUT/parity-report.html" || exit 1
echo
echo "Done. Open $OUT/parity-report.html — it is yours, and git-ignored."
