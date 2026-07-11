#!/usr/bin/env bash
# ============================================================================
#  container-build.sh — runs INSIDE the aarch64 builder container.
#  Builds OpenCV 5 + CUDA (+ optional videoio) with the shared build script,
#  then packs the shared libs and the cv2 Python module into /out for shipping.
#
#  Packaging deliberately does NOT abort on a missing optional path (headers,
#  cmake config), so a path that varies by OpenCV version can never stop us
#  before the cv2 module is saved.  ($PY / $PY_VER are exported by the Dockerfile.)
# ============================================================================
/opt/build-opencv5-cuda-nano.sh; rc=$?
if [ "$rc" -ne 0 ]; then echo "BUILD SCRIPT FAILED rc=$rc"; exit "$rc"; fi

SP="$("$PY" -c 'import site;print(site.getsitepackages()[0])')"
echo "[pack] site-packages: $SP"
cd /usr/local

set +e   # optional paths (headers/cmake) vary by version — never abort here
# OpenCV 5 installs to opencv5/ paths, OpenCV 4 to opencv4/ — glob matches either.
tar czhf /out/opencv5-libs.tgz \
    lib/libopencv_*.so* \
    $(ls -d include/opencv* lib/cmake/opencv* 2>/dev/null) \
    $(ls    lib/pkgconfig/opencv*.pc          2>/dev/null)
tar czf  "/out/cv2-py${PY_VER}.tgz" -C "$SP" cv2

echo "[pack] artifacts:"; ls -la /out
"$PY" -c "import cv2; print('BUILT', cv2.__version__, 'VideoCapture', hasattr(cv2,'VideoCapture'), 'CUDA', cv2.cuda.getCudaEnabledDeviceCount())"
