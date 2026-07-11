# ============================================================================
#  Cross-build OpenCV 5 + CUDA for the Jetson Nano on any x86_64 host, via
#  qemu-aarch64 emulation. Produces aarch64 + CUDA binaries plus a cv2 module for
#  the Nano's Python — no need to compile on the 4 GB Nano itself (no -j2 RAM cap,
#  no brownout risk).
#
#  The builder is made an EXACT match to the Nano by copying the Nano's own CUDA
#  toolkit + Python into the image (staged by build-and-ship.sh as cuda.tar /
#  python.tar). Base = NVIDIA L4T r32.7 aarch64 rootfs (Ubuntu 18.04 = the Nano's
#  userspace).
# ============================================================================
FROM --platform=linux/arm64 nvcr.io/nvidia/l4t-base:r32.7.1

# Which Python (AS IT EXISTS ON YOUR NANO) to build cv2 for. CPython bakes this
# prefix into its build, so we recreate the exact same path here. Set by
# build-and-ship.sh from your PY_PREFIX / PY_VER (e.g. /usr + 3.6, or a pyenv path).
ARG PY_PREFIX=/opt/python
ARG PY_VER=3.9
ENV DEBIAN_FRONTEND=noninteractive

# 1) build deps (+ gstreamer dev for videoio, + sudo which the build script uses)
RUN apt-get update && apt-get install -y --no-install-recommends \
      sudo build-essential git pkg-config ca-certificates \
      libgtk-3-dev libavcodec-dev libavformat-dev libswscale-dev libv4l-dev \
      libjpeg-dev libpng-dev libtiff-dev gfortran libatlas-base-dev \
      libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
      python3 python3-pip \
 && rm -rf /var/lib/apt/lists/*

# 2) the Nano's own CUDA toolkit (exact nvcc + libs match)
COPY cuda.tar /tmp/cuda.tar
RUN tar xf /tmp/cuda.tar -C /usr/local && rm /tmp/cuda.tar \
 && ln -sfn "$(ls -d /usr/local/cuda-* | head -1)" /usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH} CUDACXX=/usr/local/cuda/bin/nvcc

# 3) the Nano's own Python (recreated at its exact prefix) + matching numpy, and
#    a modern cmake/ninja via THAT Python's pip (the container's system py3.6 pip
#    is too old and tries to build cmake from source).
COPY python.tar /tmp/python.tar
RUN mkdir -p "$(dirname "$PY_PREFIX")" \
 && tar xf /tmp/python.tar -C "$(dirname "$PY_PREFIX")" && rm /tmp/python.tar
ENV PY_VER=${PY_VER}
ENV PY=${PY_PREFIX}/bin/python${PY_VER}
ENV PATH=${PY_PREFIX}/bin:${PATH}
ENV LD_LIBRARY_PATH=${PY_PREFIX}/lib:/usr/local/cuda/lib64
RUN "$PY" -m pip install --no-cache-dir --upgrade pip \
 && "$PY" -m pip install --no-cache-dir numpy==1.26.4 "cmake>=3.20" ninja

# 4) the (unmodified, shared) build script
COPY build-opencv5-cuda-nano.sh /opt/build-opencv5-cuda-nano.sh
RUN chmod +x /opt/build-opencv5-cuda-nano.sh

WORKDIR /build
# The OpenCV compile itself is run via `docker run` (see build-and-ship.sh /
# container-build.sh) so it is iterable and monitorable, not baked into a layer.
