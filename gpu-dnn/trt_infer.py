#!/usr/bin/env python3
"""
GPU DNN inference on the Jetson Nano via TensorRT (CUDA 10.2 / Maxwell sm_53).

Replaces the GPU-DNN capability OpenCV 5's engine cannot provide on this board.
Loads a serialized TensorRT engine, runs inference with pycuda-managed GPU
buffers. Runs under system python3.6 (where the JetPack tensorrt binding lives).

Usage:
  python3 trt_infer.py <engine.trt> [--bench N] [--image URL_or_path]
"""
import sys, time, argparse
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401  (initializes CUDA context)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class TRTInfer:
    """Minimal, reusable TensorRT inference wrapper (explicit-batch or implicit)."""

    def __init__(self, engine_path):
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.bindings, self.inputs, self.outputs = [], [], []
        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self.bindings.append(int(dev))
            rec = {"host": host, "dev": dev, "shape": shape, "name": self.engine.get_binding_name(i)}
            (self.inputs if self.engine.binding_is_input(i) else self.outputs).append(rec)
        self.in0 = self.inputs[0]
        print("engine: in=%s%s  out=%s%s" % (
            self.in0["name"], self.in0["shape"],
            self.outputs[0]["name"], self.outputs[0]["shape"]))

    def infer(self, x):
        np.copyto(self.in0["host"], np.ascontiguousarray(x, dtype=self.in0["host"].dtype).ravel())
        cuda.memcpy_htod_async(self.in0["dev"], self.in0["host"], self.stream)
        self.ctx.execute_async_v2(self.bindings, self.stream.handle)
        for o in self.outputs:
            cuda.memcpy_dtoh_async(o["host"], o["dev"], self.stream)
        self.stream.synchronize()
        return [o["host"].reshape(o["shape"]).copy() for o in self.outputs]


def preprocess(img_bgr, size=224):
    """CPU preprocessing (light): resize + CHW + ImageNet normalize. The heavy
    work is the DNN itself, which runs on the GPU."""
    import cv2
    img = cv2.resize(img_bgr, (size, size)).astype(np.float32)[:, :, ::-1] / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    img = (img - mean) / std
    return np.transpose(img, (2, 0, 1))[None]  # NCHW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("--bench", type=int, default=100, help="benchmark iterations")
    ap.add_argument("--image", default=None, help="path/URL to classify (optional)")
    args = ap.parse_args()

    m = TRTInfer(args.engine)

    # --- benchmark pure GPU inference throughput (no engine build) ---
    dummy = np.random.rand(*m.in0["shape"]).astype(np.float32)
    for _ in range(10):
        m.infer(dummy)  # warmup
    t0 = time.time()
    for _ in range(args.bench):
        m.infer(dummy)
    dt = time.time() - t0
    print("BENCHMARK: %d infers in %.2fs -> %.1f fps, %.2f ms/infer (GPU)" % (
        args.bench, dt, args.bench / dt, 1000 * dt / args.bench))

    # --- classify a real image if given ---
    if args.image:
        import cv2, urllib.request
        if args.image.startswith("http"):
            raw = np.frombuffer(urllib.request.urlopen(args.image, timeout=10).read(), np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(args.image)
        out = m.infer(preprocess(img))[0].ravel()
        top = out.argsort()[-5:][::-1]
        print("TOP-5 ImageNet class ids:", [(int(i), round(float(out[i]), 3)) for i in top])


if __name__ == "__main__":
    main()
