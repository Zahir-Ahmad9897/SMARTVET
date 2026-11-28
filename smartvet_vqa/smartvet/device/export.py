"""ONNX export, INT8 dynamic quantisation and CPU latency (the laptop/desktop number).

Phone numbers must be measured on the phone itself (see docs/v2/device_protocol.md); this
file only produces the artefacts and a desktop-CPU reference.  Estimates are never reported as phone results.
"""
import os, time, numpy as np, torch

class _Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        o = self.m(x); return (o["class_logits"], o["sign_logits"]) if "sign_logits" in o else o["class_logits"]

def export_onnx(model, path, size=320):
    model = model.cpu().eval()
    torch.onnx.export(_Wrap(model), torch.randn(1, 3, size, size), path, opset_version=17,
                      input_names=["image"], dynamic_axes={"image": {0: "b"}})
    return path

def quantise_int8(fp32_path, int8_path):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8); return int8_path

def cpu_latency(path, size=320, runs=50, threads=4):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = np.random.randn(1, 3, size, size).astype(np.float32)
    for _ in range(5): s.run(None, {"image": x})
    t = []
    for _ in range(runs):
        t0 = time.perf_counter(); s.run(None, {"image": x}); t.append((time.perf_counter() - t0) * 1000)
    return {"file": os.path.basename(path), "size_mb": os.path.getsize(path) / 2**20,
            "median_ms": float(np.median(t)), "p90_ms": float(np.percentile(t, 90)), "threads": threads,
            "hardware": "Kaggle CPU (reference only, not a phone)"}

def onnx_agreement(model, onnx_path, loader_x):
    import onnxruntime as ort
    s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]); model = model.cpu().eval()
    with torch.no_grad(): a = _Wrap(model)(loader_x)
    a = (a[0] if isinstance(a, tuple) else a).argmax(1).numpy()
    b = s.run(None, {"image": loader_x.numpy()})[0].argmax(1)
    return float((a == b).mean())
