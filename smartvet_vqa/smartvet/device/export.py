"""ONNX export, INT8 quantisation, and a CPU reference latency that cannot hang.

Latency runs in a separate process with a time limit. Kaggle CPU numbers are a reference only;
target-device numbers must be measured on the device itself (docs/v2/device_protocol.md).
"""
import json, os, subprocess, sys, textwrap
import numpy as np, torch

class _Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        o = self.m(x); return (o["class_logits"], o["sign_logits"]) if "sign_logits" in o else o["class_logits"]

def export_onnx(model, path, size=320):
    model = model.cpu().eval(); x = torch.randn(1, 3, size, size)
    kw = dict(opset_version=17, input_names=["image"], dynamic_axes={"image": {0: "b"}})
    try:
        torch.onnx.export(_Wrap(model), x, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(_Wrap(model), x, path, **kw)
    return path

def quantise_int8(fp32_path, int8_path):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8); return int8_path

_LAT = textwrap.dedent("""
    import sys, time, json, numpy as np, onnxruntime as ort
    path, size, runs, threads = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = np.random.randn(1, 3, size, size).astype(np.float32)
    for _ in range(3): s.run(None, {"image": x})
    t = []
    for _ in range(runs):
        t0 = time.perf_counter(); s.run(None, {"image": x}); t.append((time.perf_counter() - t0) * 1000)
    print(json.dumps({"median_ms": float(np.median(t)), "p90_ms": float(np.percentile(t, 90))}))
""")

def cpu_latency(path, size=320, runs=20, threads=4, timeout=180):
    out = {"file": os.path.basename(path), "size_mb": round(os.path.getsize(path) / 2**20, 2),
           "threads": threads, "hardware": "Kaggle CPU (reference only)"}
    try:
        r = subprocess.run([sys.executable, "-c", _LAT, path, str(size), str(runs), str(threads)],
                           capture_output=True, text=True, timeout=timeout)
        out.update(json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.stderr[-300:]})
    except subprocess.TimeoutExpired:
        out["error"] = f"timed out after {timeout}s (slow INT8 kernels on this CPU)"
    return out

def onnx_agreement(model, onnx_path, xb, timeout=180):
    """Fraction of images where ONNX and PyTorch give the same class (run in a subprocess with a time limit)."""
    model = model.cpu().eval()
    with torch.no_grad():
        a = _Wrap(model)(xb); a = (a[0] if isinstance(a, tuple) else a).argmax(1).numpy()
    np.save("/tmp/xb.npy", xb.numpy())
    code = ("import sys,numpy as np,onnxruntime as ort;s=ort.InferenceSession(sys.argv[1],providers=['CPUExecutionProvider']);"
            "x=np.load('/tmp/xb.npy');print(' '.join(map(str,s.run(None,{'image':x})[0].argmax(1))))")
    try:
        r = subprocess.run([sys.executable, "-c", code, onnx_path], capture_output=True, text=True, timeout=timeout)
        b = np.array(r.stdout.split(), dtype=int)
        return float((a == b).mean()) if len(b) == len(a) else None
    except subprocess.TimeoutExpired:
        return None
