"""ONNX export, INT8 quantisation, and a CPU reference latency that cannot hang.

Latency runs in a separate process with a time limit. Kaggle CPU numbers are a reference only;
target-device numbers must be measured on the device itself (docs/design/device_protocol.md).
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

class AppModel(torch.nn.Module):
    """One encoder + its heads for the app. image (1,3,S,S), ImageNet-normalised -> class_logits (1,H,3), gate (1,H).
    Flip-TTA inside: image and mirror go through the encoder as ONE batch; head outputs are averaged (same as the notebook)."""
    def __init__(self, enc, heads): super().__init__(); self.enc, self.heads = enc, torch.nn.ModuleList(heads)
    def forward(self, x):
        t0, t1 = self.enc(torch.cat([x, torch.flip(x, dims=[3])], 0)).chunk(2, 0)
        L, G = [], []
        for h in self.heads:
            a, b = h(t0), h(t1)
            L.append((a["class_logits"] + b["class_logits"]) / 2); G.append((a["gate_logit"] + b["gate_logit"]) / 2)
        return torch.stack(L, 1), torch.stack(G, 1)

_PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # folder holding 'smartvet'
_EXPORT = textwrap.dedent("""
    import sys, torch
    src, dst, size, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    m = torch.load(src, weights_only=False).eval(); x = torch.randn(1, 3, size, size)
    names = dict(input_names=["image"], output_names=["class_logits", "gate"])
    with torch.no_grad():
        if mode == "legacy": torch.onnx.export(m, (x,), dst, dynamo=False, opset_version=17, **names)
        else: torch.onnx.export(m, (x,), dst, dynamo=True, opset_version=18, **names)
""")
_QUANT = textwrap.dedent("""
    import sys
    from onnxruntime.quantization import quantize_dynamic, QuantType
    src, dst, pre, mode = sys.argv[1:5]
    from onnxruntime.quantization.shape_inference import quant_pre_process
    quant_pre_process(src, pre, skip_symbolic_shape=True)
    kw = {"op_types_to_quantize": ["MatMul", "Gemm"]} if mode == "matmul_only" else {}
    quantize_dynamic(pre, dst, weight_type=QuantType.QInt8, **kw)
""")
_RUN = textwrap.dedent("""
    import sys, numpy as np, onnxruntime as ort
    s = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]); x = np.load(sys.argv[2]); L, G = [], []
    for i in range(len(x)):
        l, g = s.run(["class_logits", "gate"], {"image": x[i:i + 1]}); L.append(l); G.append(g)
    np.savez(sys.argv[3], L=np.concatenate(L), G=np.concatenate(G))
""")

def _sub(code, args, timeout):
    """Run code in a separate Python process with a time limit. Returns (ok, message)."""
    env = {**os.environ, "PYTHONPATH": _PKG + os.pathsep + os.environ.get("PYTHONPATH", "")}
    try:
        r = subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True, timeout=timeout, env=env)
        return r.returncode == 0, r.stderr[-400:]
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout}s"

def export_safe(model, path, size, timeout=900, log=print):
    """ONNX export that cannot hang the notebook: separate process + time limit; legacy exporter, then torch.export."""
    import time
    src = path + ".pt"; torch.save(model.cpu().eval(), src)
    for mode in ["legacy", "dynamo"]:
        if os.path.exists(path): os.remove(path)
        t0 = time.time(); ok, msg = _sub(_EXPORT, [src, path, size, mode], timeout)
        ok = ok and os.path.exists(path)
        log(f"  export ({mode}): {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f}s" + ("" if ok else f" | {msg}"))
        if ok: os.remove(src); return path, mode
    return None, "failed"

def quantise_safe(fp32_path, int8_path, timeout=600, log=print):
    """Dynamic INT8 with ORT pre-processing (fixes 'Expected ... to be an initializer'); fallback: MatMul/Gemm only."""
    import time
    for mode in ["all_ops", "matmul_only"]:
        if os.path.exists(int8_path): os.remove(int8_path)
        t0 = time.time(); ok, msg = _sub(_QUANT, [fp32_path, int8_path, int8_path + ".pre.onnx", mode], timeout)
        ok = ok and os.path.exists(int8_path)
        log(f"  INT8 ({mode}): {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f}s" + ("" if ok else f" | {msg}"))
        if ok: return int8_path, mode
    return None, "failed"

def run_onnx(path, x, timeout=900):
    """Run an exported AppModel on x (N,3,S,S) float32, one image at a time, in a separate process.
    Returns ((L, G), '') or (None, error message)."""
    np.save("/tmp/app_x.npy", np.asarray(x, np.float32))
    ok, msg = _sub(_RUN, [path, "/tmp/app_x.npy", "/tmp/app_out.npz"], timeout)
    if not ok: return None, msg
    z = np.load("/tmp/app_out.npz"); return (z["L"], z["G"]), ""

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
