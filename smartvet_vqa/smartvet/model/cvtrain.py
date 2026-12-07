"""Full fine-tuning of standard image classifiers for the evaluation paper (notebook 08).

Design for two GPUs: images are cached once as uint8 (data/cache.py). A job copies its training images to the GPU and
augments there, so the CPU is not the bottleneck. One worker process per GPU takes jobs from a shared queue
(a lock file per job), saves the result of each job as <id>.npz + <id>.json, and skips jobs that are already saved.

  python -m smartvet.model.cvtrain --work DIR                 worker (the launcher sets CUDA_VISIBLE_DEVICES)
  python -m smartvet.model.cvtrain --work DIR --profile       size / speed table of the models

No model selection: fixed number of epochs, last weights, same recipe for every split. Nothing is tuned on test photos.
"""
import argparse, json, math, os, subprocess, sys, time, traceback
import numpy as np, torch, torch.nn.functional as F

MODELS = {   # timm weights (ImageNet-1k), learning rate for AdamW, stochastic depth
    "efficientnet_b0": {"timm": "efficientnet_b0.ra_in1k", "lr": 5e-4, "drop_path": 0.1},
    "resnet50": {"timm": "resnet50.a1_in1k", "lr": 3e-4, "drop_path": 0.0},
    "convnext_tiny": {"timm": "convnext_tiny.fb_in1k", "lr": 1e-4, "drop_path": 0.1},
    "mobilenetv4_m": {"timm": "mobilenetv4_conv_medium.e500_r256_in1k", "lr": 5e-4, "drop_path": 0.0},
    "deit_small": {"timm": "deit_small_patch16_224.fb_in1k", "lr": 5e-5, "drop_path": 0.1},
}
DEFAULT_CFG = {"n_cls": 3, "epochs": 12, "bs": 32, "size": 224, "wd": 0.05, "label_smoothing": 0.1, "pretrained": True}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CONTROLS = ["no_colour", "lowres_8x8", "patch_shuffle", "centre_hidden", "border_hidden"]

def _norm(x):
    m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1); s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s

def gpu_train_batch(xb, size, gen):
    """uint8 (B, H, W, 3) on the device -> float (B, 3, size, size).
    Random resized crop (area 0.35-1, ratio 3/4-4/3), mirror, brightness and contrast +-20%. No rotation."""
    B, dev = xb.size(0), xb.device
    x = xb.permute(0, 3, 1, 2).float() / 255
    u = lambda lo, hi: torch.empty(B, device=dev).uniform_(lo, hi, generator=gen)
    area, r = u(0.35, 1.0), torch.exp(u(math.log(3 / 4), math.log(4 / 3)))
    sx, sy = torch.sqrt(area * r).clamp(max=1.0), torch.sqrt(area / r).clamp(max=1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = sx * (1 - 2 * (u(0, 1) < 0.5).float()); theta[:, 0, 2] = u(-1, 1) * (1 - sx)
    theta[:, 1, 1] = sy; theta[:, 1, 2] = u(-1, 1) * (1 - sy)
    x = F.grid_sample(x, F.affine_grid(theta, (B, 3, size, size), align_corners=False), mode="bilinear",
                      padding_mode="reflection", align_corners=False)
    b, c = u(0.8, 1.2).view(B, 1, 1, 1), u(0.8, 1.2).view(B, 1, 1, 1)
    m = x.mean((1, 2, 3), keepdim=True)
    return _norm((((x - m) * c + m) * b).clamp(0, 1))

def apply_control(x, name):
    """Test-time image controls on a float batch in [0, 1], shape (B, 3, S, S)."""
    B, _, S, _ = x.shape
    if name == "no_colour": return x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
    if name == "lowres_8x8": return F.interpolate(F.adaptive_avg_pool2d(x, 8), size=S, mode="bilinear", align_corners=False)
    if name == "patch_shuffle":                                # 7 x 7 blocks in one fixed random order: texture kept, shape lost
        g = 7; p = S // g; x = x[:, :, :g * p, :g * p]
        perm = torch.randperm(g * g, generator=torch.Generator().manual_seed(0)).to(x.device)
        t = x.reshape(B, 3, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(B, g * g, 3, p, p)[:, perm]
        x = t.reshape(B, g, g, 3, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, 3, g * p, g * p)
        return F.interpolate(x, size=S, mode="bilinear", align_corners=False) if g * p != S else x
    a = int(round(S * (1 - 0.5 ** 0.5) / 2)); mean = x.mean((2, 3), keepdim=True).expand_as(x)
    inner = torch.zeros(1, 1, S, S, dtype=torch.bool, device=x.device); inner[:, :, a:S - a, a:S - a] = True   # centre = 50% of the area
    if name == "centre_hidden": return torch.where(inner, mean, x)
    if name == "border_hidden": return torch.where(inner, x, mean)
    raise ValueError(name)

def gpu_eval_batch(xb, size, control=None):
    x = xb.permute(0, 3, 1, 2).float() / 255; o = (x.size(-1) - size) // 2
    x = x[:, :, o:o + size, o:o + size]
    return _norm(apply_control(x, control) if control else x)

def build_model(name, n_cls=3, pretrained=True):
    import timm
    c = MODELS[name]; kw = {"drop_path_rate": c["drop_path"]} if c.get("drop_path") else {}
    return timm.create_model(c["timm"], pretrained=pretrained, num_classes=n_cls, **kw)

def seed_all(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

@torch.no_grad()
def predict(model, cache, idx, size, dev, control=None, bs=128):
    """Class probabilities (float16, n x n_cls) for the cache rows idx."""
    model.eval(); cuda = dev.startswith("cuda"); out = []
    for s in range(0, len(idx), bs):
        xb = torch.from_numpy(np.ascontiguousarray(cache[np.asarray(idx[s:s + bs])])).to(dev)
        x = gpu_eval_batch(xb, size, control)
        if cuda: x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda" if cuda else "cpu", enabled=cuda):
            out.append(model(x).float().softmax(1).cpu())
    return torch.cat(out).numpy().astype(np.float16) if out else np.zeros((0, 3), np.float16)

def run_job(job, cache, y, sets, out_dir, dev, cfg):
    """Trains one model on sets[job['train']], predicts every set in job['evals'], saves <id>.npz and <id>.json."""
    t0 = time.time(); seed_all(job["seed"]); cuda = dev.startswith("cuda")
    size, bs, E = cfg["size"], cfg["bs"], int(job.get("epochs", cfg["epochs"]))
    model = build_model(job["model"], cfg["n_cls"], cfg.get("pretrained", True)).to(dev)
    if cuda:
        model = model.to(memory_format=torch.channels_last); torch.cuda.reset_peak_memory_stats()
    tr = np.sort(np.asarray(sets[job["train"]]))
    X = torch.from_numpy(np.ascontiguousarray(cache[tr])).to(dev); Y = torch.from_numpy(np.asarray(y)[tr]).long().to(dev)
    n = len(X); spe = max(1, n // bs); total = E * spe
    opt = torch.optim.AdamW(model.parameters(), lr=MODELS[job["model"]]["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / spe) * 0.5 * (1 + math.cos(math.pi * min(1.0, k / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    gen = torch.Generator(device=dev); gen.manual_seed(int(job["seed"]))
    hist, t_train = [], time.time()
    for ep in range(E):
        model.train(); perm = torch.randperm(n, device=dev, generator=gen); tot = acc = 0.0
        for b in range(spe):
            i = perm[b * bs:(b + 1) * bs]; x = gpu_train_batch(X[i], size, gen)
            if cuda: x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda" if cuda else "cpu", enabled=cuda):
                out = model(x)
            loss = F.cross_entropy(out.float(), Y[i], label_smoothing=cfg["label_smoothing"])
            if not torch.isfinite(loss): raise RuntimeError(f"loss is not finite at epoch {ep + 1}")
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); acc += (out.argmax(1) == Y[i]).float().mean().item()
        hist.append({"epoch": ep + 1, "loss": tot / spe, "train_acc": acc / spe})
    t_train = time.time() - t_train
    del X; res = {}
    for name, key in job["evals"].items():
        idx = np.asarray(sets[key]); res[name + "_idx"] = idx.astype(np.int32); res[name + "_prob"] = predict(model, cache, idx, size, dev)
    for c in job.get("controls", []):
        res["ctrl_" + c] = predict(model, cache, np.asarray(sets[job["evals"]["test"]]), size, dev, control=c)
    meta = {**job, "train_n": int(n), "epochs": E, "hist": hist, "train_s": t_train, "total_s": time.time() - t0,
            "train_img_per_s": E * spe * bs / max(t_train, 1e-9), "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else 0.0,
            "device": torch.cuda.get_device_name(0) if cuda else "cpu", "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "timm": MODELS[job["model"]]["timm"], "lr": MODELS[job["model"]]["lr"], "torch": torch.__version__}
    base = os.path.join(out_dir, job["id"])
    json.dump(meta, open(base + ".json", "w"))
    np.savez_compressed(base + ".tmp.npz", **res); os.replace(base + ".tmp.npz", base + ".npz")    # .npz present = job done
    return meta

def _claim(path):
    try: os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); return True
    except FileExistsError: return False

def worker(work, deadline=None, jobs_file="jobs.json", runs=None):
    """Runs every job that is not done and not claimed by the other worker, until the list ends or the deadline passes."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2); torch.backends.cudnn.benchmark = True
    cfg = {**DEFAULT_CFG, **json.load(open(os.path.join(work, "config.json")))}
    jobs = json.load(open(os.path.join(work, jobs_file)))
    z = np.load(os.path.join(work, "sets.npz")); sets = {k: z[k] for k in z.files}
    cache = np.load(os.path.join(work, "cache.npy"), mmap_mode="r"); y = np.load(os.path.join(work, "labels.npy"))
    runs = runs or os.path.join(work, "runs"); os.makedirs(runs, exist_ok=True)
    print(f"worker gpu={os.environ.get('CUDA_VISIBLE_DEVICES', '')} dev={dev} jobs={len(jobs)}", flush=True)
    for job in jobs:
        if deadline and time.time() > deadline: print("deadline reached, stopping", flush=True); break
        base = os.path.join(runs, job["id"])
        if os.path.exists(base + ".npz") or not _claim(base + ".lock"): continue
        try:
            m = run_job(job, cache, y, sets, runs, dev, cfg)
            print(f"done {job['id']} {m['total_s']:.0f}s loss={m['hist'][-1]['loss']:.3f} train_acc={m['hist'][-1]['train_acc']:.3f}", flush=True)
        except Exception:
            open(base + ".err", "w").write(traceback.format_exc()); print("FAILED", job["id"], flush=True); traceback.print_exc()
        if dev == "cuda": torch.cuda.empty_cache()

def launch(work, gpus, deadline=None, jobs_file="jobs.json", runs=None, tick=60, on_tick=None, cwd=None):
    """Starts one worker process per GPU (gpus = list of GPU numbers; [] = one CPU worker) and waits for them.
    Every `tick` seconds: appends the GPU load to <work>/gpu_util.csv and calls on_tick(done, failed)."""
    runs = runs or os.path.join(work, "runs"); os.makedirs(runs, exist_ok=True)
    for f in os.listdir(runs):                                 # leftovers of a stopped session must not block the jobs
        if f.endswith(".lock") or f.endswith(".tmp.npz") or f.endswith(".err"): os.remove(os.path.join(runs, f))
    procs = []
    for g in (gpus or [""]):
        cmd = [sys.executable, "-m", "smartvet.model.cvtrain", "--work", work, "--jobs", jobs_file, "--runs", runs]
        if deadline: cmd += ["--deadline", str(deadline)]
        log = open(os.path.join(work, f"worker_{'cpu' if g == '' else g}_{jobs_file.replace('.json', '')}.log"), "w")
        procs.append(subprocess.Popen(cmd, cwd=cwd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}, stdout=log, stderr=subprocess.STDOUT))
    count = lambda ext: len([f for f in os.listdir(runs) if f.endswith(ext) and not f.endswith(".tmp.npz")])
    alive = lambda: any(p.poll() is None for p in procs)
    while alive():
        t_end = time.time() + tick
        while time.time() < t_end and alive(): time.sleep(1)
        if gpus:
            try:
                q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
                with open(os.path.join(work, "gpu_util.csv"), "a") as f:
                    for line in q: print(f"{time.time():.0f},{line.replace(' ', '')}", file=f)
            except Exception: pass
        if on_tick: on_tick(count(".npz"), count(".err"))
    return [p.returncode for p in procs]

@torch.no_grad()
def profile(names, size=224, n_cls=3):
    """Size and speed of each model: parameters, weights size, GFLOPs, GPU and CPU time per image (this machine, not a phone)."""
    rows = []; cuda = torch.cuda.is_available()
    for name in names:
        m = build_model(name, n_cls, pretrained=False).eval(); x1 = torch.randn(1, 3, size, size)
        r = {"model": name, "timm": MODELS[name]["timm"], "input_px": size, "params_M": sum(p.numel() for p in m.parameters()) / 1e6}
        r["weights_mb_fp32"] = r["params_M"] * 4 * 1e6 / 2 ** 20
        try:
            import logging
            from fvcore.nn import FlopCountAnalysis
            logging.getLogger("fvcore").setLevel(logging.ERROR)
            fa = FlopCountAnalysis(m, x1); fa.unsupported_ops_warnings(False); fa.uncalled_modules_warnings(False)
            r["gflops"] = fa.total() / 1e9
        except Exception as e:
            r["gflops"] = float("nan"); print("GFLOPs not measured for", name, ":", type(e).__name__)
        for th in [1, 4]:
            torch.set_num_threads(th); m(x1); t = time.perf_counter()
            for _ in range(10): m(x1)
            r[f"cpu_ms_{th}thread"] = (time.perf_counter() - t) / 10 * 1000
        if cuda:
            g = m.cuda().to(memory_format=torch.channels_last)
            for bs, key in [(1, "gpu_ms_batch1"), (64, "gpu_img_per_s_batch64")]:
                x = torch.randn(bs, 3, size, size, device="cuda").contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda"):
                    for _ in range(10): g(x)
                    torch.cuda.synchronize(); t = time.perf_counter()
                    for _ in range(30): g(x)
                    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 30
                r[key] = dt * 1000 if bs == 1 else bs / dt
            g.cpu()
        rows.append(r); print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--jobs", default="jobs.json")
    ap.add_argument("--runs", default=None); ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    if a.profile:
        cfg = {**DEFAULT_CFG, **json.load(open(os.path.join(a.work, "config.json")))}
        json.dump(profile(cfg.get("models", list(MODELS)), cfg["size"], cfg["n_cls"]), open(os.path.join(a.work, "efficiency.json"), "w"), indent=1)
    else:
        worker(a.work, a.deadline, a.jobs, a.runs)
