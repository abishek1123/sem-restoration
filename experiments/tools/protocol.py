#!/usr/bin/env python3
"""THE benchmark. One protocol for every architecture, every size, every run.

    python tools/protocol.py --ckpt <best.pt> --data <root with GT/ and NoisyLR/> \
        --id <experiment id> --out results/protocol.csv [--arch <registry name>] \
        [--ood <second data root>] [--batches 1,4,8,16,32] [--dtype fp16]

QUALITY  full images, real NoisyLR only, fixed id list (sorted, --n-val random
         split with --split-seed, exactly as src/train.py and src/validate.py).
         PSNR / SSIM from the repo's own metrics.py; LPIPS if installed.
         Mean AND per-image csv, so a paired comparison is always possible.
LATENCY  synthetic batch, fp16 autocast by default, channels_last, cudnn.benchmark
         ON, 10 warm-up + 50 timed, torch.cuda.synchronize() both sides, and the
         batch dimension swept. Reports median and p95 ms/image and img/s, plus
         peak VRAM, at every batch size. Batch-1 latency and max throughput are
         different numbers and are reported as such.
FLOPs    Conv2d + Linear MACs by forward hooks. Attention matmuls are NOT
         counted, so transformer FLOPs are a lower bound -- stated in the csv.

Everything is appended to one csv with the experiment id, git sha and weight
sha1, so no row can ever be orphaned from the model that produced it.
"""
import argparse, csv, glob, hashlib, os, statistics, subprocess, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_src():
    for c in (os.path.join(HERE, "src"), os.path.join(HERE, "..", "core", "src"),
              os.environ.get("FORGEX_SRC", "")):
        if c and os.path.isfile(os.path.join(c, "metrics.py")):
            return os.path.abspath(c)
    sys.exit("cannot find forgex src/ (set FORGEX_SRC)")


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]


def git_sha(d):
    try:
        s = subprocess.run(["git", "-C", d, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", d, "status", "--porcelain"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (s or "no-git") + ("+dirty" if dirty else "")
    except Exception:
        return "no-git"


def build(ckpt, arch):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) or {}
    if arch:
        sys.path.insert(0, HERE)
        from arch.registry import ARCHS
        m = ARCHS[arch](cfg.get("ch"), cfg.get("nb"))
    else:
        from model import Restorer
        m = Restorer(**{k: cfg[k] for k in ("ch", "nb", "scale", "res_scale") if k in cfg})
    m.load_state_dict(ck["state_dict"])
    return m.eval(), cfg, ck.get("epoch", -1)


def count_macs(m, hw):
    macs = []
    def hook(mod, i, o):
        if isinstance(mod, nn.Conv2d):
            macs.append(o.numel() * mod.kernel_size[0] * mod.kernel_size[1] * mod.in_channels // mod.groups)
        elif isinstance(mod, nn.Linear):
            macs.append(o.numel() * mod.in_features)
    hs = [mm.register_forward_hook(hook) for mm in m.modules() if isinstance(mm, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        m(torch.rand(1, 1, hw, hw))
    for h in hs: h.remove()
    return sum(macs)


def quality(m, root, ids, dev, tag, per_image_path):
    from metrics import psnr, ssim, lpips as _lpips
    _warned = [False]
    def lpips(o, g, device=None):      # metrics.lpips only guards the import, not the weight download
        if _warned[0]:
            return float("nan")
        try:
            return _lpips(o, g, device=device)
        except Exception as e:
            print(f"  LPIPS unavailable ({type(e).__name__}); reporting nan", flush=True); _warned[0] = True
            return float("nan")
    rows = []
    with torch.inference_mode():
        for k in ids:
            gt = torch.from_numpy(np.load(os.path.join(root, "GT", k + ".npy")).astype(np.float32))[None, None].to(dev)
            lr = torch.from_numpy(np.load(os.path.join(root, "NoisyLR", k + ".npy")).astype(np.float32))[None, None].to(dev)
            out = m(lr).clamp(0, 1)
            bic = F.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False).clamp(0, 1)
            rows.append((k, psnr(out, gt), ssim(out, gt), lpips(out, gt, device=dev),
                         psnr(bic, gt), ssim(bic, gt)))
    with open(per_image_path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "psnr", "ssim", "lpips", "psnr_bicubic", "ssim_bicubic"])
        w.writerows(rows)
    A = np.array([r[1:] for r in rows], dtype=np.float64)
    lp = A[:, 2]; lp = lp[np.isfinite(lp)]
    return dict(n=len(rows), psnr=A[:, 0].mean(), ssim=A[:, 1].mean(),
                lpips=(lp.mean() if len(lp) else float("nan")),
                gain=(A[:, 0] - A[:, 3]).mean(), psnr_bic=A[:, 3].mean())


def latency(m, dev, hw, batches, dtype, warm=10, reps=50):
    out = {}
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[dtype]
    for b in batches:
        x = torch.randn(b, 1, hw, hw, device=dev)
        if dev.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ts = []
        try:
            with torch.inference_mode():
                for i in range(warm + reps):
                    if dev.type == "cuda": torch.cuda.synchronize()
                    t = time.perf_counter()
                    with torch.autocast(device_type=dev.type, dtype=dt, enabled=dt is not None and dev.type == "cuda"):
                        m(x)
                    if dev.type == "cuda": torch.cuda.synchronize()
                    if i >= warm: ts.append(time.perf_counter() - t)
        except torch.cuda.OutOfMemoryError:
            out[b] = None; torch.cuda.empty_cache(); continue
        med = statistics.median(ts); p95 = sorted(ts)[int(0.95 * len(ts)) - 1]
        out[b] = dict(ms_med=med * 1e3 / b, ms_p95=p95 * 1e3 / b, ips=b / med,
                      vram=(torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--arch", default="")
    ap.add_argument("--data", required=True); ap.add_argument("--ood", default="")
    ap.add_argument("--id", required=True, help="experiment id, e.g. E0-baseline")
    ap.add_argument("--n-val", type=int, default=200); ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="score every image in --data (for a test set)")
    ap.add_argument("--batches", default="1,4,8,16,32"); ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--hw", type=int, default=128); ap.add_argument("--out", default="results/protocol.csv")
    a = ap.parse_args()

    src = find_src(); sys.path.insert(0, src)
    from dataset import make_split, list_ids
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    m, cfg, epoch = build(a.ckpt, a.arch)
    n_params = sum(p.numel() for p in m.parameters())
    macs = count_macs(m, a.hw)
    m = m.to(dev)
    if dev.type == "cuda":
        m = m.to(memory_format=torch.channels_last)
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    stem = os.path.join(os.path.dirname(a.out) or ".", "per_image")
    os.makedirs(stem, exist_ok=True)

    ids = list_ids(os.path.join(a.data, "GT")) if a.all else make_split(os.path.join(a.data, "GT"), a.n_val, a.split_seed)[1]
    q = quality(m, a.data, ids, dev, a.id, os.path.join(stem, a.id + ".csv"))
    qo = None
    if a.ood:
        oid = list_ids(os.path.join(a.ood, "GT"))
        qo = quality(m, a.ood, oid, dev, a.id, os.path.join(stem, a.id + "-ood.csv"))
    lat = latency(m, dev, a.hw, [int(b) for b in a.batches.split(",")], a.dtype)

    print(f"\n[{a.id}]  {gpu}  params {n_params:,}  {2*macs/1e9:.2f} GFLOPs/img (conv+linear only)  ckpt sha1 {sha1(a.ckpt)}")
    print(f"  ID  n={q['n']}  PSNR {q['psnr']:.4f}  SSIM {q['ssim']:.5f}  LPIPS {q['lpips']:.5f}  (bicubic {q['psnr_bic']:.3f}, gain {q['gain']:+.3f})")
    if qo: print(f"  OOD n={qo['n']}  PSNR {qo['psnr']:.4f}  SSIM {qo['ssim']:.5f}  LPIPS {qo['lpips']:.5f}  (gain {qo['gain']:+.3f})  drop {q['psnr']-qo['psnr']:+.3f} dB")
    print(f"  {'batch':>6}{'ms/img med':>12}{'p95':>9}{'img/s':>10}{'VRAM GB':>9}")
    for b, r in lat.items():
        print(f"  {b:>6}" + ("        OOM" if r is None else f"{r['ms_med']:>12.3f}{r['ms_p95']:>9.3f}{r['ips']:>10.0f}{r['vram']:>9.2f}"))

    new = not os.path.isfile(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["id", "arch", "ckpt", "epoch", "params", "gflops_conv", "n_id", "psnr", "ssim", "lpips", "gain_db",
                        "n_ood", "ood_psnr", "ood_ssim", "ood_lpips", "ood_drop_db",
                        "b1_ms", "b1_p95", "b1_ips", "b1_vram", "bmax", "bmax_ms", "bmax_ips", "bmax_vram",
                        "dtype", "gpu", "git", "weight_sha1", "ckpt_bytes"])
        ok = {b: r for b, r in lat.items() if r}
        bmax = max(ok) if ok else None
        b1 = ok.get(1)
        w.writerow([a.id, a.arch or "forgex(src)", a.ckpt, epoch, n_params, round(2 * macs / 1e9, 3),
                    q["n"], round(q["psnr"], 4), round(q["ssim"], 5), round(q["lpips"], 5), round(q["gain"], 3),
                    (qo or {}).get("n", ""), round(qo["psnr"], 4) if qo else "", round(qo["ssim"], 5) if qo else "",
                    round(qo["lpips"], 5) if qo else "", round(q["psnr"] - qo["psnr"], 3) if qo else "",
                    round(b1["ms_med"], 4) if b1 else "", round(b1["ms_p95"], 4) if b1 else "", round(b1["ips"], 1) if b1 else "", round(b1["vram"], 3) if b1 else "",
                    bmax or "", round(ok[bmax]["ms_med"], 4) if bmax else "", round(ok[bmax]["ips"], 1) if bmax else "", round(ok[bmax]["vram"], 3) if bmax else "",
                    a.dtype, gpu, git_sha(src), sha1(a.ckpt), os.path.getsize(a.ckpt)])
    print(f"\nappended to {a.out}; per-image rows in {stem}/{a.id}.csv")


if __name__ == "__main__":
    main()
