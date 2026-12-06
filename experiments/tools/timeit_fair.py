#!/usr/bin/env python3
"""Interleaved A/B latency. Round-robins the models so thermal drift and
background load hit every candidate equally, instead of penalising whichever
one happened to run while the GPU was hot.

    python tools/timeit_fair.py --ckpt e1f_gate=../runs/e1f_gate/best.pt \
                                --ckpt e1h_nafdeep=../runs/e1h_nafdeep/best.pt \
                                --ckpt shipped=../core/models/model.pt \
                                --batches 1,8,32 --rounds 7
Reports median-of-rounds and the spread across rounds, so you can see whether
the measurement is stable before quoting it.
"""
import argparse, os, statistics, sys, time
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
from protocol import build, find_src               # reuse THE benchmark's loader
sys.path.insert(0, find_src())


def bench(model, bs, hw, dev, dtype, iters=30, warm=10):
    x = torch.rand(bs, 1, hw, hw, device=dev)
    model = model.to(memory_format=torch.channels_last)
    x = x.to(memory_format=torch.channels_last)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        for _ in range(warm):
            model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return dt / iters / bs * 1000.0        # ms per image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="name=path")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--hw", type=int, default=128)
    ap.add_argument("--dtype", default="fp16")
    a = ap.parse_args()

    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[a.dtype]
    batches = [int(b) for b in a.batches.split(",")]

    models = {}
    for spec in a.ckpt:
        name, path = spec.split("=", 1)
        path = os.path.abspath(path)
        # arch.txt sits beside every experiments run checkpoint; the shipped model has none
        at = os.path.join(os.path.dirname(path), "arch.txt")
        arch = open(at).read().strip() if os.path.isfile(at) else ""
        m, cfg, ep = build(path, arch)
        n_p = sum(q.numel() for q in m.parameters())
        print(f"  loaded {name:<14} arch={arch or 'forgex(src)':<14} ch={cfg.get('ch')} "
              f"params={n_p:,} epoch={ep}")
        models[name] = m.to(dev).eval()
    print(f"{len(models)} models | {a.rounds} interleaved rounds | {a.dtype} | {torch.cuda.get_device_name(0)}\n")

    res = {n: {b: [] for b in batches} for n in models}
    for r in range(a.rounds):
        for b in batches:
            for n, m in models.items():                 # <- interleaved, not grouped
                res[n][b].append(bench(m, b, a.hw, dev, dt))
        print(f"  round {r+1}/{a.rounds} done", flush=True)

    print(f"\n{'model':<16}{'batch':>6}{'ms/img':>10}{'img/s':>10}{'spread':>10}")
    for n in models:
        for b in batches:
            v = sorted(res[n][b])[1:-1] or res[n][b]     # drop best+worst round
            md = statistics.median(v)
            sp = (max(v) - min(v)) / md * 100
            print(f"{n:<16}{b:>6}{md:>10.3f}{1000/md:>10.1f}{sp:>9.1f}%")


if __name__ == "__main__":
    main()
