#!/usr/bin/env python3
"""Score every trained exit on the same paired dataset."""
import argparse
import csv
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from arch.multiexit import DEFAULT_EXITS, MultiExitGate, load_gate_backbone  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--out", default="results/multiexit.csv")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    sys.path.insert(0, os.path.join(os.path.abspath(a.repo), "src"))
    from metrics import psnr, ssim, lpips

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) or {}
    exits = tuple(cfg.get("exits", DEFAULT_EXITS))
    variant = cfg.get("variant", "shared")
    model = MultiExitGate(ch=int(cfg.get("ch", 53)), nb=int(cfg.get("nb", 16)),
                          scale=int(cfg.get("scale", 2)),
                          res_scale=float(cfg.get("res_scale", 0.1)),
                          exits=exits, variant=variant)
    if cfg.get("kind") == "multiexit_gate":
        model.load_state_dict(ck["state_dict"])
    else:
        load_gate_backbone(model, ck)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    gtd, lrd = os.path.join(a.data, "GT"), os.path.join(a.data, "NoisyLR")
    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(gtd) if f.endswith(".npy"))
    if a.limit:
        ids = ids[:a.limit]
    values = {d: {"psnr": [], "ssim": [], "lpips": []} for d in exits}
    with torch.inference_mode():
        for i, name in enumerate(ids, start=1):
            lr = torch.from_numpy(np.load(os.path.join(lrd, name + ".npy")).astype(np.float32))[None, None].to(device)
            gt = torch.from_numpy(np.load(os.path.join(gtd, name + ".npy")).astype(np.float32))[None, None].to(device)
            for d, out in model.forward_all(lr).items():
                out = out.clamp(0, 1)
                values[d]["psnr"].append(psnr(out, gt))
                values[d]["ssim"].append(ssim(out, gt))
                values[d]["lpips"].append(lpips(out, gt, device=device))
            if i % 50 == 0:
                print(f"scored {i}/{len(ids)}", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    exists = os.path.isfile(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=("id", "checkpoint", "depth", "params", "n",
                                               "psnr", "ssim", "lpips"))
        if not exists:
            w.writeheader()
        for d in exits:
            row = dict(id=a.id, checkpoint=os.path.abspath(a.ckpt), depth=d,
                       params=model.n_params(), n=len(ids),
                       psnr=float(np.mean(values[d]["psnr"])),
                       ssim=float(np.mean(values[d]["ssim"])),
                       lpips=float(np.mean(values[d]["lpips"])))
            w.writerow(row)
            print(row)


if __name__ == "__main__":
    main()
