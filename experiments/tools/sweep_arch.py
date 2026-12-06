#!/usr/bin/env python3
"""Nine-level noise sweep for ANY architecture in the registry.

    python tools/sweep_arch.py --runs runs --data <root-with-GT> --out results/sweep.csv

For every runs/<name>/best.pt it finds, reads runs/<name>/arch.txt to know which
architecture to rebuild, then re-degrades real ground truth across a grid of
sigma_mul using the calibrated generator and scores each level against bicubic.

WHY THIS AND NOT THE VALIDATION SCORE
-------------------------------------
src/dataset.py ValDataset scores on the benchmark's REAL NoisyLR only -- one noise level,
in distribution. The eight-architecture study therefore ranked quality and said
NOTHING about generalisation, which is the property we actually care about: the
hidden test set varies both content and noise level.

A model can win in distribution and collapse outside it. We have already seen
exactly that on this project: r2-preal1 scored +0.234 dB on the test set and lost
4.03 dB at sigma_mul 0.45. Ranking on the validation number alone would have
shipped it.

Reports, per architecture:
  * PSNR/SSIM at each noise level, and the gain over bicubic
  * the WORST-CASE gain across the grid  <- the generalisation number
  * the gain at the level the models were trained around
"""
import argparse, glob, os, sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # experiments/
sys.path.insert(0, HERE)


def _load_repo(repo):
    src = os.path.join(repo, "src")
    if not os.path.isdir(src):
        sys.exit(f"no src/ under --repo {repo}")
    sys.path.insert(0, src)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs", help="directory of <name>/best.pt + arch.txt")
    p.add_argument("--data", required=True, help="folder containing GT/")
    p.add_argument("--repo", default=os.path.normpath(os.path.join(HERE, "..", "core")))
    p.add_argument("--out", default="results/sweep.csv")
    p.add_argument("--n", type=int, default=40, help="ground-truth images per noise level")
    p.add_argument("--s-add", type=float, default=0.0449)
    p.add_argument("--c", type=float, default=0.1606)
    p.add_argument("--grid", default="0.05,0.10,0.15,0.19,0.25,0.30,0.35,0.40,0.45")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--only", default="", help="comma-separated run names, else all")
    a = p.parse_args()

    _load_repo(a.repo)
    from degrade import degrade_at                                   # noqa: E402
    from metrics import ssim as m_ssim                               # noqa: E402
    from arch.registry import ARCHS, DEFAULT_NB, match_width         # noqa: E402

    dev = torch.device(a.device)
    grid = [float(v) for v in a.grid.split(",")]
    want = set(x.strip() for x in a.only.split(",") if x.strip())

    gts = [np.load(f).astype(np.float32)
           for f in sorted(glob.glob(os.path.join(a.data, "GT", "*.npy")))[: a.n]]
    if not gts:
        sys.exit(f"no GT/*.npy under {a.data}")

    # Degrade ONCE per (image, level) and reuse for every architecture, so every
    # model sees byte-identical inputs. Without this the comparison inherits the
    # generator's randomness.
    print(f"pre-generating {len(gts)} x {len(grid)} degraded inputs ...")
    inputs = {s: [degrade_at(g, np.random.default_rng(1000 + i), a.s_add, s, a.c)
                  for i, g in enumerate(gts)] for s in grid}

    # bicubic reference, also computed once
    bic = {}
    for s in grid:
        vals = []
        for lr, gt in zip(inputs[s], gts):
            t = torch.from_numpy(lr)[None, None].to(dev)
            b = F.interpolate(t.float(), scale_factor=2, mode="bicubic",
                              align_corners=False).clamp(0, 1)
            g = torch.from_numpy(gt)[None, None].to(dev)
            vals.append(10 * np.log10(1 / max(float(torch.mean((b - g) ** 2)), 1e-12)))
        bic[s] = float(np.mean(vals))

    runs = []
    for d in sorted(glob.glob(os.path.join(a.runs, "*"))):
        ck, at = os.path.join(d, "best.pt"), os.path.join(d, "arch.txt")
        if not (os.path.isfile(ck) and os.path.isfile(at)):
            continue
        name = os.path.basename(d)
        if want and name not in want:
            continue
        runs.append((name, ck, open(at).read().strip()))
    if not runs:
        sys.exit(f"no <name>/best.pt + arch.txt under {a.runs}")

    rows, summary = [], []
    for name, ckpt, arch in runs:
        if arch not in ARCHS:
            print(f"  {name}: unknown arch {arch!r}, skipped"); continue
        ck = torch.load(ckpt, map_location="cpu")
        cfg = ck.get("config", {})
        ch = cfg.get("ch") or match_width(arch, DEFAULT_NB[arch])[0]
        nb = cfg.get("nb", DEFAULT_NB[arch])
        m = ARCHS[arch](ch, nb).eval().to(dev)
        m.load_state_dict(ck.get("state_dict", ck))

        print(f"\n{name}  ({arch}, ch={ch}, nb={nb}, {m.n_params():,} params)")
        print(f"{'sigma_mul':>10}{'bicubic':>10}{'model':>9}{'gain':>8}{'SSIM':>9}")
        gains = []
        for s in grid:
            pm, sm = [], []
            for lr, gt in zip(inputs[s], gts):
                t = torch.from_numpy(lr)[None, None].to(dev)
                with torch.inference_mode():
                    o = m(t).clamp(0, 1)
                g = torch.from_numpy(gt)[None, None].to(dev)
                pm.append(10 * np.log10(1 / max(float(torch.mean((o - g) ** 2)), 1e-12)))
                sm.append(float(m_ssim(o, g)))
            pmv, smv, gain = float(np.mean(pm)), float(np.mean(sm)), float(np.mean(pm)) - bic[s]
            gains.append(gain)
            print(f"{s:>10.2f}{bic[s]:>10.2f}{pmv:>9.2f}{gain:>+8.2f}{smv:>9.4f}")
            rows.append((name, arch, s, bic[s], pmv, smv, gain))
        summary.append((name, arch, float(np.mean(gains)), min(gains),
                        gains[grid.index(0.15)] if 0.15 in grid else float("nan")))

    print("\n" + "=" * 74)
    print(f"{'run':18}{'arch':16}{'mean gain':>11}{'WORST':>9}{'@0.15':>9}")
    print("-" * 74)
    for n, ar, mg, wg, g15 in sorted(summary, key=lambda r: -r[3]):
        print(f"{n:18}{ar:16}{mg:>+11.2f}{wg:>+9.2f}{g15:>+9.2f}")
    print("=" * 74)
    print("sorted by WORST-CASE gain -- the generalisation number. A model that")
    print("wins in distribution and collapses at high noise ranks last here, which")
    print("is the behaviour the validation score cannot see.")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        f.write("run,arch,sigma_mul,bicubic_psnr,model_psnr,model_ssim,gain\n")
        for r in rows:
            f.write("%s,%s,%.5f,%.5f,%.5f,%.6f,%.5f\n" % r)
    print(f"\nwritten to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
