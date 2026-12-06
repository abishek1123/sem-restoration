"""
Per-arm ablation report: ONE arm against the baseline, paired per image.

    python tools/report_ablation.py --arm no_norm --tag abl-s0

Reads runs/<tag>-baseline/ and runs/<tag>-<arm>/, scores BOTH on the organisers'
297-image test set in a single pass so every image is seen by both models, then
reports the per-image DELTA.

WHY PAIRED AND NOT TWO MEANS
----------------------------
The unpaired draw-to-draw noise on this test set is 0.2097 dB -- larger than the
0.12 dB spread of the entire architecture field. Subtracting two independently
reported means therefore cannot resolve any effect we care about. The per-image
deltas are correlated at rho ~ 0.998 (same content, same noise, same split), so
the paired standard error is ~14x tighter and the same 4000-step budget becomes
able to separate arms.

WHY A FLOOR
-----------
Two numbers below have no physical meaning however significant they are:
  psnr 0.05 dB   the seed-to-seed floor -- retraining the SAME arm moves it this much
  ssim 0.01      the implementation-sensitivity band (TF32, cuDNN algo choice)
An effect under its floor is reported as RESOLVED BUT NEGLIGIBLE, never as a win.
A p-value cannot rescue an effect smaller than the measurement's own repeatability.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # experiments/
DEFAULT_REPO = os.path.normpath(os.path.join(HERE, "..", "core"))

# below these, an effect is real-but-meaningless. See the module docstring.
FLOOR = {"psnr": 0.05, "ssim": 0.01, "lpips": 0.005}

# what each arm removes, and what the result would mean. Printed in the report so
# the reader does not have to reconstruct the hypothesis from the arm name.
ARMS = {
    "no_gate": (
        "SimpleGate -> ReLU (registry arch `forgex`)",
        "The noise is multiplicative (speckle beats Poisson by dBIC 1118.3). "
        "SimpleGate multiplies two halves of the feature map; ReLU is piecewise "
        "linear. A LOSS here is the evidence that a multiplicative nonlinearity "
        "matches multiplicative noise. No loss means the gating is decoration."),
    "no_norm": (
        "LayerNorm2d removed from every block (registry arch `forgex_gate`)",
        "NAFNet carries a per-block LayerNorm. If removing it costs nothing, the "
        "norm is inherited baggage and the parameter budget it spends (1,696 "
        "tensors) is better given to width."),
    "synth_only": (
        "--p-real 0.5 -> 0.0: train on the synthetic generator alone",
        "Measures how much of the score comes from the provider's OWN noisy files rather "
        "than our calibrated generator. A big loss means the generator is not a "
        "sufficient substitute for the real degradation and the real pairs are "
        "load-bearing."),
    "narrow_only": (
        "--wide-p 0.5 -> 0.0: drop the wide out-of-distribution degradation family",
        "This arm should WIN in distribution and LOSE on the noise sweep. That "
        "split is the whole point: the wide family buys generalisation and is paid "
        "for in in-distribution PSNR. Judge this arm on the sweep, not on the "
        "297-image score."),
    "wide_all": (
        "--wide-p 0.5 -> 1.0: every synthetic draw from the wide family",
        "The far end of narrow_only. With the baseline at 0.5 this completes a "
        "three-point dose-response in wide_p. If 0.0 loses out of distribution and "
        "1.0 loses in distribution, the shipped 0.5 is a defended choice rather than "
        "a round number, and the curve has a minimum we can point at."),
    "real_only": (
        "--p-real 0.5 -> 1.0: train on the provider's real noisy files alone, no generator",
        "The far end of synth_only, and a REPLICATION TEST of a known failure: "
        "r2-preal1 was exactly this setting and it scored +0.234 dB on the test set "
        "while losing 4.03 dB at sigma_mul 0.45. If this arm reproduces that shape, "
        "the protocol is validated against a failure we already know the answer to."),
    "no_stem": (
        "variance-stabilising stem removed (x, sqrt(x), log1p(x) -> x alone)",
        "OUR contribution, not an inherited one. The stem is parameter-free and "
        "presents the network with three views whose noise variance is close to "
        "constant, which matters because the measured degradation is signal-"
        "dependent: var = sigma_add^2 + sigma_mul^2 m^2 + c v. If removing it is "
        "free, a parameter-free component is buying nothing and the design is "
        "simpler without it. Costs 954 parameters (0.07%), so still matched."),
    "no_skip": (
        "global bicubic skip removed; the tail must synthesise the image outright",
        "OUR contribution. With the skip, the network learns a RESIDUAL on top of "
        "bicubic and the zero-init tail starts training exactly at the bicubic "
        "solution. Without it the tail is kaiming-initialised and must learn the "
        "whole mapping, so this arm tests whether residual-to-bicubic formulation "
        "is doing real work or is merely a convenience. Identical parameter count."),
}


# --------------------------------------------------------------------- loading
def load_model(run_dir, ckpt_name, device):
    sys.path.insert(0, HERE)
    from arch.registry import ARCHS

    ap = os.path.join(run_dir, "arch.txt")
    arch = open(ap).read().strip() if os.path.isfile(ap) else "forgex"
    ck = torch.load(os.path.join(run_dir, ckpt_name), map_location="cpu",
                    weights_only=False)
    cfg = ck.get("config", {}) or {}
    m = ARCHS[arch](cfg.get("ch"), cfg.get("nb"))
    m.load_state_dict(ck["state_dict"])
    return m.eval().to(device), arch, ck


def per_image(model, names, gt_dir, lr_dir, device, repo, batch=16):
    """-> dict name -> (psnr, ssim, lpips). Deterministic: no sampling anywhere."""
    sys.path.insert(0, os.path.join(repo, "src"))
    from metrics import psnr as m_psnr, ssim as m_ssim, lpips as m_lpips   # noqa: E402

    out = {}
    for i in range(0, len(names), batch):
        chunk = names[i:i + batch]
        x = torch.from_numpy(np.stack([
            np.load(os.path.join(lr_dir, n)).astype("float32") for n in chunk]))[:, None]
        with torch.inference_mode(), torch.autocast("cuda", enabled=device.type == "cuda"):
            y = model(x.to(device))
        y = torch.nan_to_num(y.float(), 0.0, 1.0, 0.0).clamp(0, 1)
        for n, yi in zip(chunk, y):
            g = torch.from_numpy(np.load(os.path.join(gt_dir, n)).astype("float32"))[None, None]
            q = yi[None].cpu()
            out[n] = (float(m_psnr(q, g)), float(m_ssim(q, g)),
                      float(m_lpips(q.to(device), g.to(device), device=device)))
    return out


# ----------------------------------------------------------------- statistics
def paired(delta):
    """Mean, paired SE, t, and a 95% normal CI over per-image differences."""
    d = np.asarray([v for v in delta if v == v], dtype=np.float64)
    n = d.size
    if n < 2:
        return dict(n=n, mean=float("nan"), se=float("nan"), t=float("nan"),
                    lo=float("nan"), hi=float("nan"), win=0)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    return dict(n=n, mean=mean, se=se,
                t=mean / se if se > 0 else float("inf"),
                lo=mean - 1.96 * se, hi=mean + 1.96 * se,
                win=int((d > 0).sum()))


def verdict(st, floor, higher_is_better=True):
    """One sentence that does not overclaim. Significance and size are separate."""
    if st["n"] < 2:
        return "NOT MEASURED", "fewer than two paired images"
    sig = abs(st["t"]) >= 1.96
    big = abs(st["mean"]) >= floor
    gained = (st["mean"] > 0) == higher_is_better
    if not sig and not big:
        return "NO EFFECT", (f"|{st['mean']:+.4f}| is both inside the CI and below the "
                             f"{floor} floor")
    if not sig:
        return "UNRESOLVED", (f"{st['mean']:+.4f} exceeds the {floor} floor but the CI "
                              f"[{st['lo']:+.4f}, {st['hi']:+.4f}] spans zero -- more seeds needed")
    if not big:
        return "NEGLIGIBLE", (f"statistically resolved (t={st['t']:+.1f}) but "
                              f"|{st['mean']:+.4f}| < {floor}, the protocol's own floor")
    return ("ABLATION LOSES" if not gained else "ABLATION WINS"), \
           (f"{st['mean']:+.4f} with CI [{st['lo']:+.4f}, {st['hi']:+.4f}], t={st['t']:+.1f}")


# --------------------------------------------------------------------- sweep
def read_sweep(path, base_run, arm_run):
    """Worst-case gain over bicubic per run, from sweep_arch.py's csv."""
    if not os.path.isfile(path):
        return None
    g = {}
    for r in csv.DictReader(open(path)):
        g.setdefault(r["run"], []).append((float(r["sigma_mul"]), float(r["gain"])))
    if base_run not in g or arm_run not in g:
        return None
    out = {}
    for k, run in (("baseline", base_run), ("arm", arm_run)):
        pts = sorted(g[run])
        hi = [v for s, v in pts if s >= 0.30]      # the out-of-distribution tail
        out[k] = dict(worst=min(v for _, v in pts),
                      worst_at=min(pts, key=lambda t: t[1])[0],
                      mean=float(np.mean([v for _, v in pts])),
                      tail=float(np.mean(hi)) if hi else float("nan"),
                      top=pts[-1][1], top_at=pts[-1][0], curve=pts)

    # where the arm crosses from beating the baseline to losing to it
    d = [(s, a - b) for (s, b), (_s, a) in zip(out["baseline"]["curve"], out["arm"]["curve"])]
    cross = None
    for (s0, d0), (s1, d1) in zip(d, d[1:]):
        if (d0 > 0) != (d1 > 0):
            cross = (s0, s1)
            break
    out["cross"] = cross
    return out


def curve_from_log(run_dir):
    p = os.path.join(run_dir, "log.csv")
    if not os.path.isfile(p):
        return []
    return [(int(r["epoch"]), float(r["val_psnr"]), float(r["train_loss"]))
            for r in csv.DictReader(open(p))]


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help=", ".join(ARMS))
    ap.add_argument("--tag", default="abl-s0", help="run prefix: runs/<tag>-<arm>")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--test", default=os.path.join(HERE, "..", "test_data"))
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--sweep", default=os.path.join(HERE, "results", "abl_sweep.csv"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    base_run = os.path.join(HERE, "runs", f"{a.tag}-baseline")
    arm_run = os.path.join(HERE, "runs", f"{a.tag}-{a.arm}")
    for d in (base_run, arm_run):
        ck = os.path.join(d, a.ckpt)
        if not os.path.isfile(ck):
            sys.exit(f"missing checkpoint {ck}\n"
                     f"  train it first, or pass --ckpt last.pt")

    dev = torch.device(a.device)
    gt_dir = os.path.join(a.test, "GT")
    lr_dir = os.path.join(a.test, "NoisyLR")
    names = sorted(f for f in os.listdir(gt_dir) if f.endswith(".npy"))
    print(f"scoring {len(names)} test images on {dev} ...")

    t0 = time.perf_counter()
    mb, arch_b, ckb = load_model(base_run, a.ckpt, dev)
    rb = per_image(mb, names, gt_dir, lr_dir, dev, a.repo, a.batch)
    del mb
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    ma, arch_a, cka = load_model(arm_run, a.ckpt, dev)
    ra = per_image(ma, names, gt_dir, lr_dir, dev, a.repo, a.batch)
    del ma
    print(f"  done in {time.perf_counter() - t0:.0f}s")

    stats, verd = {}, {}
    for j, key in enumerate(("psnr", "ssim", "lpips")):
        hib = key != "lpips"                     # LPIPS: lower is better
        d = [ra[n][j] - rb[n][j] for n in names]
        stats[key] = paired(d)
        verd[key] = verdict(stats[key], FLOOR[key], hib)

    sweep = read_sweep(a.sweep, f"{a.tag}-baseline", f"{a.tag}-{a.arm}")
    removed, means = ARMS.get(a.arm, ("(unregistered arm)", "(no hypothesis on file)"))
    nb_p = sum(p.numel() for p in load_model(base_run, a.ckpt, "cpu")[0].parameters())
    na_p = sum(p.numel() for p in load_model(arm_run, a.ckpt, "cpu")[0].parameters())

    # ------------------------------------------------------------- the report
    L = []
    w = L.append
    w(f"# Ablation: `{a.arm}`\n")
    w(f"_{a.tag} | generated {time.strftime('%Y-%m-%d %H:%M')} | "
      f"{len(names)} paired test images | checkpoint `{a.ckpt}`_\n")
    w("## What was removed\n")
    w(f"{removed}\n")
    w(f"**What a loss would mean.** {means}\n")
    w("## Headline\n")
    w("| metric | baseline | ablated | delta | 95% CI | t | floor | verdict |")
    w("|---|---|---|---|---|---|---|---|")
    for key, j in (("psnr", 0), ("ssim", 1), ("lpips", 2)):
        st, (v, _why) = stats[key], verd[key]
        b = float(np.mean([rb[n][j] for n in names]))
        m = float(np.mean([ra[n][j] for n in names]))
        fmt = "{:.4f}" if key != "psnr" else "{:.3f}"
        w(f"| {key.upper()} | {fmt.format(b)} | {fmt.format(m)} | {st['mean']:+.4f} | "
          f"[{st['lo']:+.4f}, {st['hi']:+.4f}] | {st['t']:+.1f} | {FLOOR[key]} | **{v}** |")
    w("")
    w("Deltas are ablated minus baseline, computed per image and then averaged, so "
      "the CI is the paired one. For LPIPS a NEGATIVE delta is an improvement.\n")
    w("### Read-out\n")
    for key in ("psnr", "ssim", "lpips"):
        v, why = verd[key]
        w(f"- **{key.upper()} -- {v}.** {why}.")
    w(f"- Images improved by the ablation: PSNR {stats['psnr']['win']}/{len(names)}, "
      f"SSIM {stats['ssim']['win']}/{len(names)}.")
    w("")
    w("## Capacity\n")
    w(f"| | params | arch |")
    w(f"|---|---|---|")
    w(f"| baseline | {nb_p:,} | `{arch_b}` |")
    w(f"| ablated | {na_p:,} | `{arch_a}` |")
    w(f"| delta | {na_p - nb_p:+,} | |\n")
    if abs(na_p - nb_p) > 0.02 * nb_p:
        w("> The parameter counts differ by more than 2%. This arm is NOT a matched-budget\n"
          "> comparison, so part of any delta is capacity rather than the removed component.\n")
    else:
        w("Within 2% -- a matched-budget comparison, so the delta is attributable to the\n"
          "removed component and not to capacity.\n")

    w("## Out-of-distribution noise sweep\n")
    if sweep:
        b, m = sweep["baseline"], sweep["arm"]
        w("| | mean gain | OOD TAIL (sigma>=0.30) | at sigma=%.2f | min gain (at sigma=%.2f) |"
          % (m["top_at"], b["worst_at"]))
        w("|---|---|---|---|---|")
        for lbl, r in (("baseline", b), ("ablated", m)):
            w(f"| {lbl} | {r['mean']:+.3f} dB | {r['tail']:+.3f} dB | {r['top']:+.3f} dB | "
              f"{r['worst']:+.3f} dB |")
        w(f"| delta | {m['mean'] - b['mean']:+.3f} dB | **{m['tail'] - b['tail']:+.3f} dB** | "
          f"{m['top'] - b['top']:+.3f} dB | {m['worst'] - b['worst']:+.3f} dB |\n")
        w("**Read the OOD TAIL column, not the min.** Gain over bicubic is naturally "
          "smallest at LOW noise, because bicubic is already adequate there -- so the "
          "minimum across the grid lands at the bottom of the sweep and measures the "
          "low-noise end, not the high-noise collapse it looks like it measures. The tail "
          "(mean over sigma_mul >= 0.30) is the number that answers 'does this arm hold up "
          "outside the calibrated regime'. The min is kept only because a genuine collapse "
          "at high noise would show up in it too.\n")
        if sweep.get("cross"):
            s0, s1 = sweep["cross"]
            w(f"The arm crosses over between sigma_mul {s0:.2f} and {s1:.2f}: it beats the "
              f"baseline on one side of that and loses on the other. A crossover is the "
              f"signature of a generalisation trade rather than a uniform win or loss.\n")
        else:
            w("No crossover: the arm is on the same side of the baseline across the whole "
              "grid, so this is a uniform effect, not a generalisation trade.\n")
        w("| sigma_mul | baseline gain | ablated gain | delta |")
        w("|---|---|---|---|")
        for (s, gb), (_s2, ga) in zip(sweep['baseline']['curve'], sweep['arm']['curve']):
            w(f"| {s:.2f} | {gb:+.3f} | {ga:+.3f} | {ga - gb:+.3f} |")
        w("")
    else:
        w(f"Not run. `{os.path.relpath(a.sweep, HERE)}` has no rows for this pair.\n")
        w("```\npython tools/sweep_arch.py --runs runs --data ../test_data \\\n"
          f"    --only {a.tag}-baseline,{a.tag}-{a.arm} --out results/abl_sweep.csv\n```\n")
        if a.arm == "narrow_only":
            w("> **This arm cannot be judged without the sweep.** Dropping the wide\n"
              "> degradation family is expected to HELP in distribution and HURT outside it.\n"
              "> The 297-image table above measures only the half that flatters it.\n")

    w("## Training curves\n")
    cb, ca = curve_from_log(base_run), curve_from_log(arm_run)
    if cb and ca:
        w(f"Baseline ran {len(cb)} epochs, ablated {len(ca)}.")
        if len(cb) != len(ca):
            w("\n> **Unequal epoch counts -- the comparison is not budget-matched in time.**\n")
        w("")
        w("| epoch | baseline val PSNR | ablated val PSNR | delta |")
        w("|---|---|---|---|")
        step = max(1, min(len(cb), len(ca)) // 10)
        for k in range(0, min(len(cb), len(ca)), step):
            w(f"| {cb[k][0]} | {cb[k][1]:.3f} | {ca[k][1]:.3f} | {ca[k][1] - cb[k][1]:+.3f} |")
        bb, ba = max(r[1] for r in cb), max(r[1] for r in ca)
        w(f"| **best** | **{bb:.3f}** | **{ba:.3f}** | **{ba - bb:+.3f}** |")
        w("")
        w("Validation PSNR here is on real NoisyLR at the single calibrated noise level, "
          "which is why it is not the same number as the test score above.\n")
    else:
        w("No `log.csv` found for one of the runs.\n")

    w("## Caveats\n")
    w(f"- Single seed ({a.tag}). The 0.05 dB floor is itself a seed estimate; a delta "
      f"between 0.05 and ~0.10 dB wants 3 seeds before it is quoted.")
    w("- Budget is the ablation budget, not the shipped 120-epoch schedule. Deltas are "
      "valid as a comparison at matched reduced budget; their SIGN is more trustworthy "
      "than their magnitude, and an effect that needs long training to appear can hide here.")
    w("- Test set is the organisers' 297 images, in distribution for noise. Content "
      "generalisation is not probed by this table.")

    dst = a.out or os.path.join(HERE, "results", "ablation", f"ABLATION_{a.arm}_{a.tag}.md")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w", encoding="utf-8").write("\n".join(L) + "\n")

    # machine-readable twin, so table.py / the paper can read it without parsing markdown
    js = dict(arm=a.arm, tag=a.tag, ckpt=a.ckpt, n=len(names),
              arch_baseline=arch_b, arch_arm=arch_a,
              params_baseline=nb_p, params_arm=na_p,
              floor=FLOOR,
              metrics={k: dict(stats[k], verdict=verd[k][0]) for k in stats},
              sweep=({k: (v if k == "cross" else
                          dict(worst=v["worst"], worst_at=v["worst_at"], mean=v["mean"],
                               tail=v["tail"], top=v["top"], top_at=v["top_at"],
                               curve=v["curve"]))
                      for k, v in sweep.items()} if sweep else None),
              per_image={n: dict(baseline=rb[n], arm=ra[n]) for n in names})
    open(os.path.join(HERE, "results", "ablation", f"ABLATION_{a.arm}_{a.tag}.json"),
         "w").write(json.dumps(js, indent=2))

    print("\n" + "\n".join(L[:30]))
    print(f"\nwritten: {dst}")
    print(f"         {dst[:-3]}.json")


if __name__ == "__main__":
    main()
