"""
Classical baseline on OUR test set: BM3D denoise + bicubic x2.

    python tools/bm3d_baseline.py                 # full run, ~20-50 min, CPU
    python tools/bm3d_baseline.py --limit 20      # quick check first

WHY THIS EXISTS
---------------
Every external comparison we have so far reports OUR gain on OUR data beside
OTHER papers' gains on THEIR data. That is context, not a benchmark, and it is
the first thing a reviewer attacks. BM3D (Dabov et al., IEEE TIP 2007) is the
standard classical denoiser and is the baseline ReNIn and CGRDN use in their own
SEM papers, so running it on our 297 images turns a cross-dataset anecdote into
a direct, same-data comparison.

BM3D denoises; it does not super-resolve. The task here is 128 -> 256 denoise +
2x SR, so the classical pipeline is BM3D on the noisy LR followed by bicubic
upsampling -- the same bicubic our own model uses as its global skip, so the
upsampling step is identical for both and only the denoising differs.

THE BASELINE IS DELIBERATELY FAVOURED
-------------------------------------
Two choices here help BM3D and hurt us, on purpose:

  1. Its noise level sigma is not estimated -- it is SWEPT, and the best sigma
     over the whole grid is reported. That is oracle tuning on the test set,
     which no deployed system could do.
  2. It is also run on a log-stabilised image. Our noise is multiplicative
     (speckle beats Poisson by dBIC 1118.3), and BM3D assumes additive white
     Gaussian noise, so log() turns the multiplicative part into an additive one
     and gives BM3D the footing its assumptions need. The better of the two
     variants is reported.

If we still win against an oracle-tuned, variance-stabilised BM3D, the claim is
not sensitive to how the baseline was configured. If we do not, that is a real
result and belongs in the paper.
"""
import argparse, csv, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # experiments/


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=os.path.join(HERE, "..", "test_data"))
    ap.add_argument("--repo", default=os.path.join(HERE, "..", "core"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "bm3d_297.csv"))
    ap.add_argument("--sigmas", default="0.02,0.04,0.06,0.08,0.10,0.13,0.16,0.20")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-log-vst", action="store_true")
    a = ap.parse_args()

    try:
        import bm3d as bm3d_mod
    except ImportError:
        sys.exit("bm3d not installed.  pip install bm3d")
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.join(a.repo, "src"))
    from metrics import psnr as m_psnr, ssim as m_ssim, lpips as m_lpips  # noqa: E402

    gt_dir = os.path.join(a.test, "GT")
    lr_dir = os.path.join(a.test, "NoisyLR")
    names = sorted(f for f in os.listdir(gt_dir) if f.endswith(".npy"))
    if a.limit:
        names = names[:a.limit]
    sigmas = [float(s) for s in a.sigmas.split(",")]

    # variants: plain BM3D, and BM3D on a log-stabilised image (see docstring)
    variants = ["plain"] if a.no_log_vst else ["plain", "logvst"]

    def up(x):
        """bicubic x2 in fp32 -- the identical operator our model's skip uses."""
        t = torch.from_numpy(x)[None, None].float()
        return F.interpolate(t, scale_factor=2, mode="bicubic",
                             align_corners=False).clamp(0, 1)

    print(f"BM3D baseline on {len(names)} images")
    print(f"  sigmas   : {sigmas}")
    print(f"  variants : {variants}")
    print(f"  NOTE: best sigma is chosen ON THE TEST SET -- oracle tuning, "
          f"which favours BM3D.\n", flush=True)

    # bicubic-only reference, and the per-(variant,sigma) accumulators
    bic_p, bic_s = [], []
    acc = {(v, s): {"psnr": [], "ssim": []} for v in variants for s in sigmas}
    per_image = []

    t0 = time.time()
    for i, n in enumerate(names):
        lr = np.load(os.path.join(lr_dir, n)).astype(np.float32)
        gt = np.load(os.path.join(gt_dir, n)).astype(np.float32)
        g = torch.from_numpy(gt)[None, None].float()

        b = up(lr)
        bic_p.append(float(m_psnr(b, g))); bic_s.append(float(m_ssim(b, g)))

        row = {"image": n, "bicubic_psnr": bic_p[-1], "bicubic_ssim": bic_s[-1]}
        for v in variants:
            if v == "plain":
                src, inv = lr, (lambda z: z)
            else:
                # log1p turns multiplicative noise additive; expm1 inverts it
                src, inv = np.log1p(np.clip(lr, 0, None)), (lambda z: np.expm1(z))
            for s in sigmas:
                den = bm3d_mod.bm3d(src, sigma_psd=s)
                den = np.clip(inv(den), 0, 1).astype(np.float32)
                o = up(den)
                p, q = float(m_psnr(o, g)), float(m_ssim(o, g))
                acc[(v, s)]["psnr"].append(p); acc[(v, s)]["ssim"].append(q)
                row[f"{v}_s{s}_psnr"] = p
        per_image.append(row)
        if (i + 1) % 10 == 0 or i + 1 == len(names):
            el = time.time() - t0
            print(f"  {i+1}/{len(names)}  {el/(i+1):.2f}s/img  "
                  f"eta {el/(i+1)*(len(names)-i-1)/60:.1f} min", flush=True)

    bicubic = float(np.mean(bic_p))
    print(f"\nbicubic only : PSNR {bicubic:.4f}  SSIM {np.mean(bic_s):.5f}")
    print(f"\n{'variant':>8}{'sigma':>8}{'PSNR':>10}{'SSIM':>10}{'gain vs bicubic':>18}")
    best = None
    for v in variants:
        for s in sigmas:
            p = float(np.mean(acc[(v, s)]["psnr"])); q = float(np.mean(acc[(v, s)]["ssim"]))
            print(f"{v:>8}{s:>8.3f}{p:>10.4f}{q:>10.5f}{p - bicubic:>+18.4f}")
            if best is None or p > best[2]:
                best = (v, s, p, q)
    v, s, p, q = best
    print(f"\nBEST (oracle-tuned): {v} sigma={s}  PSNR {p:.4f}  SSIM {q:.5f}  "
          f"gain {p - bicubic:+.4f} dB over bicubic")

    # LPIPS only for the winning configuration -- it is the expensive metric
    print("\nscoring LPIPS for the best configuration ...", flush=True)
    L = []
    for n in names:
        lr = np.load(os.path.join(lr_dir, n)).astype(np.float32)
        gt = np.load(os.path.join(gt_dir, n)).astype(np.float32)
        src = lr if v == "plain" else np.log1p(np.clip(lr, 0, None))
        den = bm3d_mod.bm3d(src, sigma_psd=s)
        if v != "plain":
            den = np.expm1(den)
        o = up(np.clip(den, 0, 1).astype(np.float32))
        g = torch.from_numpy(gt)[None, None].float()
        L.append(float(m_lpips(o, g)))
    lp = float(np.mean([x for x in L if x == x]))
    print(f"  LPIPS {lp:.5f}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
        w.writeheader(); w.writerows(per_image)

    summary = os.path.join(os.path.dirname(a.out), "bm3d_297_summary.csv")
    with open(summary, "w", newline="") as f:
        f.write("method,n,psnr,ssim,lpips,gain_vs_bicubic_db,note\n")
        f.write(f"bicubic,{len(names)},{bicubic:.5f},{np.mean(bic_s):.6f},,0.0,"
                "reference\n")
        f.write(f"bm3d+bicubic,{len(names)},{p:.5f},{q:.6f},{lp:.6f},{p-bicubic:.5f},"
                f"oracle-tuned {v} sigma={s}\n")
    print(f"\nwritten: {a.out}\n         {summary}")
    print("\nCompare against ForgeX on the SAME 297 images:")
    print("  bicubic          20.4556 dB   (reference, from results/final.csv)")
    print(f"  BM3D + bicubic   {p:.4f} dB   ({p-bicubic:+.3f} vs bicubic)")
    print("  ForgeX e1f_gate  23.8296 dB   (+3.374 vs bicubic)")


if __name__ == "__main__":
    main()
