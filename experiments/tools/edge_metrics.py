#!/usr/bin/env python3
"""Do we preserve fine structure, or smooth it away? Measure it directly.

    python tools/edge_metrics.py --data <root with GT/ and NoisyLR/> \
        --ckpt <best.pt> [--arch <registry name>] [--out results/edges.csv]

WHY THIS EXISTS

PSNR, SSIM and LPIPS are all indirect. Smoothing ALWAYS improves MSE, so a model
can raise PSNR while destroying exactly the fine structure an inspection system
exists to find. We measured that happening: on the 30 most textured images,
bicubic beats our model on SSIM 10 times.

So we measure the thing itself. Two two-sided ratios, both 1.0 = perfect:

    HF ratio    spectral energy above half-Nyquist, prediction / ground truth
    GRAD ratio  mean gradient magnitude,            prediction / ground truth

Read them like this:

    < 1.0   OVER-SMOOTHING. Fine structure that exists in the GT is missing.
            An inspection system will not find a defect that is not in the pixels.
    > 1.0   HALLUCINATION. Texture that is NOT in the GT has been invented.
            On an inspection image that is a FABRICATED DEFECT, which is worse
            than a blur -- it is a false positive a human has to chase down.

Both failures are disqualifying and neither shows up in PSNR. That is the whole
point: a metric that is one-sided lets you optimise yourself into the other
failure. Report bicubic alongside as the floor -- bicubic upsampling loses high
frequency too, so "better than bicubic" is the honest bar, not "close to 1.0".
"""
import argparse, csv, glob, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def hf_energy(a, cut=0.5):
    """Spectral energy above `cut` x Nyquist, DC removed."""
    A = np.abs(np.fft.fftshift(np.fft.fft2(a - a.mean()))) ** 2
    n = a.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    r = np.hypot(y - n / 2, x - n / 2) / (n / 2)
    return float(A[r > cut].sum())


def highpass(a, cut=0.5):
    """Everything above `cut` x Nyquist, back in the spatial domain."""
    A = np.fft.fftshift(np.fft.fft2(a - a.mean()))
    n = a.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    r = np.hypot(y - n / 2, x - n / 2) / (n / 2)
    A[r <= cut] = 0
    return np.real(np.fft.ifft2(np.fft.ifftshift(A)))


def hf_corr(pred, gt, cut=0.5):
    """Correlation of the HIGH-PASSED prediction with the high-passed GT.

    This is the metric that separates detail from noise. Energy ratio alone
    cannot: bicubic passes the input speckle straight through, so it scores a
    HIGH high-frequency energy ratio while that energy is in the wrong places.
    Correlation only rewards high-frequency content that lands where the ground
    truth actually has structure.

        ~1.0  the fine structure is real and correctly located
        ~0.0  whatever high frequency is present is uncorrelated -- i.e. noise
    """
    p, g = highpass(pred, cut).ravel(), highpass(gt, cut).ravel()
    sp, sg = p.std(), g.std()
    if sp < 1e-12 or sg < 1e-12:
        return 0.0
    return float(((p - p.mean()) * (g - g.mean())).mean() / (sp * sg))


def grad_mag(a):
    dx = np.abs(np.diff(a, axis=1)).mean()
    dy = np.abs(np.diff(a, axis=0)).mean()
    return float(0.5 * (dx + dy))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    for c in (os.path.join(HERE, "src"),
              os.path.join(HERE, "..", "core", "src"),
              os.environ.get("FORGEX_SRC", "")):
        if c and os.path.isfile(os.path.join(c, "model.py")):
            sys.path.insert(0, os.path.abspath(c)); break

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) or {}
    if a.arch:
        sys.path.insert(0, HERE)
        from arch.registry import ARCHS
        m = ARCHS[a.arch](cfg.get("ch"), cfg.get("nb"))
    else:
        from model import Restorer
        m = Restorer(**{k: cfg[k] for k in ("ch", "nb", "scale", "res_scale") if k in cfg})
    m.load_state_dict(ck["state_dict"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = m.eval().to(dev)

    ids = sorted(os.path.splitext(os.path.basename(p))[0]
                 for p in glob.glob(os.path.join(a.data, "GT", "*.npy")))[::a.stride]
    if a.limit:
        ids = ids[:a.limit]

    rows = []
    with torch.inference_mode():
        for k in ids:
            gt = np.load(os.path.join(a.data, "GT", k + ".npy")).astype(np.float32)
            lr = np.load(os.path.join(a.data, "NoisyLR", k + ".npy")).astype(np.float32)
            t = torch.from_numpy(lr)[None, None].to(dev)
            out = m(t).clamp(0, 1)[0, 0].cpu().numpy()
            bic = F.interpolate(t, scale_factor=2, mode="bicubic",
                                align_corners=False).clamp(0, 1)[0, 0].cpu().numpy()
            eg, em, eb = hf_energy(gt), hf_energy(out), hf_energy(bic)
            gg, gm, gb = grad_mag(gt), grad_mag(out), grad_mag(bic)
            # how textured is this image? (share of GT energy above half-Nyquist)
            tot = float((np.abs(np.fft.fft2(gt - gt.mean())) ** 2).sum())
            rows.append((k, eg / tot, em / max(eg, 1e-12), eb / max(eg, 1e-12),
                         gm / max(gg, 1e-12), gb / max(gg, 1e-12),
                         hf_corr(out, gt), hf_corr(bic, gt)))

    A = np.array([r[1:] for r in rows], dtype=np.float64)
    tex, hm, hb, gm_, gb_, cm, cb = (A[:, i] for i in range(7))

    print(f"\n=== {a.tag or a.ckpt}   n={len(rows)} ===")
    print(f"{'':16}{'HF corr':>10}{'HF ratio':>11}{'GRAD ratio':>12}")
    print(f"{'':16}{'(detail)':>10}{'(amount)':>11}{'(amount)':>12}")
    print("-" * 50)
    print(f"{'model':16}{cm.mean():>10.4f}{hm.mean():>11.4f}{gm_.mean():>12.4f}")
    print(f"{'bicubic':16}{cb.mean():>10.4f}{hb.mean():>11.4f}{gb_.mean():>12.4f}")
    print()
    print("  HF corr   is the one that matters: does our high-frequency content land")
    print("            WHERE the ground truth has structure? 1.0 = yes, 0.0 = it is noise.")
    print("  HF ratio  is how MUCH high frequency we produce vs the GT. 1.0 = right amount,")
    print("            <1 = smoothed away, >1 = invented. Bicubic scores high here only")
    print("            because it passes the input speckle through -- see its HF corr.")
    print(f"\nimages where the model's detail is better LOCATED than bicubic's: "
          f"{int((cm > cb).sum())}/{len(rows)}")
    print(f"images where the model EXCEEDS the ground truth (hallucination): "
          f"{int((hm > 1.0).sum())}/{len(rows)}")

    o = np.argsort(tex)
    q = np.array_split(o, 4)
    print(f"\nby texture quartile of the ground truth (Q1 smoothest -> Q4 finest):")
    print(f"{'':6}{'texture':>10}{'corr model':>12}{'corr bicubic':>14}{'HF model':>11}{'HF bicubic':>12}")
    for i, sl in enumerate(q):
        print(f"Q{i+1:<5}{tex[sl].mean():>10.4f}{cm[sl].mean():>12.4f}{cb[sl].mean():>14.4f}"
              f"{hm[sl].mean():>11.4f}{hb[sl].mean():>12.4f}")

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "texture", "hf_model", "hf_bicubic", "grad_model",
                        "grad_bicubic", "hfcorr_model", "hfcorr_bicubic"])
            for r in rows:
                w.writerow([r[0]] + [round(v, 6) for v in r[1:]])
        print(f"\nper-image rows -> {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
