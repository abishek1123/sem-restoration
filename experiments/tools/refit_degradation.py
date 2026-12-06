#!/usr/bin/env python3
"""Re-fit the degradation law on a whole dataset, and model-select it.

    python tools/refit_degradation.py --data /root/work/newset --bins 12
    python tools/refit_degradation.py --data /root/work/train  --bins 12 --limit 1200

The law we published was fitted on 25-27 pairs. This runs it on every pair in a
directory, so the headline coefficients stop being an estimate from a handful of
images and become a measurement.

WHAT IT DOES

Writing m for the 2x2 block mean of the ground truth (the noise-free low-res
reference) and v for the within-block variance, the residual r = LR - m should have

    var(r) = sigma_add^2 + sigma_mul^2 * m^2 + c * v

Four candidate models are fitted on quantile bins of (m, v) and compared by BIC:

    M1  a + b*m^2 + c*v      SPECKLE   -- variance grows with signal squared
    M2  a + p*m   + c*v      POISSON   -- variance grows with signal
    M3  a + b*m^2 + p*m + c*v   both
    M4  a                    null      -- homoscedastic

BIC rather than R^2 because M3 nests M1 and M2 and will always fit better; BIC
charges it for the extra parameter. dBIC(M2 - M1) > 10 is decisive evidence for
speckle; > 100 is overwhelming.

It also reports:
  * the PER-IMAGE distribution of (sigma_add, sigma_mul, c), and whether the
    TRAIN ranges in src/degrade.py still bracket it -- that is the actionable
    question, because a parameter outside TRAIN is a degradation the generator
    never shows the model
  * residual skew and excess kurtosis, and the Gamma k they imply, against the
    GAMMA_K = 14 we ship
  * neighbour correlation of the residual, which must stay near zero for
    independent per-pixel draws to be faithful
"""
import argparse, glob, json, os, sys
import numpy as np

# The ranges currently shipped in src/degrade.py
SHIPPED_OBSERVED = dict(sigma_add=(0.000, 0.065), sigma_mul=(0.155, 0.258), c=(0.026, 0.234))
SHIPPED_TRAIN    = dict(sigma_add=(0.000, 0.094), sigma_mul=(0.116, 0.335), c=(0.016, 0.316))
SHIPPED_GAMMA_K  = 14.0


def block_stats(gt, f=2):
    """-> (m, v): the noise-free low-res reference and the within-block variance."""
    x = np.asarray(gt, dtype=np.float64)
    H, W = x.shape
    H, W = (H // f) * f, (W // f) * f
    b = x[:H, :W].reshape(H // f, f, W // f, f)
    m = b.mean(axis=(1, 3))
    v = (b ** 2).mean(axis=(1, 3)) - m * m
    return m, np.maximum(v, 0.0)


def bic(rss, n, k):
    return n * np.log(max(rss, 1e-300) / n) + k * np.log(n)


def fit(X, y, w=None):
    """Weighted least squares -> (coef, rss, adj_r2)."""
    if w is not None:
        s = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(X * s, y * np.sqrt(w), rcond=None)
    else:
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    rss = float((r ** 2).sum())
    tss = float(((y - y.mean()) ** 2).sum())
    n, k = len(y), X.shape[1]
    adj = 1 - (rss / max(n - k, 1)) / (tss / max(n - 1, 1)) if tss > 0 else float("nan")
    return coef, rss, adj


def bin_2d(m, v, r2, nb, min_count=30):
    """Quantile bins on (m, v); returns bin-mean m, v and bin var(r), plus counts."""
    mq = np.quantile(m, np.linspace(0, 1, nb + 1))
    vq = np.quantile(v, np.linspace(0, 1, nb + 1))
    mi = np.clip(np.searchsorted(mq[1:-1], m), 0, nb - 1)
    vi = np.clip(np.searchsorted(vq[1:-1], v), 0, nb - 1)
    key = mi * nb + vi
    out = []
    for k in np.unique(key):
        s = key == k
        n = int(s.sum())
        if n < min_count:
            continue
        out.append((m[s].mean(), v[s].mean(), r2[s].mean(), n))
    a = np.array(out, dtype=np.float64)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def per_image(m, v, r, nb=8, min_count=40):
    """Fit (sigma_add, sigma_mul, c) for a single image. None if ill-conditioned."""
    try:
        bm, bv, by, bn = bin_2d(m.ravel(), v.ravel(), (r ** 2).ravel(), nb, min_count)
    except Exception:
        return None
    if len(by) < 6:
        return None
    X = np.column_stack([np.ones_like(bm), bm ** 2, bv])
    coef, _, _ = fit(X, by, bn)
    a, b, c = coef
    if a < 0 or b < 0:
        return None
    return float(np.sqrt(a)), float(np.sqrt(b)), float(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="root holding GT/ and NoisyLR/")
    ap.add_argument("--bins", type=int, default=12, help="bins per axis for the global fit")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1, help="use every Nth image")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    ids = sorted(os.path.splitext(os.path.basename(p))[0]
                 for p in glob.glob(os.path.join(a.data, "GT", "*.npy")))[::a.stride]
    if a.limit:
        ids = ids[:a.limit]
    if not ids:
        sys.exit("no .npy under " + os.path.join(a.data, "GT"))

    M, V, R = [], [], []
    per, skipped = [], 0
    for k in ids:
        gt = np.load(os.path.join(a.data, "GT", k + ".npy")).astype(np.float64)
        lr = np.load(os.path.join(a.data, "NoisyLR", k + ".npy")).astype(np.float64)
        if gt.ndim == 3: gt = gt[..., 0]
        if lr.ndim == 3: lr = lr[..., 0]
        m, v = block_stats(gt)
        if m.shape != lr.shape:
            skipped += 1
            continue
        r = lr - m
        M.append(m.ravel()); V.append(v.ravel()); R.append(r.ravel())
        p = per_image(m, v, r)
        if p: per.append(p)
    m = np.concatenate(M); v = np.concatenate(V); r = np.concatenate(R)
    del M, V, R
    r2 = r ** 2

    print(f"\ndata     : {a.data}")
    print(f"images   : {len(ids)}   skipped {skipped}   pixels {len(m):,}")

    bm, bv, by, bn = bin_2d(m, v, r2, a.bins)
    n = len(by)
    one = np.ones_like(bm)
    models = {
        "M1  a + b*m^2 + c*v  (SPECKLE)": np.column_stack([one, bm ** 2, bv]),
        "M2  a + p*m   + c*v  (POISSON)": np.column_stack([one, bm, bv]),
        "M3  both":                       np.column_stack([one, bm ** 2, bm, bv]),
        "M4  a  (null)":                  one[:, None],
    }
    print(f"bins     : {n} (>= 30 px each), weighted by bin count\n")
    print(f"{'model':34}{'adj R2':>9}{'BIC':>12}")
    print("-" * 55)
    res = {}
    for name, X in models.items():
        coef, rss, adj = fit(X, by, bn)
        b_ = bic(rss, n, X.shape[1])
        res[name.split()[0]] = (coef, adj, b_)
        print(f"{name:34}{adj:>9.4f}{b_:>12.1f}")

    d = res["M2"][2] - res["M1"][2]
    print(f"\ndBIC (Poisson - speckle) = {d:>8.1f}   -> "
          f"{'SPECKLE decisively' if d > 100 else 'speckle' if d > 10 else 'INCONCLUSIVE'}")
    print(f"dBIC (M1 - M3)           = {res['M1'][2]-res['M3'][2]:>8.1f}   "
          f"(negative favours M1, the simpler model)")
    c1 = res["M1"][0]
    print(f"\nM1 coefficients: a={c1[0]:+.6f}  b={c1[1]:+.6f}  c={c1[2]:+.6f}")
    print(f"  -> sigma_add = {np.sqrt(max(c1[0],0)):.5f}   sigma_mul = {np.sqrt(max(c1[1],0)):.5f}   c = {c1[2]:.5f}")
    c3 = res["M3"][0]
    print(f"M3 Poisson term p = {c3[2]:+.6f}  "
          f"{'-- NEGATIVE, physically meaningless, so M1 ships' if c3[2] < 0 else ''}")

    if per:
        P = np.array(per)
        print(f"\n=== PER-IMAGE PARAMETERS ({len(P)} of {len(ids)} images fitted) ===")
        print(f"{'':11}{'mean':>9}{'p5':>9}{'p50':>9}{'p95':>9}{'min':>9}{'max':>9}"
              f"   {'shipped TRAIN':>20}{'covered':>9}")
        for i, nm in enumerate(("sigma_add", "sigma_mul", "c")):
            col = P[:, i]
            q = np.percentile(col, [5, 50, 95])
            lo, hi = SHIPPED_TRAIN[nm]
            out = int(((col < lo) | (col > hi)).sum())
            print(f"{nm:11}{col.mean():>9.4f}{q[0]:>9.4f}{q[1]:>9.4f}{q[2]:>9.4f}"
                  f"{col.min():>9.4f}{col.max():>9.4f}   {f'({lo:.3f}, {hi:.3f})':>20}"
                  f"{f'{len(col)-out}/{len(col)}':>9}")
        print("  'covered' = images whose fitted parameter falls inside the TRAIN range the")
        print("  generator samples. Anything outside is a degradation the model never sees.")

    # --- residual shape
    # POOLED moments are misleading: images have different noise levels, and a
    # mixture of same-shaped distributions with different variances has positive
    # excess kurtosis all by itself. So standardise each pixel by its OWN predicted
    # sd from the fitted M1 law before taking moments. That isolates the shape of
    # the noise family from the spread of noise LEVELS across the dataset.
    sd_pooled = r.std()
    z_pooled = r / sd_pooled
    skew_p = float((z_pooled ** 3).mean())
    kurt_p = float((z_pooled ** 4).mean() - 3.0)

    pred_var = np.maximum(c1[0] + c1[1] * m ** 2 + c1[2] * v, 1e-12)
    z = r / np.sqrt(pred_var)
    skew = float((z ** 3).mean())
    kurt = float((z ** 4).mean() - 3.0)

    print(f"\n=== RESIDUAL SHAPE ===")
    print(f"pooled (naive)          sd {sd_pooled:.5f}   skew {skew_p:+.4f}   excess kurtosis {kurt_p:+.4f}")
    print(f"standardised by the law            skew {skew:+.4f}   excess kurtosis {kurt:+.4f}   <-- the real shape")
    print(f"  (pooling mixes images with different noise LEVELS, which inflates kurtosis on its own)")
    sd = sd_pooled
    if skew > 0:
        print(f"implied Gamma k: from skew {4.0/skew**2:.1f}   from kurtosis "
              f"{6.0/kurt:.1f}" if kurt > 0 else f"implied Gamma k from skew {4.0/skew**2:.1f}")
    print(f"shipped GAMMA_K = {SHIPPED_GAMMA_K:.0f}  -> skew {2/np.sqrt(SHIPPED_GAMMA_K):.3f}, "
          f"excess kurtosis {6/SHIPPED_GAMMA_K:.3f}")

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"data": a.data, "images": len(ids), "pixels": int(len(m)), "bins": n,
                   "dBIC_poisson_minus_speckle": float(d),
                   "M1": [float(x) for x in c1],
                   "M3": [float(x) for x in c3],
                   "skew": skew, "excess_kurtosis": kurt,
                   "per_image_n": len(per),
                   "per_image_mean": (np.array(per).mean(0).tolist() if per else None)},
                  open(a.out, "w"), indent=1)
        print(f"\nwritten to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
