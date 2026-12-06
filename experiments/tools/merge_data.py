#!/usr/bin/env python3
"""Merge the original corpus and finalDataset into one training root, safely.

    python merge_data.py --a <original>/train_data \
                         --b <finalDataset>/train_data_excluded \
                         --out /workspace/data

Copies (never moves) both sets into one GT/ + NoisyLR/ pair with a flat, unique
numbering, and REFUSES to merge if the two sets share any image.

Why the duplicate check matters: if an image appears in both sets and lands on
opposite sides of the train/val split, the validation score is measuring memorised
training data. That is silent, and it inflates every number afterwards.
"""
import argparse, glob, hashlib, os, shutil, sys


def md5(p, buf=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(buf), b""):
            h.update(c)
    return h.hexdigest()


def inventory(root):
    gt = {os.path.splitext(os.path.basename(f))[0]: f
          for f in glob.glob(os.path.join(root, "GT", "*.npy"))}
    lr = {os.path.splitext(os.path.basename(f))[0]: f
          for f in glob.glob(os.path.join(root, "NoisyLR", "*.npy"))}
    paired = sorted(set(gt) & set(lr))
    return gt, lr, paired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true",
                    help="merge even if duplicates are found (records them)")
    x = ap.parse_args()

    ga, la, pa = inventory(x.a)
    gb, lb, pb = inventory(x.b)
    print(f"A  {x.a}\n   GT {len(ga)}  NoisyLR {len(la)}  paired {len(pa)}")
    print(f"B  {x.b}\n   GT {len(gb)}  NoisyLR {len(lb)}  paired {len(pb)}")
    for n, g, l, p in (("A", ga, la, pa), ("B", gb, lb, pb)):
        if len(g) != len(p) or len(l) != len(p):
            print(f"   WARNING {n}: {len(g)-len(p)} GT and {len(l)-len(p)} LR files are unpaired "
                  f"and will be skipped")

    print("\nhashing for duplicates ...")
    ha = {md5(ga[i]): i for i in pa}
    dups = [(ha[h], i) for i in pb for h in (md5(gb[i]),) if h in ha]
    if dups:
        print(f"  *** {len(dups)} DUPLICATE images between A and B ***")
        for a_, b_ in dups[:10]:
            print(f"      A/{a_}.npy == B/{b_}.npy")
        if not x.force:
            sys.exit("\nrefusing to merge. Re-run with --force to merge anyway "
                     "(duplicates will be taken from A only).")
    else:
        print("  no duplicates -- the two sets are disjoint")

    os.makedirs(os.path.join(x.out, "GT"), exist_ok=True)
    os.makedirs(os.path.join(x.out, "NoisyLR"), exist_ok=True)
    seen, k, manifest = set(), 0, []
    for src, g, l, p in ((os.path.basename(x.a.rstrip("/\\")), ga, la, pa),
                         (os.path.basename(x.b.rstrip("/\\")), gb, lb, pb)):
        for i in p:
            h = md5(g[i])
            if h in seen:
                continue
            seen.add(h)
            new = "%06d" % k; k += 1
            shutil.copy2(g[i], os.path.join(x.out, "GT", new + ".npy"))
            shutil.copy2(l[i], os.path.join(x.out, "NoisyLR", new + ".npy"))
            manifest.append((new, src, i))
    with open(os.path.join(x.out, "MANIFEST.csv"), "w", newline="") as f:
        f.write("new_id,source,original_id\n")
        for r in manifest:
            f.write("%s,%s,%s\n" % r)

    print(f"\nwrote {k} pairs to {x.out}")
    print(f"  GT      {len(os.listdir(os.path.join(x.out,'GT')))}")
    print(f"  NoisyLR {len(os.listdir(os.path.join(x.out,'NoisyLR')))}")
    print(f"  MANIFEST.csv maps every new id back to its source set and original id")


if __name__ == "__main__":
    main()
