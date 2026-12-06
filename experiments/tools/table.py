"""Assemble every results/*.json into the comparison table.

    python tools/table.py                 # printed table
    python tools/table.py --csv out.csv   # and a csv

Sorted by PSNR. Deltas are against whichever row is named `forgex` -- the
shipped architecture -- so every number reads as "what this architecture buys
or costs against what we ship."
"""
import argparse
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="")
    a = ap.parse_args()

    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(HERE, "results", "*.json")))]
    if not rows:
        raise SystemExit("no results/*.json yet -- run tools/score_arch.py first")
    rows.sort(key=lambda r: -r["psnr"])
    base = next((r for r in rows if r["arch"] == "forgex"), None)

    head = f"{'architecture':<14}{'run':<20}{'params':>11}{'PSNR':>9}{'dPSNR':>8}" \
           f"{'SSIM':>9}{'LPIPS':>9}{'ms/img':>9}{'speed':>8}"
    print("\n" + head); print("-" * len(head))
    for r in rows:
        dp = r["psnr"] - base["psnr"] if base else float("nan")
        sp = base["ms_per_img"] / r["ms_per_img"] if base and r["ms_per_img"] else float("nan")
        mark = "  <-- SHIPPED ARCH" if r is base else ""
        print(f"{r['arch']:<14}{r['run']:<20}{r['params']:>11,}{r['psnr']:>9.3f}"
              f"{dp:>+8.3f}{r['ssim']:>9.5f}{r['lpips']:>9.5f}"
              f"{r['ms_per_img']:>9.2f}{sp:>7.2f}x{mark}")
    print()
    if base:
        print("dPSNR and speed are relative to `forgex`, the shipped architecture.")
        print("Every row: same data, same degradation engine, same split, same loss,")
        print("same optimiser, same schedule, same seed, same epochs. Only the")
        print("architecture differs, at a matched parameter budget.\n")

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["arch", "run", "params", "epoch", "psnr", "ssim", "lpips",
                        "ms_per_img", "n_images", "device"])
            for r in rows:
                w.writerow([r["arch"], r["run"], r["params"], r.get("epoch", -1),
                            round(r["psnr"], 4), round(r["ssim"], 5), round(r["lpips"], 5),
                            round(r["ms_per_img"], 3), r["n"], r.get("device", "")])
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
