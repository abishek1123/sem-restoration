"""
Train ANY registry architecture using the repo's own training loop, unmodified.

    python tools/train_arch.py --arch nafnet --out runs/nafnet-120 \
        --data ../train_data/train_data \
        --epochs 120 --seed 0 --split-seed 0 --amp

How the swap works: src/train.py builds its model on one line --
`model = Restorer(ch=a.ch, nb=a.nb)` -- resolving `Restorer` from its module
globals at call time. We import train.py, rebind that name to the architecture
we want, and hand control over. src/train.py is never edited and never forked,
so the data, degradation engine, split, loss, optimiser, schedule, seed and
epoch count are byte-identical for every row of the comparison table.

The architecture is the only variable. That is the whole point.

--ch defaults to the width that puts this architecture within a couple of
percent of the shipped model's 1,368,705 parameters, so the comparison is at a
matched budget rather than a matched hyper-parameter.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # experiments/
DEFAULT_REPO = os.path.normpath(os.path.join(HERE, "..", "core"))


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("-h", "--help", action="store_true")
    a, rest = ap.parse_known_args()

    sys.path.insert(0, HERE)
    from arch.registry import ARCHS, DEFAULT_NB, match_width, TARGET_PARAMS

    if a.help:
        print(__doc__)
        print("architectures:", ", ".join(ARCHS))
        return
    if a.arch not in ARCHS:
        sys.exit(f"unknown --arch {a.arch!r}. choices: {', '.join(ARCHS)}")

    src = os.path.join(a.repo, "src")
    if not os.path.isdir(src):
        sys.exit(f"no src/ under --repo {a.repo}")
    sys.path.insert(0, src)

    nb = DEFAULT_NB[a.arch]
    if "--nb" in rest:
        nb = int(rest[rest.index("--nb") + 1])
    if "--ch" not in rest:
        # restormer's matcher also returns its chosen block layout; take the first three
        ch, n, err = match_width(a.arch, nb)[:3]
        rest += ["--ch", str(ch)]
        print(f"[train_arch] {a.arch}: matched ch={ch} nb={nb} -> {n:,} params "
              f"({err:+.1%} vs the shipped {TARGET_PARAMS:,})")
    # NAFNet and Restormer take their depth from a block layout, not from --nb,
    # so DEFAULT_NB is None for them. Never forward a literal "None" to an int arg.
    if "--nb" not in rest and nb is not None:
        rest += ["--nb", str(nb)]

    # record which architecture produced this run, next to the checkpoints
    if "--out" in rest:
        out = rest[rest.index("--out") + 1]
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "arch.txt"), "w") as f:
            f.write(a.arch + "\n")

    import train                                                    # noqa: E402
    train.Restorer = ARCHS[a.arch]          # <-- the entire swap
    sys.argv = ["train.py"] + rest
    print(f"[train_arch] handing off to src/train.py with: {' '.join(rest)}\n")
    train.main()


if __name__ == "__main__":
    main()
