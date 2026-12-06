"""
EXIT-COUNT STUDY -- local, sequential, one GPU.

    .venv\\Scripts\\python.exe tools\\run_exitcount.py --dry-run
    .venv\\Scripts\\python.exe tools\\run_exitcount.py

Answers the one question the paper cannot currently answer with evidence: why
five exits? Five configurations, all `shared` variant, all fine-tuned from the
SAME e1f_gate init, same data, same budget, same seed. Only the exit SET moves,
so a difference is attributable to exit count and placement and to nothing else.

    e1  {16}                      single exit -- the no-multi-exit control
    e2  {3,16}                    coarsest useful pair
    e3  {3,10,16}
    e5  {3,6,10,13,16}            the shipped configuration
    e8  {2,4,6,8,10,12,14,16}     twice the exits, evenly spaced

What this does and does not establish. It is a controlled comparison AT A
REDUCED BUDGET on a 700-image subset, so the absolute per-exit PSNR here is
NOT the shipped model's and must not be quoted as such -- the shipped numbers
stay with the mx120 evidence. What transfers is the ORDERING and the shape of
the quality-vs-exit-count curve, which is what the design decision rests on.
"""
import argparse, csv, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # experiments/

CONFIGS = [
    ("e1", "16"),
    ("e2", "3,16"),
    ("e3", "3,10,16"),
    ("e5", "3,6,10,13,16"),
    ("e8", "2,4,6,8,10,12,14,16"),
]


def run(argv, log_path, label):
    """Stream a child to console and log. stdout+stderr merged IN THE CHILD and
    -u on the child, so a run that dies mid-way still leaves a readable log."""
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    cmd = [sys.executable, "-u"] + argv
    print(f"\n$ {' '.join(cmd[2:])}\n", flush=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        log.write(" ".join(cmd) + "\n\n"); log.flush()
        p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush(); log.write(line)
        p.wait(); log.write(f"\nexit code: {p.returncode}\n")
    if p.returncode:
        print(f"\n!! {label} failed, exit {p.returncode} -- see {log_path}", flush=True)
    return p.returncode


def epochs_done(d):
    p = os.path.join(d, "log.csv")
    if not os.path.isfile(p):
        return 0
    with open(p, newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-val", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=os.path.join("..", "data_sub700"))
    ap.add_argument("--test", default=os.path.join("..", "test_data"))
    ap.add_argument("--repo", default=os.path.join("..", "core"))
    ap.add_argument("--init", default=os.path.join("..", "checkpoints",
                                                   "e1f_gate-120--CANDIDATE.pt"))
    ap.add_argument("--only", default="", help="comma-separated config names")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.smoke:
        a.epochs, a.iters, a.n_val = 2, 20, 20
    want = {x.strip() for x in a.only.split(",") if x.strip()}
    configs = [c for c in CONFIGS if not want or c[0] in want]
    tag = f"ec-s{a.seed}"
    out_csv = os.path.join("results", f"exitcount_{tag}.csv")

    for d in ("runs", "results", "logs"):
        os.makedirs(os.path.join(HERE, d), exist_ok=True)

    init_abs = os.path.join(HERE, a.init)
    if not a.dry_run and not os.path.isfile(init_abs):
        sys.exit(f"init checkpoint not found: {init_abs}")

    print("Exit-count study")
    print(f"  python : {sys.executable}")
    print(f"  tag    : {tag}")
    print(f"  budget : {a.epochs} x {a.iters} = {a.epochs*a.iters} steps per config")
    print(f"  init   : {a.init}")
    print(f"  data   : {a.data}  ->  scored on {a.test}")
    print(f"  configs: {', '.join(n for n, _ in configs)}")
    if a.smoke:
        print("  SMOKE -- wiring only, numbers meaningless")

    done, failed = [], []
    for name, exits in configs:
        out = os.path.join("runs", f"{tag}-{name}")
        n = len(exits.split(","))
        print("\n" + "=" * 72)
        print(f" CONFIG {name}   {n} exit(s)   [{exits}]")
        print("=" * 72)

        if epochs_done(os.path.join(HERE, out)) >= a.epochs:
            print(f">>> already complete -- skipping training")
        else:
            argv = [os.path.join("tools", "train_multiexit.py"),
                    "--variant", "shared", "--init", a.init, "--data", a.data,
                    "--repo", a.repo, "--out", out, "--exits", exits,
                    "--epochs", str(a.epochs), "--iters", str(a.iters),
                    "--batch", str(a.batch), "--workers", str(a.workers),
                    "--n-val", str(a.n_val), "--seed", str(a.seed), "--amp"]
            if a.dry_run:
                print("  would run:", " ".join(argv))
            else:
                t0 = time.time()
                if run(argv, os.path.join(HERE, "logs", f"{tag}-{name}.log"),
                       f"config {name}") != 0:
                    failed.append(name); continue
                print(f"  {name} trained in {(time.time()-t0)/60:.1f} min")

        argv = [os.path.join("tools", "score_multiexit.py"),
                "--ckpt", os.path.join(out, "best_frontier.pt"),
                "--data", a.test, "--repo", a.repo,
                "--id", f"{tag}-{name}", "--out", out_csv]
        if a.dry_run:
            print("  would run:", " ".join(argv)); done.append(name); continue
        if run(argv, os.path.join(HERE, "logs", f"{tag}-{name}-score.log"),
               f"score {name}") != 0:
            failed.append(name); continue
        done.append(name)
        print(f"  scored -> {out_csv}")

    print("\n" + "=" * 72)
    print(f" {len(done)} of {len(configs)} configs complete")
    for n in failed:
        print(f"   FAILED {n}  -> logs/{tag}-{n}*.log")
    print("=" * 72)
    if not a.dry_run and done:
        print(f"\nnow:  python tools/report_exitcount.py --csv {out_csv}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
