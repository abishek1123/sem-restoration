"""
Extra training seeds for the principal model (Proposed method 1 = e1f_gate).

    python tools/run_seeds.py --smoke     # ~2 min wiring check, writes runs/seedsmoke-*
    python tools/run_seeds.py             # seed 1, then seed 2 (~11-12 h each on the laptop)
    python tools/run_seeds.py --status    # progress and ETA, trains nothing

Reviewer comment 7 asks for >= 3 independent training runs of the principal model.
Seed 0 already exists (..\runs\e1f_gate, best.pt sha1 61587e96f554, trained on A100s).
This driver trains seeds 1 and 2 with EXACTLY the seed-0 recipe from tools/e1.sh:

    --arch e1f_gate --ch 53 --epochs 120 (500 iters x batch 32, src/train.py defaults)
    --split-seed 0 --amp --p-real 0.5 --wide-p 0.5 --w-lpips 0.05 --w-grad 0.05
    data ../train_data/train_data (200 val pairs, split seed 0)

Only --seed and --out change. Re-running the command resumes from last.pt, so a
sleep, crash or reboot costs at most one epoch. A finished seed is skipped.
Children are launched with sys.executable, so run this with the venv Python.
"""
import argparse, csv, os, subprocess, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # experiments/
DATA = os.path.normpath(os.path.join(HERE, "..", "train_data", "train_data"))
EPOCHS = 120
RECIPE = ["--arch", "e1f_gate", "--ch", "53", "--split-seed", "0", "--amp",
          "--p-real", "0.5", "--wide-p", "0.5", "--w-lpips", "0.05", "--w-grad", "0.05"]


def epochs_done(out):
    p = os.path.join(out, "log.csv")
    if not os.path.isfile(p):
        return 0, []
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    return len(rows), rows


def status(seeds):
    for s in seeds:
        out = os.path.join(HERE, "runs", f"e1f_gate-s{s}")
        n, rows = epochs_done(out)
        if not n:
            print(f"seed {s}: not started")
            continue
        secs = [float(r["secs"]) for r in rows[-5:]]
        best = max(float(r["val_psnr"]) for r in rows)
        eta = (EPOCHS - n) * sum(secs) / len(secs) / 3600
        print(f"seed {s}: {n}/{EPOCHS} epochs | last val PSNR {float(rows[-1]['val_psnr']):.3f} "
              f"| best {best:.3f} | {secs[-1]:.0f} s/epoch | ETA {eta:.1f} h")


def run(cmd, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print("\n$ " + " ".join(cmd[1:]) + "\n", flush=True)
    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        log.write("\n$ " + " ".join(cmd) + "\n")
        p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); log.write(line); log.flush()
        return p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]

    if a.status:
        return status(seeds)
    if not os.path.isdir(os.path.join(DATA, "GT")):
        sys.exit(f"training data not found: {DATA}")
    try:
        import torch
        print(f"python {sys.executable}\ntorch {torch.__version__} | cuda {torch.cuda.is_available()}"
              + (f" | {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
        if not torch.cuda.is_available():
            sys.exit("CUDA not available -- run with the venv venv Python on the GPU laptop.")
    except ImportError:
        sys.exit("torch not importable -- run with ..\\venv\\.venv\\Scripts\\python.exe")

    for s in seeds:
        if a.smoke:
            out = os.path.join("runs", f"seedsmoke-s{s}-{int(time.time())}")
            extra = ["--epochs", "1", "--iters", "20", "--n-val", "10"]
        else:
            out = os.path.join("runs", f"e1f_gate-s{s}")
            done, _ = epochs_done(os.path.join(HERE, out))
            if done >= EPOCHS:
                print(f"seed {s}: already complete ({done} epochs), skipping"); continue
            extra = ["--epochs", str(EPOCHS)]
            last = os.path.join(HERE, out, "last.pt")
            if os.path.isfile(last):
                extra += ["--resume", last]
                print(f"seed {s}: resuming after epoch {done}")
        cmd = [sys.executable, "-u", os.path.join("tools", "train_arch.py"), *RECIPE,
               "--data", DATA, "--out", out, "--seed", str(s), "--workers", str(a.workers), *extra]
        rc = run(cmd, os.path.join(HERE, "logs", f"e1f_gate-s{s}{'-smoke' if a.smoke else ''}.log"))
        if rc != 0:
            sys.exit(f"seed {s} exited with code {rc}; re-run the same command to resume.")
    print("\nall requested seeds finished." if not a.smoke else "\nsmoke test passed.")
    if not a.smoke:
        status(seeds)


if __name__ == "__main__":
    main()
