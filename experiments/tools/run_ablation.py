"""
ForgeX component ablation -- driver. One knob per arm, a report after each.

    .venv\\Scripts\\python.exe tools\\run_ablation.py --smoke
    .venv\\Scripts\\python.exe tools\\run_ablation.py
    .venv\\Scripts\\python.exe tools\\run_ablation.py --arms no_norm
    .venv\\Scripts\\python.exe tools\\run_ablation.py --dry-run

Replaces run_ablation.ps1. The PowerShell version kept failing on things that
have nothing to do with the experiment -- stderr becoming error records, a
function returning its own pipeline output, Tee-Object's -Encoding not existing
before PowerShell 6. None of that exists here, and the interpreter running this
file is the interpreter used for every child process, so torch can never go
missing halfway through.

Every arm differs from the baseline in EXACTLY ONE setting. src/train.py is never
edited: tools/train_arch.py rebinds the model class and hands over, so data,
split, degradation engine, loss, optimiser, schedule, seed, epochs, batch and
crop are identical across arms. The architecture or the one data knob is the only
variable.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # experiments/

# arch, then the single knob that moves relative to the baseline
# arch, then the single OPTION that differs from the baseline. A dict, not a
# list, so the value REPLACES the baseline's rather than being appended after it
# -- relying on argparse taking the last of two duplicate flags is not a thing
# an experiment's correctness should rest on.
SPEC = {
    "baseline":    ("forgex_gated", {}),
    "no_gate":     ("forgex",       {}),
    "no_norm":     ("forgex_gate",  {}),
    "synth_only":  ("forgex_gated", {"--p-real": "0.0"}),
    "narrow_only": ("forgex_gated", {"--wide-p": "0.0"}),
    # the far end of each data knob. With the baseline at 0.5 and the arms above
    # at 0.0, these two turn a single point into a three-point DOSE-RESPONSE:
    #   wide_p   0.0 (narrow_only) / 0.5 (baseline) / 1.0 (wide_all)
    #   p_real   0.0 (synth_only)  / 0.5 (baseline) / 1.0 (real_only)
    # A monotone curve is far harder to explain away than one arm, and it is the
    # first thing a reviewer asks for after a single-point ablation.
    "wide_all":    ("forgex_gated", {"--wide-p": "1.0"}),
    "real_only":   ("forgex_gated", {"--p-real": "1.0"}),
    # OUR OWN contributions, ablated on the shipped gate backbone. no_gate and
    # no_norm test components INHERITED from NAFNet; these two test what we added.
    "no_stem":     ("forgex_gated_nostem", {}),
    "no_skip":     ("forgex_gated_noskip", {}),
}
ORDER = ["no_gate", "no_norm", "no_stem", "no_skip",
         "synth_only", "narrow_only", "wide_all", "real_only"]


def run(argv, log_path, label):
    """Stream a child process to console and log at once. -> exit code.

    stdout and stderr are merged in the CHILD, so ordering is preserved and no
    shell layer can reinterpret a warning as a failure. -u on the child keeps the
    stream live, so a run that dies mid-way still leaves a readable log.
    """
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    cmd = [sys.executable, "-u"] + argv
    print(f"\n$ {' '.join(cmd[2:])}\n", flush=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        p.wait()
        log.write(f"\nexit code: {p.returncode}\n")
    if p.returncode != 0:
        print(f"\n!! {label} failed, exit {p.returncode}", flush=True)
        print(f"   full output: {os.path.relpath(log_path, HERE)}", flush=True)
    return p.returncode


def epochs_done(run_dir):
    p = os.path.join(run_dir, "log.csv")
    if not os.path.isfile(p):
        return 0
    with open(p, newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-val", type=int, default=60)
    ap.add_argument("--data", default=os.path.join("..", "data_sub700"))
    ap.add_argument("--test", default=os.path.join("..", "test_data"))
    ap.add_argument("--arms", default=",".join(ORDER))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print commands, run nothing")
    a = ap.parse_args()

    if a.smoke:
        a.epochs, a.iters, a.n_val = 2, 20, 20
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    for arm in arms:
        if arm not in SPEC or arm == "baseline":
            sys.exit(f"bad arm {arm!r}. choose from: {', '.join(ORDER)}")

    tag = f"abl-s{a.seed}"
    common = {"--data": a.data, "--epochs": str(a.epochs), "--iters": str(a.iters),
              "--batch": str(a.batch), "--workers": str(a.workers), "--crop": "64",
              "--seed": str(a.seed), "--split-seed": "0", "--n-val": str(a.n_val),
              "--p-real": "0.5", "--wide-p": "0.5", "--w-lpips": "0.05"}
    FLAGS = ["--amp"]          # valueless switches

    def build_args(extra):
        opts = dict(common)
        opts.update(extra)                      # the knob replaces, never duplicates
        out = []
        for k, v in opts.items():
            out += [k, v]
        return out + FLAGS

    for d in ("runs", "results", os.path.join("results", "ablation"), "logs"):
        os.makedirs(os.path.join(HERE, d), exist_ok=True)

    print("ForgeX component ablation")
    print(f"  python : {sys.executable}")
    print(f"  tag    : {tag}")
    print(f"  budget : {a.epochs} epochs x {a.iters} iters = {a.epochs * a.iters} steps per arm")
    print(f"  data   : {a.data} (train)  {a.test} (score)")
    print(f"  arms   : baseline, {', '.join(arms)}")
    if a.smoke:
        print("  SMOKE MODE -- numbers are meaningless, this proves the wiring only")
    if a.dry_run:
        print("  DRY RUN -- nothing will be executed")

    def train(arm):
        arch, extra = SPEC[arm]
        out = os.path.join("runs", f"{tag}-{arm}")
        done = epochs_done(os.path.join(HERE, out))
        if arm == "baseline":
            knob = "(none -- this is the reference)"
        elif extra:
            knob = " ".join(f"{k} {v}" for k, v in extra.items())
        else:
            knob = f"architecture only ({arch} instead of forgex_gated)"
        print("\n" + "=" * 72)
        print(f" ARM {arm}   arch={arch}   knob: {knob}")
        print("=" * 72)
        if done >= a.epochs:
            print(f">>> already complete ({done} epochs) -- skipping training")
            return 0
        # the arm's own flags go LAST so they override the matching common entry
        argv = ([os.path.join("tools", "train_arch.py"), "--arch", arch, "--out", out]
                + build_args(extra))
        if a.dry_run:
            print("  would run:", " ".join(argv))
            return 0
        t0 = time.time()
        rc = run(argv, os.path.join(HERE, "logs", f"{tag}-{arm}.log"), f"arm {arm}")
        if rc == 0:
            print(f"  {arm} trained in {(time.time() - t0) / 60:.1f} min")
        return rc

    def report(arm):
        sweep_csv = os.path.join("results", f"abl_sweep_{arm}.csv")
        if not a.skip_sweep:
            argv = [os.path.join("tools", "sweep_arch.py"), "--runs", "runs",
                    "--data", a.test, "--only", f"{tag}-baseline,{tag}-{arm}",
                    "--out", sweep_csv]
            if a.dry_run:
                print("  would run:", " ".join(argv))
            else:
                print(f"\n--- noise sweep: baseline vs {arm} ---")
                if run(argv, os.path.join(HERE, "logs", f"{tag}-{arm}-sweep.log"),
                       f"sweep {arm}") != 0:
                    print("  sweep failed -- the report will say so and continue")
        argv = [os.path.join("tools", "report_ablation.py"), "--arm", arm,
                "--tag", tag, "--test", a.test, "--sweep", sweep_csv]
        if a.dry_run:
            print("  would run:", " ".join(argv))
            return 0
        print(f"\n--- paired report: {arm} ---")
        return run(argv, os.path.join(HERE, "logs", f"{tag}-{arm}-report.log"),
                   f"report {arm}")

    rc = train("baseline")
    if rc != 0:
        sys.exit(rc)

    done, failed = [], []
    for arm in arms:
        if train(arm) != 0:
            failed.append((arm, "training"))
            continue
        if report(arm) != 0:
            failed.append((arm, "report"))
            continue
        done.append(arm)
        md = os.path.join("results", "ablation", f"ABLATION_{arm}_{tag}.md")
        print(f"\n  report -> {md}")
        print(f"  arms finished: {', '.join(done)}")

    print("\n" + "=" * 72)
    print(f" {len(done)} of {len(arms)} arms complete")
    if failed:
        for arm, where in failed:
            print(f"   FAILED  {arm}  (at {where})  -> logs/{tag}-{arm}*.log")
    print("=" * 72)
    for arm in done:
        print(f"  results/ablation/ABLATION_{arm}_{tag}.md")
    if "narrow_only" in done:
        print("\nnarrow_only must be read on the SWEEP, not the 297-image score: dropping")
        print("the wide degradation family should help in distribution and hurt outside it.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
