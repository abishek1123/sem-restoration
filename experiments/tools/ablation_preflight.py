"""Check everything the ablation needs BEFORE committing hours of GPU time.

    python tools/ablation_preflight.py

Each check is independent and reports on its own line, so one failure does not
hide the others. Exit code 0 only if every check passes.
"""
import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # experiments/
REPO = os.path.normpath(os.path.join(HERE, "..", "core"))
DATA = os.path.normpath(os.path.join(HERE, "..", "data_sub700"))
TEST = os.path.normpath(os.path.join(HERE, "..", "test_data"))

ok, bad = [], []


def check(label, fn):
    # label FIRST and flushed: `import torch` on Windows loads several hundred MB
    # of CUDA DLLs and can sit for a minute, and a silent gap looks like a hang.
    print(f"  .... {label}", end="", flush=True)
    t0 = time.perf_counter()
    try:
        detail = fn()
        dt = time.perf_counter() - t0
        ok.append(label)
        print(f"\r  PASS  {label}" + (f"  -- {detail}" if detail else "")
              + (f"  [{dt:.0f}s]" if dt > 2 else ""), flush=True)
    except Exception as e:
        bad.append((label, e))
        print(f"\r  FAIL  {label}" + " " * 20, flush=True)
        print(f"        {type(e).__name__}: {e}", flush=True)


VENV = os.path.normpath(os.path.join(HERE, "..", "venv", ".venv",
                                     "Scripts", "python.exe"))

print(f"\nablation preflight")
print(f"  experiments   : {HERE}")
print(f"  repo   : {REPO}")
print(f"  python : {sys.executable}")
if os.path.isfile(VENV) and os.path.normcase(sys.executable) != os.path.normcase(VENV):
    print(f"\n  NOTE: this is NOT the venv that trained the shipped models.")
    print(f"        torch/lpips/einops/timm live in:")
    print(f"          {VENV}")
    print(f"        re-run with that interpreter if the package checks below fail:")
    print(f"          & '{VENV}' tools\\ablation_preflight.py")
print()

print("packages")
for mod in ("torch", "numpy", "lpips"):
    def _m(m=mod):
        v = importlib.import_module(m)
        return f"{m} {getattr(v, '__version__', '?')}"
    check(f"import {mod}", _m)


def _cuda():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device -- --amp will fail and training will be "
                           "unusably slow on CPU")
    return torch.cuda.get_device_name(0)


check("CUDA available", _cuda)

print("\ndata")
for label, d, need in (("train set", DATA, 1), ("test set", TEST, 1)):
    def _d(d=d, need=need, label=label):
        if not os.path.isdir(d):
            raise FileNotFoundError(d)
        n = {}
        for sub in ("GT", "NoisyLR"):
            p = os.path.join(d, sub)
            if not os.path.isdir(p):
                raise FileNotFoundError(p)
            n[sub] = len([f for f in os.listdir(p) if f.endswith(".npy")])
        if n["GT"] != n["NoisyLR"]:
            raise ValueError(f"unpaired: GT {n['GT']} vs NoisyLR {n['NoisyLR']}")
        if n["GT"] < need:
            raise ValueError("empty")
        return f"{n['GT']} paired .npy"
    check(f"{label}  {os.path.basename(d)}", _d)

print("\nrepo trainer")


def _src():
    src = os.path.join(REPO, "src")
    if not os.path.isdir(src):
        raise FileNotFoundError(src)
    sys.path.insert(0, src)
    return src


check("core/src present", _src)


def _train():
    import train
    for flag in ("iters", "p_real", "wide_p", "w_lpips", "n_val", "split_seed"):
        pass
    return "src/train.py imports"


check("import src/train.py", _train)

print("\narchitecture registry")
sys.path.insert(0, HERE)


def _reg():
    from arch.registry import ARCHS
    return f"{len(ARCHS)} architectures registered"


check("import arch.registry", _reg)


def _gated():
    # registry.py folds gated.py in behind a bare try/except, so an import error
    # inside gated.py removes these two rows SILENTLY rather than raising.
    import arch.gated                       # noqa: F401  -- raise it for real
    from arch.registry import ARCHS
    missing = [a for a in ("forgex", "forgex_gated", "forgex_gate") if a not in ARCHS]
    if missing:
        raise KeyError(f"not registered: {missing}")
    return "forgex, forgex_gated, forgex_gate"


check("ablation arms registered", _gated)


def _build():
    import torch
    from arch.registry import ARCHS, DEFAULT_NB, match_width, TARGET_PARAMS
    x = torch.randn(2, 1, 64, 64)
    out = []
    for a in ("forgex_gated", "forgex_gate", "forgex"):
        ch, n, err = match_width(a, DEFAULT_NB[a])
        m = ARCHS[a](ch, DEFAULT_NB[a]).eval()
        with torch.no_grad():
            y = m(x)
        if tuple(y.shape) != (2, 1, 128, 128):
            raise ValueError(f"{a} produced {tuple(y.shape)}, expected (2,1,128,128)")
        if y.dtype != torch.float32:
            raise ValueError(f"{a} produced {y.dtype}, expected float32")
        out.append(f"{a}=ch{ch}/{n:,}")
    return "  ".join(out) + f"  (target {TARGET_PARAMS:,})"


check("build + forward all three arms", _build)

print("\n" + "=" * 70)
if bad:
    print(f"{len(bad)} CHECK(S) FAILED -- fix these before running the ablation:\n")
    for label, e in bad:
        print(f"--- {label}")
        traceback.print_exception(type(e), e, e.__traceback__)
        print()
    sys.exit(1)
print(f"all {len(ok)} checks passed -- the ablation is safe to start")
print("=" * 70)
