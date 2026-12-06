#!/usr/bin/env python3
"""Fold arch/gated.py and arch/scaled.py into the registry. Idempotent.

    python tools/register_scaled.py          # patch
    python tools/register_scaled.py --check  # report only

registry.py already chains one matcher for the external architectures. This
appends a second link to that chain rather than editing anything above it, so
the six in-repo architectures and the five external ones keep working exactly as
they did even if this block raises.
"""
import argparse, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG = os.path.join(ROOT, "arch", "registry.py")
MARK = "# ---- ForgeX capacity study: gated + scaled"

BLOCK = '''

''' + MARK + '''
# Appended by tools/register_scaled.py. Each import is guarded on its own, so a
# missing file removes its rows and breaks nothing else.
try:
    from .attn import E1 as _E1, E1_NB as _E1_NB, match_width as _e1_match
    ARCHS.update(_E1)
    DEFAULT_NB.update(_E1_NB)
except Exception:
    _E1 = {}

try:
    from .gated import GATED as _GT, GATED_NB as _GT_NB
    ARCHS.update(_GT)
    DEFAULT_NB.update(_GT_NB)
except Exception:
    _GT = {}

try:
    from .scaled import (SCALED as _SC, SCALED_NB as _SC_NB,
                         match_width as _sc_match)
    ARCHS.update(_SC)
    DEFAULT_NB.update(_SC_NB)
    _chain_match = match_width

    def match_width(name, nb=None, target=TARGET_PARAMS, lo=4, hi=512):   # noqa: F811
        """Scaled architectures solve their own width; everything else falls
        through to the chain that was already here."""
        if name in _E1:
            return _e1_match(name, nb=nb, target=target)
        if name in _SC:
            return _sc_match(name, nb=nb, target=target)
        return _chain_match(name, nb=nb, target=target, lo=lo, hi=hi)
except Exception:
    _SC = {}
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    if not os.path.isfile(REG):
        sys.exit("no %s -- run this from inside experiments/" % REG)
    src = open(REG).read()

    if MARK in src:
        print("already registered (marker found in arch/registry.py)")
    elif a.check:
        print("NOT registered -- run without --check to patch")
        return
    else:
        open(REG + ".bak", "w").write(src)
        with open(REG, "a") as f:
            f.write(BLOCK)
        print("patched arch/registry.py  (original kept as registry.py.bak)")

    sys.path.insert(0, ROOT)
    from arch.registry import ARCHS, DEFAULT_NB
    print("\n%d architectures registered:" % len(ARCHS))
    for n in sorted(ARCHS):
        print("   %-20s nb=%s" % (n, DEFAULT_NB.get(n)))


if __name__ == "__main__":
    main()
