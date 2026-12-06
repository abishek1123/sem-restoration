#!/usr/bin/env python3
"""Refuse paid training unless hardware, data and checkpoint are the expected ones."""
import argparse
import glob
import hashlib
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from arch.attn import E1  # noqa: E402
from arch.multiexit import MultiExitGate, load_gate_backbone  # noqa: E402


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def count_pairs(root):
    gt = {os.path.splitext(os.path.basename(x))[0] for x in glob.glob(os.path.join(root, "GT", "*.npy"))}
    lr = {os.path.splitext(os.path.basename(x))[0] for x in glob.glob(os.path.join(root, "NoisyLR", "*.npy"))}
    return len(gt), len(lr), len(gt & lr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--min-gpus", type=int, default=3)
    p.add_argument("--expected-train", type=int, default=4785)
    a = p.parse_args()
    failures = []

    ngpu = torch.cuda.device_count()
    print(f"CUDA devices: {ngpu}")
    for i in range(ngpu):
        prop = torch.cuda.get_device_properties(i)
        print(f"  {i}: {prop.name}, {prop.total_memory / 2**30:.1f} GiB")
    if ngpu < a.min_gpus:
        failures.append(f"need at least {a.min_gpus} visible GPUs")

    for label, root, expected in (("train", a.data, a.expected_train), ("test", a.test, 297)):
        counts = count_pairs(root)
        print(f"{label}: GT={counts[0]} LR={counts[1]} paired={counts[2]}")
        if counts != (expected, expected, expected):
            failures.append(f"{label} expected {expected} exact pairs")

    digest = sha1(a.init)
    print(f"checkpoint sha1: {digest}")
    if digest != "61587e96f554f32d7538651664b58e4dfe02f2ac":
        failures.append("initial checkpoint is not e1f_gate-120--CANDIDATE.pt")

    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    base = E1["e1f_gate"](53, 16).eval()
    base.load_state_dict(ck["state_dict"])
    candidate = MultiExitGate(variant="adapter").eval()
    load_gate_backbone(candidate, ck)
    x = torch.rand(1, 1, 16, 16)
    with torch.inference_mode():
        diff = float((base(x) - candidate(x)).abs().max())
    print(f"full-depth compatibility max_abs_diff: {diff}")
    if diff != 0.0:
        failures.append("multi-exit full depth changed the submitted model")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(1)
    print("MULTIEXIT READY")


if __name__ == "__main__":
    main()
