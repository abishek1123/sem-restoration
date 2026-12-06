"""
Score one checkpoint on the organisers' test set, and time it honestly.

    python tools/score_arch.py --run runs/nafnet-120 --test ../test_data

Writes results/<run>.json and prints one line. Works for every registry
architecture because it rebuilds the model from the checkpoint's own `config`
plus the arch.txt that train_arch.py dropped beside it -- never from a guess.

Timing is measured two ways, because they answer different questions:
  ms/image      pure model compute, batched, GPU-synchronised, warm
  end_to_end    the whole run including startup, the way the provider measures it
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REPO = os.path.normpath(os.path.join(HERE, "..", "core"))


def load_model(run_dir, ckpt_name="last.pt"):
    sys.path.insert(0, HERE)
    from arch.registry import ARCHS, build

    ap = os.path.join(run_dir, "arch.txt")
    arch = open(ap).read().strip() if os.path.isfile(ap) else "forgex"
    ck = torch.load(os.path.join(run_dir, ckpt_name), map_location="cpu",
                    weights_only=False)
    cfg = ck.get("config", {}) or {}
    ch = cfg.get("ch"); nb = cfg.get("nb")
    m = ARCHS[arch](ch, nb)
    m.load_state_dict(ck["state_dict"])
    return m.eval(), arch, ck


def score(model, test_dir, device, repo, batch=32):
    sys.path.insert(0, os.path.join(repo, "src"))
    from metrics import psnr, ssim, lpips                           # noqa: E402

    gt_dir = os.path.join(test_dir, "GT")
    lr_dir = os.path.join(test_dir, "NoisyLR")
    names = sorted(f for f in os.listdir(gt_dir) if f.endswith(".npy"))
    model = model.to(device)

    P, S, L, outs = [], [], [], {}
    t_compute = 0.0
    for i in range(0, len(names), batch):
        chunk = names[i:i + batch]
        x = torch.from_numpy(np.stack([np.load(os.path.join(lr_dir, n)).astype("float32")
                                       for n in chunk]))[:, None].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", enabled=device.type == "cuda"):
            y = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_compute += time.perf_counter() - t0
        y = torch.nan_to_num(y.float(), 0.0, 1.0, 0.0).clamp(0, 1).cpu()
        for n, yi in zip(chunk, y):
            outs[n] = yi[0].numpy()

    for n in names:
        g = torch.from_numpy(np.load(os.path.join(gt_dir, n)).astype("float32"))[None, None]
        q = torch.from_numpy(outs[n])[None, None]
        P.append(psnr(q, g)); S.append(ssim(q, g))
        L.append(lpips(q.to(device), g.to(device), device=device))

    lv = [v for v in L if v == v]
    return dict(n=len(names),
                psnr=float(np.mean(P)), ssim=float(np.mean(S)),
                lpips=float(np.mean(lv)) if lv else float("nan"),
                ms_per_img=1000.0 * t_compute / len(names))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--test", default=os.path.join(HERE, "..", "test_data"))
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    t0 = time.perf_counter()
    model, arch, ck = load_model(a.run, a.ckpt)
    dev = torch.device(a.device)
    r = score(model, a.test, dev, a.repo, a.batch)
    r.update(arch=arch, run=os.path.basename(a.run.rstrip("/\\")),
             params=sum(p.numel() for p in model.parameters()),
             epoch=ck.get("epoch", -1), config=ck.get("config", {}),
             device=str(dev), end_to_end_s=time.perf_counter() - t0)

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    dst = os.path.join(HERE, "results", r["run"] + ".json")
    with open(dst, "w") as f:
        json.dump(r, f, indent=2)
    print(f"{r['arch']:<12} {r['params']:>10,}  PSNR {r['psnr']:7.3f}  "
          f"SSIM {r['ssim']:.5f}  LPIPS {r['lpips']:.5f}  "
          f"{r['ms_per_img']:6.2f} ms/img   -> results/{r['run']}.json")


if __name__ == "__main__":
    main()
