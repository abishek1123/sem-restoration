#!/usr/bin/env python3
"""Fine-tune e1f_gate as a five-budget restoration model."""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from arch.multiexit import DEFAULT_EXITS, MultiExitGate, load_gate_backbone  # noqa: E402


def parse_exits(value):
    return tuple(int(x) for x in value.split(",") if x.strip())


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=("control", "shared", "adapter"), required=True)
    p.add_argument("--init", required=True)
    p.add_argument("--resume", default="", help="last.pt from an interrupted matching run")
    p.add_argument("--data", required=True)
    p.add_argument("--repo", default=os.path.normpath(os.path.join(ROOT, "..", "core")))
    p.add_argument("--out", required=True)
    p.add_argument("--exits", type=parse_exits, default=DEFAULT_EXITS)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--crop", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--aux-weight", type=float, default=0.5)
    p.add_argument("--distill-weight", type=float, default=0.1)
    p.add_argument("--w-ssim", type=float, default=0.15)
    p.add_argument("--w-grad", type=float, default=0.05)
    p.add_argument("--w-lpips", type=float, default=0.05)
    p.add_argument("--p-real", type=float, default=0.5)
    p.add_argument("--wide-p", type=float, default=0.5)
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.variant == "control":
        a.aux_weight = a.distill_weight = 0.0
    if a.smoke:
        a.epochs, a.iters, a.batch, a.crop = 1, 2, 2, 16
        a.workers, a.n_val, a.w_lpips = 0, 2, 0.0
    return a


@torch.no_grad()
def validate(model, loader, device, psnr_fn, ssim_fn):
    values = {d: {"psnr": [], "ssim": []} for d in model.exits}
    model.eval()
    for lr, gt, _ in loader:
        lr, gt = lr.to(device), gt.to(device)
        for d, out in model.forward_all(lr).items():
            out = out.clamp(0, 1)
            values[d]["psnr"].append(psnr_fn(out, gt))
            values[d]["ssim"].append(ssim_fn(out, gt))
    model.train()
    return {d: (float(np.mean(v["psnr"])), float(np.mean(v["ssim"])))
            for d, v in values.items()}


def save_checkpoint(path, model, epoch, args, metrics, opt, sched, frontier):
    torch.save(dict(state_dict=model.state_dict(), config=model.config, epoch=epoch,
                    args=vars(args), metrics=metrics, frontier=frontier,
                    opt=opt.state_dict(), sched=sched.state_dict()), path)


def main():
    a = parse_args()
    sys.path.insert(0, os.path.join(os.path.abspath(a.repo), "src"))
    from dataset import RestoreDataset, ValDataset, make_split
    from losses import RestorationLoss, charbonnier
    from metrics import psnr as psnr_fn, ssim as ssim_fn

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "log.csv")
    if os.path.isfile(log_path) and not a.resume:
        raise SystemExit(f"refusing to overwrite existing run: {log_path}; use a new --out")

    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) or {}
    ch, nb = int(cfg.get("ch", 53)), int(cfg.get("nb", 16))
    model_variant = "adapter" if a.variant == "adapter" else "shared"
    model = MultiExitGate(ch=ch, nb=nb, scale=int(cfg.get("scale", 2)),
                          res_scale=float(cfg.get("res_scale", 0.1)),
                          exits=a.exits, variant=model_variant)
    new_keys = load_gate_backbone(model, ck)
    model.to(device)
    print(f"device={device} variant={a.variant} exits={model.exits} "
          f"params={model.n_params():,} new_adapter_tensors={len(new_keys)}", flush=True)

    gt_dir, lr_dir = os.path.join(a.data, "GT"), os.path.join(a.data, "NoisyLR")
    train_ids, val_ids = make_split(gt_dir, n_val=a.n_val, seed=a.split_seed)
    if a.smoke:
        train_ids, val_ids = train_ids[:8], val_ids[:2]
    train_ds = RestoreDataset(gt_dir, lr_dir, train_ids, crop=a.crop, p_real=a.p_real,
                              seed=a.seed, length=a.iters * a.batch, wide_p=a.wide_p)
    val_ds = ValDataset(gt_dir, lr_dir, val_ids)
    train_dl = DataLoader(train_ds, batch_size=a.batch, shuffle=True,
                          num_workers=a.workers, pin_memory=device.type == "cuda",
                          drop_last=True, persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    full_loss = RestorationLoss(w_ssim=a.w_ssim, w_grad=a.w_grad,
                                w_lpips=a.w_lpips).to(device)
    exit_loss = RestorationLoss(w_ssim=a.w_ssim, w_grad=a.w_grad, w_lpips=0.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5,
                            betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(a.epochs * a.iters, 1), eta_min=a.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp and device.type == "cuda")

    start_epoch = 0
    if a.resume:
        resume = torch.load(a.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume["state_dict"])
        opt.load_state_dict(resume["opt"])
        sched.load_state_dict(resume["sched"])
        start_epoch = int(resume["epoch"]) + 1
        print(f"resumed {a.resume} at epoch {start_epoch}", flush=True)

    fields = ["epoch", "train_loss", "lr", "secs", "frontier"]
    for d in model.exits:
        fields += [f"psnr_d{d}", f"ssim_d{d}"]
    old_rows = []
    if a.resume and os.path.isfile(log_path):
        with open(log_path, newline="") as old:
            old_rows = list(csv.DictReader(old))
    mode = "a" if old_rows else "w"
    with open(log_path, mode, newline="") as logf:
        writer = csv.DictWriter(logf, fieldnames=fields)
        if not old_rows:
            writer.writeheader()
        best_full = max((float(r[f"psnr_d{model.exits[-1]}"]) for r in old_rows),
                        default=-float("inf"))
        best_frontier = max((float(r["frontier"]) for r in old_rows),
                            default=-float("inf"))
        for epoch in range(start_epoch, a.epochs):
            model.train()
            total_loss, t0 = 0.0, time.time()
            for lr, gt in train_dl:
                lr = lr.to(device, non_blocking=True)
                gt = gt.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                    outputs = model.forward_all(lr)
                full, _ = full_loss(outputs[model.exits[-1]].float(), gt.float())
                loss = full
                shallow = model.exits[:-1]
                if a.aux_weight > 0 and shallow:
                    aux = []
                    teacher = outputs[model.exits[-1]].detach()
                    for d in shallow:
                        item, _ = exit_loss(outputs[d].float(), gt.float())
                        if a.distill_weight > 0:
                            item = item + a.distill_weight * charbonnier(outputs[d], teacher)
                        aux.append(item)
                    loss = loss + a.aux_weight * torch.stack(aux).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                total_loss += float(loss.detach())

            metrics = validate(model, val_dl, device, psnr_fn, ssim_fn)
            frontier = float(np.mean([metrics[d][0] for d in model.exits]))
            elapsed = time.time() - t0
            row = dict(epoch=epoch, train_loss=total_loss / max(len(train_dl), 1),
                       lr=sched.get_last_lr()[0], secs=round(elapsed, 1), frontier=frontier)
            for d, (p, s) in metrics.items():
                row[f"psnr_d{d}"], row[f"ssim_d{d}"] = p, s
            writer.writerow(row)
            logf.flush()
            save_checkpoint(os.path.join(a.out, "last.pt"), model, epoch, a, metrics,
                            opt, sched, frontier)
            full_psnr = metrics[model.exits[-1]][0]
            if full_psnr > best_full:
                best_full = full_psnr
                save_checkpoint(os.path.join(a.out, "best_full.pt"), model, epoch, a,
                                metrics, opt, sched, frontier)
            if frontier > best_frontier:
                best_frontier = frontier
                save_checkpoint(os.path.join(a.out, "best_frontier.pt"), model, epoch, a,
                                metrics, opt, sched, frontier)
            summary = " ".join(f"d{d}={metrics[d][0]:.3f}/{metrics[d][1]:.4f}"
                               for d in model.exits)
            print(f"epoch {epoch}: loss={row['train_loss']:.4f} {summary} "
                  f"frontier={frontier:.3f} ({elapsed:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
