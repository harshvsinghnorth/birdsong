"""
Train three candidate models and compare them fairly with the current one.

    python -m src.improve <cache_dir> <out_dir>

Two ideas, each also tested without the other, so we know which one helped:
  - augmentation:  practise on noisy, overlapping versions of the audio
  - pretraining:   start from a network that already learned to see

The winner is chosen on VAL only. Then, once, the current model and the winner
are scored on the original test set and on new recordings (fresh_test.py).
"""

import argparse
import json
import multiprocessing as mp
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .augment import augment
from .config import RANDOM_SEED, ROOT, TOP_K_WINDOWS
from .dataset import BirdWindows
from .evaluate import aggregate_by_recording, recording_labels
from .fresh_test import download
from .model import build_model, count_params
from .predict import load_model
from .preprocess import process_file
from .train import seed_everything

# The first model: a small CNN trained from scratch (src/train.py).
MODEL_PATH = ROOT / "models" / "birdcnn_v1.pth"

#            name                             architecture     augment epochs  lr
CANDIDATES = [
    ("small CNN + augmentation",          "cnn",             True,  40, 1e-3),
    ("pretrained",                        "efficientnet_b0", False, 15, 1e-3),
    ("pretrained + augmentation",         "efficientnet_b0", True,  25, 1e-3),
]


def on_device(ds, device):
    """The whole split fits in GPU memory as uint8, so no data loader is needed."""
    y = torch.zeros(len(ds), ds.n_classes)
    y[torch.arange(len(ds)), torch.from_numpy(ds.labels)] = 1
    return torch.from_numpy(ds.specs).to(device), y.to(device)


@torch.no_grad()
def window_probs(model, specs, device, batch=128):
    model.eval()
    out = []
    for i in range(0, len(specs), batch):
        x = specs[i:i + batch].to(device).float()[:, None] / 255
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            z = model(x)
        out.append(torch.sigmoid(z.float()).cpu().numpy())
    return np.concatenate(out)


def recording_probs(model, ds, specs, device):
    _, probs = aggregate_by_recording(window_probs(model, specs, device), ds.rec_ids)
    return probs, recording_labels(ds.labels, ds.rec_ids)


def metrics(probs, y):
    pred = probs.argmax(1)
    return {"accuracy": float((pred == y).mean()),
            "top3": float(np.mean([t in p.argsort()[-3:] for p, t in zip(probs, y)])),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "n": int(len(y))}


def fit(name, arch, use_aug, epochs, lr, train, val, val_specs, species, device, batch, path):
    seed_everything(RANDOM_SEED)
    X, Y = train
    model = build_model(arch, len(species), pretrained=True).to(device)
    print(f"\n=== {name}: {count_params(model):,} parameters, {epochs} epochs ===", flush=True)
    steps = epochs * (len(X) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    # Warm-up first: large early steps would wreck the pretrained weights.
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn, best, t0 = nn.BCEWithLogitsLoss(), -1.0, time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        order, total = torch.randperm(len(X), device=device), 0.0
        for i in range(0, len(X) - batch + 1, batch):
            idx = order[i:i + batch]
            x, y = X[idx].float()[:, None] / 255, Y[idx]
            if use_aug:
                x, y = augment(x, y)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.detach()
        m = metrics(*recording_probs(model, val, val_specs, device))
        star = ""
        if m["macro_f1"] > best:
            best, star = m["macro_f1"], " *best*"
            torch.save({"model": model.state_dict(), "species": species,
                        "arch": arch, "epoch": epoch}, path)
        print(f"  epoch {epoch:2d}  loss {float(total) / (len(X) // batch):.4f}  "
              f"val acc {m['accuracy']:.3f}  F1 {m['macro_f1']:.3f}  "
              f"[{(time.time() - t0) / 60:.1f} min]{star}", flush=True)


def not_sure_threshold(probs, y, target=0.95):
    """Lowest top score at which val answers are at least `target` correct."""
    top, right = probs.max(1), probs.argmax(1) == y
    for t in np.arange(0.05, 0.95, 0.05):
        if (top >= t).any() and right[top >= t].mean() >= target:
            return round(float(t), 2)
    return 0.9


def _specs(path):
    """Same steps as the app: loudest 5 windows, 8-bit rounding."""
    try:
        return np.round(np.stack(process_file(path, top_k=TOP_K_WINDOWS)) * 255).astype(np.uint8)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=None, help="override, for a quick check")
    ap.add_argument("--per-species", type=int, default=15)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)

    current, species = load_model(MODEL_PATH)
    # Outside out_dir, so other people's recordings are not saved in the output.
    clips = []
    dl = threading.Thread(target=lambda: clips.extend(
        download(species, "/tmp/fresh_clips", args.per_species)), daemon=True)
    dl.start()                                # downloads while the GPU trains

    train_ds, val_ds, test_ds = (BirdWindows(args.cache_dir, s, species=species)
                                 for s in ("train", "val", "test"))
    train = on_device(train_ds, device)
    val_specs, test_specs = (torch.from_numpy(d.specs).to(device) for d in (val_ds, test_ds))

    current.to(device)
    results = {"val": {"current app": metrics(*recording_probs(current, val_ds, val_specs, device))}}
    print("current app on val:", results["val"]["current app"], flush=True)

    paths = {}
    for name, arch, use_aug, epochs, lr in CANDIDATES:
        paths[name] = out / (name.replace(" + ", "_").replace(" ", "_") + ".pth")
        fit(name, arch, use_aug, args.epochs or epochs, lr, train, val_ds, val_specs,
            species, device, args.batch, paths[name])
        results["val"][name] = metrics(*recording_probs(
            load_model(paths[name])[0].to(device), val_ds, val_specs, device))
        (out / "results_improve.json").write_text(json.dumps(results, indent=2))

    winner = max(results["val"], key=lambda n: results["val"][n]["macro_f1"])
    results["winner"] = winner
    contenders = {"current app": current}
    if winner != "current app":
        contenders[winner] = load_model(paths[winner])[0].to(device)
    best = contenders[winner]

    threshold = not_sure_threshold(*recording_probs(best, val_ds, val_specs, device))
    results["threshold"] = threshold
    ckpt = torch.load(paths.get(winner, MODEL_PATH), map_location="cpu", weights_only=True)
    torch.save({**ckpt, "threshold": threshold}, out / "birdcnn.pth")

    results["test"] = {n: metrics(*recording_probs(m, test_ds, test_specs, device))
                       for n, m in contenders.items()}

    if dl.is_alive():
        print("\nwaiting for the new recordings to finish downloading...", flush=True)
    dl.join()
    if clips:
        # "spawn": a forked copy of a process that already uses the GPU can hang.
        with mp.get_context("spawn").Pool(4) as pool:
            specs = pool.map(_specs, [p for p, _ in clips], chunksize=4)
        ok = [(s, species.index(sp)) for s, (_, sp) in zip(specs, clips) if s is not None]
        y = np.array([label for _, label in ok])
        results["fresh"], results["fresh_per_species"] = {}, {}
        for n, m in contenders.items():
            probs = np.stack([window_probs(m, torch.from_numpy(s), device).mean(0) for s, _ in ok])
            pred, sure = probs.argmax(1), probs.max(1) >= threshold
            results["fresh"][n] = metrics(probs, y)
            results["fresh_per_species"][n] = {
                species[c]: round(float((pred[y == c] == c).mean()), 2) for c in np.unique(y)}
            if n == winner:
                results["fresh_when_sure"] = {
                    "answers": float(sure.mean()),
                    "accuracy": float((pred[sure] == y[sure]).mean()) if sure.any() else None}
    (out / "results_improve.json").write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 66)
    for split in ("val", "test", "fresh"):
        if split in results:
            n = next(iter(results[split].values()))["n"]
            print(f"{split.upper()} ({n} recordings)".ljust(36) + "accuracy  in top 3  macro-F1")
            for name, m in results[split].items():
                print(f"  {name:34}{m['accuracy']:.3f}     {m['top3']:.3f}     {m['macro_f1']:.3f}")
    print(f"winner on val: {winner}   'not sure' below {threshold}")
    if "fresh_when_sure" in results:
        print("winner on FRESH when sure:", results["fresh_when_sure"])
    print("=" * 66)


if __name__ == "__main__":
    main()
