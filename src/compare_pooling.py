"""
Which windows should decide the answer for a whole recording?

The app keeps the 5 LOUDEST windows and averages them. On a noisy Goldcrest
clip the loudest windows were background noise, and the window where the model
was 94% sure of Goldcrest was thrown away before scoring. This compares that
rule with alternatives that score every window first.

The rule is chosen on VAL. Test is then scored for the current and the chosen
rule only. No retraining is involved.

    python -m src.compare_pooling <raw_dir>
"""

import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from .config import ROOT, TOP_K_WINDOWS
from .predict import load_model
from .preprocess import (load_audio, mel_spectrogram, normalize,
                         rank_windows_by_energy, slice_windows)


def best_k(k):
    """Per species, average its k highest-scoring windows."""
    return lambda p, loud: np.sort(p, axis=0)[-k:].mean(axis=0)


# p: (windows, species) scores.  loud: window indices, loudest first.
RULES = {
    "loudest 5 (current)": lambda p, loud: p[loud[:TOP_K_WINDOWS]].mean(axis=0),
    "mean of all": lambda p, loud: p.mean(axis=0),
    "best 1 (max)": best_k(1),
    "best 2": best_k(2),
    "best 3": best_k(3),
    "best 5": best_k(5),
}


def _init():
    global MODEL
    torch.set_num_threads(1)     # one thread per worker, or they fight for cores
    MODEL, _ = load_model()


def score_windows(path):
    try:
        windows = slice_windows(load_audio(path))
        x = np.stack([normalize(mel_spectrogram(w)) for w in windows])
        x = (np.round(x * 255) / 255).astype(np.float32)     # as in the cache
        with torch.no_grad():
            p = torch.sigmoid(MODEL(torch.from_numpy(x).unsqueeze(1))).numpy()
        return p, rank_windows_by_energy(windows)
    except Exception as e:
        return f"{Path(path).name}: {type(e).__name__}: {e}"


def evaluate(split, raw_dir, species, pool):
    with open(ROOT / "data" / "splits.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    out = pool.map(score_windows, [str(Path(raw_dir) / r["file"]) for r in rows], chunksize=4)
    bad = [o for o in out if isinstance(o, str)]
    if bad:
        print(f"{len(bad)} files failed, e.g. {bad[0]}")
    ok = [(species.index(r["species"]), o) for r, o in zip(rows, out) if not isinstance(o, str)]
    if not ok:
        sys.exit("no recordings could be read -- check <raw_dir>")
    y = np.array([label for label, _ in ok])
    results = {}
    for name, rule in RULES.items():
        pred = np.array([rule(p, loud).argmax() for _, (p, loud) in ok])
        results[name] = (float((pred == y).mean()), float(f1_score(y, pred, average="macro")))
    return results, len(ok)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m src.compare_pooling <raw_dir>")
    _, species = load_model()
    with Pool(os.cpu_count(), initializer=_init) as pool:
        val, n = evaluate("val", sys.argv[1], species, pool)
        print(f"\nVAL ({n} recordings)          accuracy  macro-F1")
        for name, (acc, f1) in val.items():
            print(f"  {name:24} {acc:.3f}     {f1:.3f}")
        current = next(iter(RULES))
        chosen = max(val, key=lambda k: val[k][1])
        test, n = evaluate("test", sys.argv[1], species, pool)
    print(f"\nchosen on val: {chosen}")
    print(f"TEST ({n} recordings)")
    for name in dict.fromkeys([current, chosen]):
        print(f"  {name:24} {test[name][0]:.3f}     {test[name][1]:.3f}")
