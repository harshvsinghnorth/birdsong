"""
A tougher test: recordings uploaded AFTER the training data was collected.

The original test set came from the same download as the training data and has
only quality A/B clips. This one takes newer uploads, quality A to C, which is
much closer to what someone will actually put into the app. None of these can
have been seen in training, because every id is above the newest one we have.
"""

import csv
import os
import random
import time
from pathlib import Path

import requests

from .config import RANDOM_SEED, ROOT

API = "https://xeno-canto.org/api/3/recordings"


def newest_training_id():
    with open(ROOT / "data" / "splits.csv", encoding="utf-8") as f:
        return max(int(r["id"]) for r in csv.DictReader(f))


def download(species, out_dir, per_species=15):
    """Returns [(path, species)]. Never raises: a failed clip is just skipped."""
    key = os.environ.get("XC_API_KEY")
    if not key:
        print("[fresh test] XC_API_KEY not set -- skipping this test", flush=True)
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng, clips, first = random.Random(RANDOM_SEED), [], newest_training_id() + 1
    for sp in species:
        try:
            r = requests.get(API, timeout=60, params={
                "query": f'sp:"{sp}" nr:{first}-9999999 len:3-60', "key": key, "per_page": 500})
            r.raise_for_status()
            recs = [x for x in r.json()["recordings"]
                    if x.get("q") in ("A", "B", "C") and x.get("file") and int(x["id"]) >= first]
        except Exception as e:
            # Print the type only: the full message contains the key.
            print(f"[fresh test] {sp}: {type(e).__name__}", flush=True)
            continue
        recs.sort(key=lambda x: int(x["id"]))            # so the seed picks the same clips
        for x in rng.sample(recs, min(per_species, len(recs))):
            ext = x.get("file-name", "").rsplit(".", 1)[-1].lower()
            dest = out_dir / f"XC{x['id']}.{ext if ext in ('mp3', 'wav') else 'mp3'}"
            try:
                if not dest.exists():
                    a = requests.get(x["file"], timeout=120)
                    a.raise_for_status()
                    dest.write_bytes(a.content)
                    time.sleep(0.2)                      # be polite to a free archive
                clips.append((str(dest), sp))
            except Exception as e:
                print(f"[fresh test] skip XC{x['id']}: {type(e).__name__}", flush=True)
    print(f"[fresh test] {len(clips)} new recordings ready", flush=True)
    return clips
