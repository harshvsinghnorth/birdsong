# Bird Species Classification from Acoustic Recordings

**[Try the live demo](https://huggingface.co/spaces/Harshv2005/birdsong)**: upload a bird recording and get the likely species.

Multi-species bird identification from audio: 30 European species, log-mel
spectrograms, a convolutional neural network, and an honest evaluation protocol.

University AI course project (CSE3705). The working system, the experiment
log and the figures below are all in this repository.

---

## Run it yourself

```bash
pip install -r requirements.txt
python app.py                          # web demo at http://localhost:7860
python -m src.predict recording.mp3    # or from the command line
```

The trained weights (1.6 MB) are included, so no training or download is needed.

---

## Results

30 species · 4,500 Xeno-canto recordings · 675 held-out test recordings ·
**scored per recording, not per window** · chance accuracy = 0.033

| Model | Features | Val acc | **Test acc** | Test macro-F1 |
|---|---|---|---|---|
| Random Forest (300 trees) | 20 MFCCs, mean + std (40-d) | 0.578 | **0.597** | 0.597 |
| Small CNN from scratch (4 blocks, 396k params, 30 epochs, no augmentation) | log-mel, 128 × 313 | 0.867 | **0.883** | 0.882 |
| **EfficientNet-B0**, pretrained on photos, fine-tuned with augmentation (4.0M params) | log-mel, 128 × 313 | 0.950 | **0.947** | 0.947 |

**On new recordings.** The test set above comes from the same download as the
training data. A tougher test uses 430 recordings uploaded afterwards, with
quality A to C instead of only A and B:

| Model | Same-source test (675) | New recordings (430) | Right answer in top 3 (new) |
|---|---|---|---|
| Small CNN from scratch | 0.883 | 0.588 | 0.707 |
| **EfficientNet-B0 + augmentation (the app)** | **0.947** | **0.802** | **0.905** |

Most of the gain came from pretraining: on validation, augmentation alone made
the small CNN slightly worse (0.846), pretraining alone reached 0.944, and both
together 0.950. The model was chosen on validation only.

The rest of this section describes the first model, the small CNN.

The small CNN improves on the classical baseline by **28.6 percentage points** on the
same split, the same cached spectrograms and the same scoring code.

Raw numbers including per-class recall: [`outputs/rf/results_rf.json`](outputs/rf/results_rf.json),
[`outputs/cnn/results_cnn.json`](outputs/cnn/results_cnn.json).

### Training

![CNN training curves](outputs/cnn/training_curves.png)

Loss and recording-level validation macro-F1 over 30 epochs. The jumpy phase up
to epoch 17 is the high-learning-rate regime; cosine decay smooths it after
that. The widening gap between the two loss curves is the onset of overfitting,
and is what augmentation would address. Best epoch was
the last, so a longer run might improve it slightly.

### Confusion

![CNN confusion matrix, test set](outputs/cnn/confusion_cnn_test.png)

Row-normalised, so rows are true species and the diagonal *is* per-class recall.
Errors are diffuse rather than concentrated in pairs; the clearest surviving
confusion is Crow against Jay. The Random Forest's matrix is at
[`outputs/rf/confusion_rf_test.png`](outputs/rf/confusion_rf_test.png) for comparison.

### Per-species

Floor rose from 0.32 (Random Forest) to 0.70 (CNN). Six species reach 1.00 on
test — Robin, Blue Tit, Treecreeper, Chiffchaff, Wren, Tawny Owl — all with one
distinctive, stereotyped vocalisation.

The Random Forest's three hardest species (Great Tit, House Sparrow, Starling)
all stay in the CNN's bottom eight, which suggests part of the difficulty lies
in the birds rather than the model. The explanations below are hypotheses, not
yet tested:

| Species | CNN test recall | Why it is hard |
|---|---|---|
| Skylark | 0.70 | Long unbroken song streams; selected windows all resemble each other |
| Great Tit | 0.73 | One of the largest song repertoires of any European bird |
| Song Thrush | 0.74 | Repeated-phrase structure overlaps with other thrushes |
| Starling | 0.78 | A mimic — its errors scatter across many species |

---

## What makes the number trustworthy

Two choices do most of the work, and both are easy to get wrong:

**Split by recording, never by window.** Windows from one recording overlap by
50% and share the same bird, microphone and background. If they land in both
train and test, the model is scored on data it has effectively seen. The split
is made at recording level, stratified by species, and **frozen** to
[`data/splits.csv`](data/splits.csv) — no notebook recomputes it. Validation
(0.867) and test (0.883) agreeing to within two points is what an uncontaminated
split looks like.

**Score per recording, not per window.** Training runs on 5-second windows, but
the unit anyone cares about is the recording. Window probabilities are averaged
per recording before any metric is computed. This is worth about 6 points
(0.827 → 0.883), because windows containing no call get outvoted — the
weak-label problem, measured rather than asserted.

**A weakness we measured and report rather than hide:** 181 of 217 test
recordists (83%) also appear in training, and contribution is highly
concentrated — the top 10 of 552 recordists supply 31.7% of the dataset. A model
could therefore score partly by recognising recording equipment. A
recordist-grouped split would be the control for this; it has not been run. See
[`outputs/eda/`](outputs/eda/).

---

## Method

| Stage | What happens |
|---|---|
| **Data** | 4,500 Xeno-canto recordings, 30 species, 150 each, quality A/B, 3–60 s |
| **Preprocess** | 32 kHz mono → 5 s windows (50% overlap) → 128-band log-mel (50 Hz–16 kHz) → per-example normalisation |
| **Window selection** | Top 5 windows per recording by energy in the 1–10 kHz band |
| **Cache** | 20,483 windows stored as uint8 `(5, 128, 313)` arrays |
| **Model** | 4 × [Conv3×3 → BN → ReLU → MaxPool2], 32→64→128→256, global average pooling, linear |
| **Loss** | Per-class binary cross-entropy — *not* softmax |
| **Training** | AdamW, lr 1e-3 cosine decay, batch 64, mixed precision, best-val-F1 checkpoint |
| **Evaluation** | Recording-level accuracy, macro-F1, per-class recall worst-first, row-normalised confusion matrix |

**Why BCE and not softmax:** real soundscapes contain several species at once,
so the problem is multi-label. Committing to BCE now means out-of-domain
soundscape data can be introduced later without changing the model, the loss or
the metrics.

**Why 32 kHz:** bird calls carry real energy above 8 kHz. The Goldcrest in this
species set sits at roughly 7–8 kHz, right at the 8 kHz limit of 16 kHz audio.

**Why per-example normalisation:** recordings come from 552 different people
with different equipment. Normalising each example rather than the dataset stops
the model learning a particular microphone as a shortcut for a species.

**Why these 30 species:** chosen for acoustic interest, not for recording counts
(every candidate exceeded the 150 cap). Confusable groups were kept on purpose —
two thrushes, three tits, four finches, three very high-frequency species, three
corvids — so the confusion matrix is informative. Acoustically isolated species
(Cuckoo, Swift, Kestrel) were excluded because they would be near-free correct
predictions that inflate accuracy without testing anything.

---

## Repository layout

```
src/config.py        all audio + dataset parameters (change here, not inline)
src/fetch_data.py    Xeno-canto API v3 survey
src/preprocess.py    audio -> windows -> log-mel, plus sanity_check()
src/split.py         recording-level train/val/test split, frozen to CSV
src/build_cache.py   one-time spectrogram precompute
src/dataset.py       BirdWindows: window items, multi-hot labels, rec_id
src/model.py         BirdCNN and the pretrained EfficientNet-B0
src/augment.py       noise, overlapping birds, microphone differences
src/improve.py       trains and compares the improved models
src/fresh_test.py    test on recordings newer than the training data
src/train.py         training loop
src/evaluate.py      shared scoring used by EVERY model
src/baseline_rf.py   Random Forest on MFCCs
src/eda.py           recordist analysis
src/predict.py       identify the species in one file
src/compare_pooling.py  window-selection comparison
app.py               web demo
models/birdcnn.pth   weights used by the app (birdcnn_v1.pth: first small CNN)

notebooks/kaggle_download.py   audio acquisition, run on Kaggle
data/splits.csv                the frozen split (committed)
outputs/                       results, figures
docs/LOG.md                    lab log: every step, decision and dead end
```

---

## Reproducing

Code lives here; audio and GPU live on Kaggle. Each notebook starts by cloning
this repository.

**1. Survey the species.** Needs a free Xeno-canto API key — the v2 API was
retired and v3 requires one. Get it from <https://xeno-canto.org/account>.

```bash
setx XC_API_KEY "your-key"      # then reopen the terminal
python -m src.fetch_data survey # writes data/species_shortlist.csv
```

**2. Download the audio — on Kaggle, not locally.** Xeno-canto rate-limits
residential connections to roughly 13 kB/s per IP, which puts a full download at
over a day. The same request from a Kaggle notebook runs at ~780 kB/s. Paste
[`notebooks/kaggle_download.py`](notebooks/kaggle_download.py) into a notebook
with Internet enabled and the key in Kaggle Secrets, then use **Save & Run All
(Commit)** — an interactive session's output is discarded. ~3 hours.

**3. Split, cache, train.** Attach the download's output as notebook input:

```bash
python -m src.split       <raw_dir> data/splits.csv
python -m src.build_cache <raw_dir> <cache_dir>
python -m src.baseline_rf <cache_dir> outputs/rf
python -m src.train       <cache_dir> outputs/cnn     # ~8 min on a T4
python -m src.eda --splits data/splits.csv --raw <raw_dir> --cache <cache_dir> --out outputs/eda
```

**Before training anything, look at the spectrograms.** Preprocessing bugs do
not crash — they quietly make a model mediocre while the blame falls on the
architecture.

```python
from src.preprocess import sanity_check
sanity_check(paths, "outputs/sanity.png")
```

---

## Window selection

Only the 5 loudest windows (1–10 kHz) of a recording are scored. After this
failed on a noisy Goldcrest clip, five alternatives were compared on the
validation set (`src/compare_pooling.py`). None beat it: 0.867 against 0.837–0.853.

---

## Limitations

- **Rougher audio is harder.** Accuracy falls from about 95% on clean recordings to
  about 80% on newer, more varied ones. Long field soundscapes are untested.
- **30 species only.** Any other bird is matched to one of the 30. The app says "not
  sure" when no species scores 50%, but it can still be confidently wrong.
- **Shared recordists.** 83% of test recordists also appear in training, so part
  of the accuracy could come from recognising equipment. Not yet controlled for.

[`docs/LOG.md`](docs/LOG.md) records each step, including the dead ends.

---

## Data and attribution

Training audio from [Xeno-canto](https://xeno-canto.org), a volunteer archive.
Every recording's recordist, licence and country is preserved in the
`metadata.jsonl` written at download time. Audio is not committed to this
repository.
