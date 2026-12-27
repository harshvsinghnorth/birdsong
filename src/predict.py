"""
Identify the species in one audio file.

    python -m src.predict recording.mp3

Uses the same process_file() and top-k window selection as the training cache.
That is deliberate: if inference prepared audio even slightly differently from
training, nothing would crash -- predictions would just quietly get worse.
"""

import sys
from pathlib import Path

import numpy as np
import torch

from .config import ROOT, TOP_K_WINDOWS
from .model import build_model
from .preprocess import process_file

MODEL_PATH = ROOT / "models" / "birdcnn.pth"

ENGLISH = {
    "Aegithalos caudatus": "Long-tailed Tit", "Alauda arvensis": "Skylark",
    "Anthus trivialis": "Tree Pipit", "Carduelis carduelis": "Goldfinch",
    "Certhia brachydactyla": "Short-toed Treecreeper", "Chloris chloris": "Greenfinch",
    "Corvus corone": "Carrion Crow", "Cyanistes caeruleus": "Blue Tit",
    "Dendrocopos major": "Great Spotted Woodpecker", "Emberiza citrinella": "Yellowhammer",
    "Erithacus rubecula": "Robin", "Fringilla coelebs": "Chaffinch",
    "Garrulus glandarius": "Jay", "Hirundo rustica": "Barn Swallow",
    "Luscinia megarhynchos": "Nightingale", "Motacilla alba": "White Wagtail",
    "Parus major": "Great Tit", "Passer domesticus": "House Sparrow",
    "Phylloscopus collybita": "Chiffchaff", "Pica pica": "Magpie",
    "Picus viridis": "Green Woodpecker", "Regulus regulus": "Goldcrest",
    "Serinus serinus": "Serin", "Sitta europaea": "Nuthatch",
    "Strix aluco": "Tawny Owl", "Sturnus vulgaris": "Starling",
    "Sylvia atricapilla": "Blackcap", "Troglodytes troglodytes": "Wren",
    "Turdus merula": "Blackbird", "Turdus philomelos": "Song Thrush",
}


def load_model(path=MODEL_PATH):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    # The species order comes from the checkpoint, never from a list typed
    # here: output neuron i only means something relative to that order.
    model = build_model(ckpt.get("arch", "cnn"), len(ckpt["species"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["species"]


@torch.no_grad()
def predict(path, model, species):
    """Returns (ranked [(species, score)], spectrogram of the clearest window)."""
    specs = np.stack(process_file(path, top_k=TOP_K_WINDOWS))
    specs = np.round(specs * 255) / 255      # same 8-bit rounding as the cache
    x = torch.from_numpy(specs.astype(np.float32)).unsqueeze(1)
    probs = torch.sigmoid(model(x)).numpy()  # (windows, species)

    mean = probs.mean(axis=0)                # recording score, as in evaluate.py
    order = np.argsort(mean)[::-1]
    clearest = int(probs[:, order[0]].argmax())
    return [(species[i], float(mean[i])) for i in order], specs[clearest]


if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).exists():
        sys.exit("usage: python -m src.predict <audio file>")
    ranked, _ = predict(sys.argv[1], *load_model())
    for sp, p in ranked[:5]:
        print(f"{p:6.1%}  {ENGLISH[sp]} ({sp})")
