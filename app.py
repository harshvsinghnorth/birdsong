"""Web demo:  python app.py  ->  http://localhost:7860"""

try:
    import spaces                # exists only on Hugging Face; import before torch
    gpu = spaces.GPU(duration=10)
except ModuleNotFoundError:
    def gpu(fn):                 # on a laptop: run the function unchanged
        return fn

import gradio as gr
import librosa
import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from matplotlib.figure import Figure

from src.config import FMAX, FMIN, HOP_LENGTH, N_MELS, SAMPLE_RATE
from src.predict import ENGLISH, load_model, predict

MODEL, SPECIES = load_model()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL.to(DEVICE)
# The model was trained and tested on clips of 3-60 s. On longer ones the
# "loudest 5 windows" rule is more likely to pick noise over the bird.
MAX_SECONDS = 60
# Each score answers a yes/no question: "is this species in the clip?" Below
# one half the model leans towards no, so the app should not claim an answer.
SURE = 0.5


# Free Hugging Face hosting (ZeroGPU) lends a GPU only while this runs. Audio
# loading stays outside it, so visitors do not spend their daily GPU quota on it.
@gpu
def run_model(x):
    with torch.no_grad():
        return MODEL(torch.from_numpy(x).to(DEVICE)).cpu().numpy()


def logits(x):
    """What predict() calls as its model: tensor in, tensor out."""
    return torch.from_numpy(run_model(x.numpy()))


def spectrogram_figure(spec, title):
    hz = librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=FMIN, fmax=FMAX)[1:-1]
    fig = Figure(figsize=(8, 3.2), layout="constrained")
    ax = fig.subplots()
    seconds = spec.shape[1] * HOP_LENGTH / SAMPLE_RATE
    ax.imshow(spec, origin="lower", aspect="auto", cmap="magma",
              extent=[0, seconds, 0, N_MELS])
    ticks = [500, 1000, 2000, 4000, 8000]
    ax.set_yticks([int(np.abs(hz - t).argmin()) for t in ticks],
                  [f"{t / 1000:g} kHz" for t in ticks])
    ax.set_xlabel("seconds")
    ax.set_title(title)
    return fig


def identify(path):
    if not path:
        raise gr.Error("Upload or record some audio first.")
    try:
        duration = librosa.get_duration(path=path)
    except Exception:
        raise gr.Error("Could not read that file. Try an mp3 or wav.")
    if duration > MAX_SECONDS + 1:    # +1: "60 s" files often run slightly over
        raise gr.Error(f"Please trim to under {MAX_SECONDS} seconds, around the bird call "
                       "(use the scissors button).")
    ranked, spec = predict(path, logits, SPECIES)
    name, score = ENGLISH[ranked[0][0]], ranked[0][1]
    if score >= SURE:
        answer = f"# {name}"
    else:
        answer = (f"# Not sure\nClosest match: {name} ({score:.0%}). Try a clearer clip, "
                  "trimmed around the call. It may also be a species the model does not know.")
    labels = {f"{ENGLISH[s]} ({s})": p for s, p in ranked}
    return answer, labels, spectrogram_figure(spec, f"Clearest 5 s for {name}")


demo = gr.Interface(
    fn=identify,
    inputs=gr.Audio(type="filepath", label="Bird recording"),
    outputs=[gr.Markdown(),
             gr.Label(num_top_classes=5, show_heading=False, label="Species scores"),
             gr.Plot(label="What the model saw")],
    title="Bird Species Classifier",
    description="A CNN trained on 4,500 Xeno-canto recordings of 30 European species.",
    article=("It only knows these 30 species, so any other bird will be matched to the "
             "nearest one, sometimes confidently. It is right about 95% of the time on "
             "clear recordings like its training data, and about 80% on newer, rougher "
             "ones.\n\n**Species:** "
             + ", ".join(sorted(ENGLISH[s] for s in SPECIES))),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
