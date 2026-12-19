"""Web demo:  python app.py  ->  http://localhost:7860"""

import gradio as gr
import librosa
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure

from src.config import FMAX, FMIN, HOP_LENGTH, N_MELS, SAMPLE_RATE
from src.predict import ENGLISH, load_model, predict

MODEL, SPECIES = load_model()
MAX_SECONDS = 120    # keeps one long upload from tying up a free server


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
    if duration > MAX_SECONDS:
        raise gr.Error(f"Please use a clip shorter than {MAX_SECONDS} seconds.")
    ranked, spec = predict(path, MODEL, SPECIES)
    labels = {f"{ENGLISH[s]} ({s})": p for s, p in ranked}
    return labels, spectrogram_figure(spec, f"Clearest 5 s for {ENGLISH[ranked[0][0]]}")


demo = gr.Interface(
    fn=identify,
    inputs=gr.Audio(type="filepath", label="Bird recording"),
    outputs=[gr.Label(num_top_classes=5, label="Species scores"),
             gr.Plot(label="What the model saw")],
    title="Bird Species Classifier",
    description="A CNN trained on 4,500 Xeno-canto recordings of 30 European species.",
    article=("It only knows these 30 species, so any other bird will be matched to the "
             "nearest one, and even a non-bird sound can score above 50%. "
             "It was trained on close, clean recordings and has not been tested on "
             "distant or noisy ones.\n\n**Species:** "
             + ", ".join(sorted(ENGLISH[s] for s in SPECIES))),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
