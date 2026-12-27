"""
Make clean training windows sound like real-world recordings.

The first model only ever saw mostly close, clean audio, so background noise
threw it off. Everything here runs on a whole batch of spectrograms on the GPU.

Sounds add up in POWER, not in decibels, so each window is converted back to
power, changed there, then converted to dB and normalised exactly as
preprocess.normalize() does. Adding noise directly to the 0-1 picture would
not look like anything a microphone could record.
"""

import torch
import torch.nn.functional as F

from .config import TOP_DB


def _smooth(batch, length, points, spread, device):
    """A random smooth curve per example, in dB, within +-spread."""
    knots = (torch.rand(batch, 1, points, device=device) * 2 - 1) * spread
    return F.interpolate(knots, size=length, mode="linear", align_corners=True)[:, 0]


def _db_to_power(db):
    return 10 ** (db / 10)


def augment(x, y):
    """x: (B, 1, mels, frames) in [0, 1].  y: (B, classes) multi-hot."""
    B, _, M, T = x.shape
    dev = x.device
    rand = lambda *s: torch.rand(*s, device=dev)

    p = _db_to_power((x[:, 0] - 1) * TOP_DB)            # loudest point = 1.0

    # 1. A second bird singing, up to 10 dB quieter. BOTH labels count: this is
    #    what per-species yes/no outputs (BCE) are for.
    other = torch.randperm(B, device=dev)
    mix = rand(B) < 0.3
    gain = _db_to_power(-10 * rand(B)) * mix
    p = p + p[other] * gain[:, None, None]
    y = torch.where(mix[:, None], torch.maximum(y, y[other]), y)

    # 2. Background noise: wind and traffic are strongest at low frequencies
    #    (hence the random downward slope) and come in gusts (the envelope).
    #    Never louder than -14 dB: beyond that the call is buried completely, and
    #    a label with no audible bird only teaches the model to guess.
    level = -48 + 34 * rand(B)
    slope = -40 * rand(B)[:, None] * torch.linspace(0, 1, M, device=dev)[None]
    gusts = _smooth(B, T, 8, 6.0, dev)
    hiss = -(rand(3, B, M, T).clamp_min(1e-6).log()).mean(0)     # random, averages 1
    noise = _db_to_power(level[:, None, None] + slope[:, :, None] + gusts[:, None, :]) * hiss
    p = p + noise * (rand(B) < 0.7)[:, None, None]

    # 3. Different microphones: boost or cut broad frequency ranges.
    p = p * _db_to_power(_smooth(B, M, 5, 6.0, dev))[:, :, None]

    # Back to a normalised picture, same as preprocessing.
    db = 10 * torch.log10(p.clamp_min(1e-10))
    db = (db - db.amax((1, 2), keepdim=True)).clamp_min(-TOP_DB)
    lo = db.amin((1, 2), keepdim=True)
    x = (db - lo) / (-lo).clamp_min(1e-6)

    # 4. Hide a strip of time and a strip of frequency, so no single detail is
    #    enough on its own (SpecAugment).
    for size, limit, axis in ((T, 50, 2), (M, 16, 1)):
        width = rand(B, 1) * limit
        start = rand(B, 1) * (size - width)
        pos = torch.arange(size, device=dev)[None]
        keep = ((pos < start) | (pos >= start + width)).float()
        x = x * (keep[:, None, :] if axis == 2 else keep[:, :, None])
    return x[:, None], y
