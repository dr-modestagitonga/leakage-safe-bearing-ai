"""Test whether an AI bearing diagnosis works on bearings it has never seen.

Windows cut from one bearing share that bearing's own resonances and noise. If some go to
training and others to testing, a model can score well by recognising the bearing instead
of the fault. Keeping every window of a bearing on one side of the split removes that
shortcut. This module measures the difference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ("healthy", "outer", "inner")
ORDERS = {"outer": 3.585, "inner": 5.415}  # defect orders of a 6205 bearing


@dataclass(frozen=True)
class Dataset:
    """Vibration windows with the fault, bearing identity and shaft speed of each."""

    windows: np.ndarray
    fault: np.ndarray
    bearing: np.ndarray
    shaft_hz: np.ndarray
    fs: float

    def __post_init__(self) -> None:
        n = len(self.windows)
        if self.windows.ndim != 2 or not n == len(self.fault) == len(self.bearing):
            raise ValueError("windows must be two-dimensional with one label and bearing per row")
        if len(self.shaft_hz) != n:
            raise ValueError("one shaft speed is needed per window")


def shared_bearings(train_bearings, test_bearings) -> set:
    """Bearings on both sides of a split. Anything but an empty set means leakage."""
    return set(np.unique(train_bearings).tolist()) & set(np.unique(test_bearings).tolist())


def spectrum_features(data: Dataset) -> np.ndarray:
    """Log spectrum of each window: the general input a neural network is often given."""
    window = np.hanning(data.windows.shape[1])
    spectrum = np.abs(np.fft.rfft(data.windows * window, axis=1))[:, 1:]
    usable = spectrum.shape[1] // 4 * 4
    return np.log(spectrum[:, :usable].reshape(len(spectrum), -1, 4).mean(axis=2) + 1e-9)


def envelope_features(data: Dataset, band: tuple[float, float] = (2000, 4800)) -> np.ndarray:
    """Envelope peaks at the known defect orders, over the local background."""
    sos = butter(4, band, btype="bandpass", fs=data.fs, output="sos")
    envelope = np.abs(hilbert(sosfiltfilt(sos, data.windows, axis=1), axis=1))
    envelope -= envelope.mean(axis=1, keepdims=True)
    size = data.windows.shape[1]
    spectrum = np.abs(np.fft.rfft(envelope * np.hanning(size), axis=1))
    f = np.fft.rfftfreq(size, 1 / data.fs)
    rows = np.empty((len(spectrum), 2 * len(ORDERS)))
    for i, (row, shaft) in enumerate(zip(spectrum, data.shaft_hz)):
        for j, order in enumerate(ORDERS.values()):
            for k in (1, 2):
                centre, half = k * order * shaft, max(2 * f[1], 0.015 * k * order * shaft)
                near = np.abs(f - centre) <= half
                around = (np.abs(f - centre) <= 12 * half) & ~near
                rows[i, 2 * j + k - 1] = np.log(row[near].max() / np.median(row[around]))
    return rows


def neural_network(seed: int = 0):
    """Small neural network with standardised inputs."""
    net = MLPClassifier((64, 32), alpha=1e-2, max_iter=300, early_stopping=True, random_state=seed)
    return make_pipeline(StandardScaler(), net)


def simple_model(seed: int = 0):
    """Logistic regression, the plain comparison every AI result should face."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))


def evaluate(features, data: Dataset, make_model, split: str, folds: int = 4, seed: int = 0):
    """Balanced accuracy of each fold.

    ``split`` is "window", which mixes windows of one bearing across the split, or
    "bearing", which never does.
    """
    if split == "window":
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    elif split == "bearing":
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    else:
        raise ValueError('split must be "window" or "bearing"')
    # Numbered classes: some scikit-learn versions cannot stop a network early on text labels.
    labels = np.unique(data.fault, return_inverse=True)[1]
    scores = []
    groups = data.bearing if split == "bearing" else None
    for train, test in splitter.split(features, labels, groups):
        if split == "bearing" and shared_bearings(data.bearing[train], data.bearing[test]):
            raise RuntimeError("a bearing appears on both sides of the split")
        model = make_model(seed).fit(features[train], labels[train])
        scores.append(balanced_accuracy_score(labels[test], model.predict(features[test])))
    return np.array(scores)


def simulate(
    bearings_per_class: int = 8,
    windows_per_bearing: int = 30,
    fs: float = 12_000,
    size: int = 6000,
    severity: float = 1.0,
    seed: int = 0,
) -> Dataset:
    """Simulate bearings that each have their own resonances, noise colour and severity."""
    rng = np.random.default_rng(seed)
    windows, fault, bearing, speeds = [], [], [], []
    t = np.arange(size) / fs
    f = np.fft.rfftfreq(size, 1 / fs)
    ring_t = np.arange(int(0.005 * fs)) / fs
    for label in CLASSES:
        for _ in range(bearings_per_class):
            identity = len(set(bearing))
            centres = rng.uniform(300, 5500, 5)
            widths, heights = rng.uniform(80, 300, 5), rng.uniform(0.5, 3.0, 5)
            colour = 1 + sum(
                h * np.exp(-(((f - c) / w) ** 2)) for c, w, h in zip(centres, widths, heights)
            )
            ring = np.exp(-800 * ring_t) * np.sin(2 * np.pi * rng.uniform(2600, 4200) * ring_t)
            level = severity * rng.uniform(0.7, 1.8)
            for _ in range(windows_per_bearing):
                shaft = rng.uniform(24, 30)
                noise = np.fft.irfft(np.fft.rfft(rng.standard_normal(size)) * colour, size)
                x = 0.35 * noise + 0.3 * np.sin(2 * np.pi * shaft * t + rng.uniform(0, 6.28))
                if label != "healthy":
                    gap = 1 / (ORDERS[label] * shaft)
                    jitter = 1 + 0.005 * rng.standard_normal(int(t[-1] / gap) + 1)
                    hits = rng.uniform(0, gap) + np.cumsum(gap * jitter)
                    hits = hits[hits < t[-1]]
                    turn = np.cos(2 * np.pi * shaft * hits) if label == "inner" else 1.0
                    impulses = np.zeros(size)
                    np.add.at(impulses, (hits * fs).astype(int), 2 * level * (0.7 + 0.3 * turn))
                    x = x + np.convolve(impulses, ring)[:size]
                windows.append(x)
                fault.append(label)
                bearing.append(identity)
                speeds.append(shaft)
    return Dataset(
        np.array(windows), np.array(fault), np.array(bearing), np.array(speeds), float(fs)
    )
