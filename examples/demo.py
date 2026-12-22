"""Run the example, print the results and save the figure in docs/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from leakage_safe_ai import (
    envelope_features,
    evaluate,
    neural_network,
    simple_model,
    simulate,
    spectrum_features,
)

RED, INK, GREY = "#7b1931", "#1a1b1e", "#8a8d93"
plt.rcParams.update(
    {
        "axes.prop_cycle": plt.cycler(color=[RED, INK, GREY]),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "font.size": 10,
    }
)

setups = {
    "neural network on spectra": (spectrum_features, neural_network),
    "simple model on bearing physics": (envelope_features, simple_model),
}
results = {name: {"window": [], "bearing": []} for name in setups}
for seed in range(5):
    data = simulate(seed=seed)
    for name, (features, model) in setups.items():
        x = features(data)
        for split in ("window", "bearing"):
            results[name][split].append(evaluate(x, data, model, split, seed=seed).mean())
print("balanced accuracy over 5 simulated sets of 24 bearings (chance is 0.33)")
for name, r in results.items():
    leaky, fair = np.mean(r["window"]), np.mean(r["bearing"])
    low, high = min(r["bearing"]), max(r["bearing"])
    print(f"{name:<32} leaky {leaky:.2f}   unseen bearings {fair:.2f} ({low:.2f} to {high:.2f})")
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, (split, colour) in enumerate((("window", GREY), ("bearing", RED))):
    means = [np.mean(r[split]) for r in results.values()]
    label = "Leaky: windows mixed" if split == "window" else "Fair: unseen bearings"
    bars = ax.bar(np.arange(2) + 0.38 * i - 0.19, means, 0.36, color=colour, label=label)
    ax.bar_label(bars, fmt="%.2f", padding=3)
ax.axhline(1 / 3, color=INK, ls=":", lw=1, label="Chance")
ax.set_xticks(range(2), ["Neural network\non spectra", "Simple model\non bearing physics"])
ax.set(ylabel="Balanced accuracy", ylim=(0, 1.25))
ax.set_title("The same models, tested two ways")
ax.legend(ncols=3, loc="upper center")
out = Path(__file__).resolve().parents[1] / "docs" / "figure.png"
out.parent.mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig(out, dpi=150)
