# Leakage-Safe Bearing AI

[![tests](https://github.com/dr-modestagitonga/leakage-safe-bearing-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/dr-modestagitonga/leakage-safe-bearing-ai/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-7b1931.svg)](LICENSE)

**Testing whether AI bearing diagnosis still works on bearings it has never seen.**

AI models for bearing diagnosis often report near-perfect scores. Recent work, including Vieira et al. (2026), shows that many of those scores are inflated: pieces of the same bearing's signal sit in both training and test data, so the model can recognise the bearing in place of the fault. This project measures that effect. It tests the same models two ways, with windows mixed and with whole bearings held out, and compares a neural network with a simple model built on bearing physics.

![Result of the example](docs/figure.png)

## Install

```bash
git clone https://github.com/dr-modestagitonga/leakage-safe-bearing-ai.git
cd leakage-safe-bearing-ai
pip install -e ".[dev]"
```

Python 3.10 or later.

## Use

```python
from leakage_safe_ai import evaluate, neural_network, simulate, spectrum_features

data = simulate(seed=1)
features = spectrum_features(data)
leaky = evaluate(features, data, neural_network, split="window").mean()
fair = evaluate(features, data, neural_network, split="bearing").mean()
print(f"leaky test {leaky:.2f}, unseen bearings {fair:.2f}")
```

Run `python examples/demo.py` to redraw the figure. It prints:

```text
balanced accuracy over 5 simulated sets of 24 bearings (chance is 0.33)
neural network on spectra        leaky 0.99   unseen bearings 0.51 (0.43 to 0.71)
simple model on bearing physics  leaky 1.00   unseen bearings 0.98 (0.97 to 1.00)
```

## How it is checked

- Any bearing found on both sides of a split is detected, and a fair evaluation stops if it happens.
- When bearings are given meaningless labels, the leaky test still scores above 0.8 while the fair test falls towards chance. This is direct evidence that the leaky score rewards memory.
- The physics-based features carry over to unseen bearings.

Run the checks with `pytest`.

## Limits

- **All data here is simulated.** The size of the gap depends on how different I made the bearings, so it is not an estimate for any real data set.
- The physics-based model has an advantage: the simulation follows the same bearing theory its features use.
- The network is small, and the study does not cover large or pre-trained models.
- To use real records, fill a `Dataset` with windows, faults, bearing identities and shaft speeds.

## Background

This project relates to my MSc, where complete bearings were held out of development to test fault indicators fairly. It is new code written in 2026 with simulated examples. It does not contain thesis code, plant records or research data.

## References

- Vieira et al. (2026). Towards a more realistic evaluation of machine learning models for bearing fault diagnosis. *Mechanical Systems and Signal Processing*. [Preprint](https://arxiv.org/abs/2509.22267).
- Kapoor, S. and Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804.

## Author

**Dr. Modesta Gitonga**, Senior Lecturer in Mechanical Engineering, JKUAT, Kenya
[ORCID](https://orcid.org/0009-0000-1687-0674) · [GitHub](https://github.com/dr-modestagitonga) · [LinkedIn](https://www.linkedin.com/in/dr-modesta-nkatha-b49b52457/)

Code, tests and documentation were prepared with help from Claude, an AI assistant by Anthropic. The author is responsible for the work.

To cite it, use the "Cite this repository" button on GitHub or [CITATION.cff](CITATION.cff). Released under the [MIT Licence](LICENSE).


## Related paper

M. Gitonga, "Rolling-bearing fault diagnosis on bearings never seen in training: envelope-order features, leakage-safe evaluation and bearing-level conformal prediction," preprint, December 2026. DOI: [10.6084/m9.figshare.35466766](https://doi.org/10.6084/m9.figshare.35466766). [Read the PDF](paper/Gitonga_2026_Bearing_Diagnosis_AI.pdf).

The preprint has not been peer reviewed. It is shared under CC BY 4.0; the code in this repository keeps its own licence. The paper's own simulation and analysis scripts are not in this repository.

