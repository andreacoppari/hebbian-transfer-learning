# Hebbian transfer learning: a pilot study

This repository tests whether a supervised Hebbian readout can use features from a frozen visual encoder trained on different digit classes. The experiment is a small **machine-to-machine** study; it does not demonstrate knowledge transfer to a person. The measured result is negative for this particular transfer setup: pretrained features underperform both raw pixels and random features for the Hebbian readout. See [the illustrated research report](paper/paper.md) ([HTML](paper/paper.html)), [results](results/summary.json), and [figure](results/accuracy.png).

The encoder is pretrained within each experimental run on digits 0–4; no external model or internet download is required. Target digits 5–9 have separate labeled training and held-out test sets. The run compares a class-clamped Hebbian centroid readout with logistic regression on pixels, random features, and pretrained features across four training-set sizes and five paired random seeds.

## Reproduce

Python 3.12 and the packages in `requirements.txt` are needed. From the repository root:

```sh
python -m pip install -r requirements.txt
MPLCONFIGDIR=/tmp/matplotlib-hebbian python experiments/run.py
MPLCONFIGDIR=/tmp/matplotlib-hebbian python experiments/plot_results.py
python -m unittest discover -s tests -v
```

The script overwrites `results/metrics.csv`, `results/summary.json`, and the two figures. Numerical results can vary across hardware and library versions; the recorded versions are in the summary. The dataset is bundled with scikit-learn.

The original UCI digits dataset's test subset is repurposed here with new splits; results are not directly comparable with the original benchmark. Repeated splits overlap, and there is no independent final holdout. This is exploratory evidence, not a publication-ready demonstration or a test of human learning.
