# DINOv2-to-student Hebbian transfer

## Natural-image experiment and current research status

A stronger exploratory experiment evaluates a DINOv2 teacher and locally trained student on CIFAR-10, with fixed-hidden, shuffled-target, ridge and backpropagation controls. See the [illustrated research draft](paper/cifar.html), [per-run data](results/cifar/metrics.csv), and [literature and novelty audit](research/literature.md). The fixed-hidden control approaches the locally trained student, so the existing evidence does **not** establish a major-venue contribution. The CIFAR-10 test subset has been inspected and is not an untouched final holdout.

Download the official `cifar-10-python.tar.gz` from [the dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) (the script checks its published MD5), then run:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/matplotlib-hebbian python experiments/cifar_transfer.py --archive /path/to/cifar-10-python.tar.gz --model /path/to/dinov2-small
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/matplotlib-hebbian python experiments/cifar_random_teacher.py --archive /path/to/cifar-10-python.tar.gz --model /path/to/dinov2-small
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/matplotlib-hebbian python experiments/cifar_matched_view.py --archive /path/to/cifar-10-python.tar.gz --model /path/to/dinov2-small
MPLCONFIGDIR=/tmp/matplotlib-hebbian python experiments/plot_cifar_ablations.py
```

Its teacher cache checks selected image identity, but not checkpoint identity: remove the cache when changing teacher weights or preprocessing. The DINO checkpoint is not included in the repository.

The main experiment now trains a standalone, two-layer student to reproduce representations from a frozen pretrained DINOv2-small teacher. Both student layers use local, teacher-driven delta-Hebbian updates; after training the student runs without DINO. The rule uses an error/teaching signal and is not an unsupervised pure Hebbian rule or evidence of human knowledge transfer. See [the DINO experiment report](paper/dino.html) ([Markdown](paper/dino.md)) and [results](results/dino/).

To reproduce, install `requirements.txt`, download the public DINOv2-small `config.json` and `model.safetensors` at revision `ed25f3a31f01632728cabb09d1542f84ab7b0056` from https://huggingface.co/facebook/dinov2-small into a directory, then run:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/matplotlib-hebbian python experiments/dino_transfer.py --model /path/to/checkpoint --teacher-cache /tmp/dino-digits-features.npz
python -m unittest discover -s tests -v
```

The cached feature file is a disposable local optimization. Delete it if changing the teacher or preprocessing: the cache checks the data but does not track model identity. The figures and metrics are exploratory, using a small handwritten-digit dataset and three overlapping splits.

## Earlier pilot

### Frozen-encoder pilot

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
