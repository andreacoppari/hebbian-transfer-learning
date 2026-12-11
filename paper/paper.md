# A frozen visual encoder with a Hebbian readout: a class-disjoint digit transfer pilot

## Abstract

We test whether a simple supervised Hebbian readout can classify previously unseen digit classes using a frozen visual representation. A multilayer perceptron is pretrained by backpropagation to classify handwritten digits 0–4. A class-clamped Hebbian readout is then fitted on 1, 5, 20, or 100 labeled examples per class for digits 5–9. Across five paired random seeds, target test accuracy with 20 examples per class was 65.1% (standard deviation 0.9 percentage points) using pretrained features, compared with 85.7% (3.7 points) using random features and 93.3% (2.4 points) using pixels. Logistic regression on pretrained features reached 79.7% (3.6 points). In this exploratory setup, pretraining did not improve Hebbian transfer. The experiment does not study human participants or transfer to a human brain.

## Introduction

Hebbian rules connect changes in a model synapse to presynaptic and postsynaptic activity. Such rules offer an abstraction for studying learning with local signals, but implementing one in an artificial network does not establish that the biological brain learns in the same way. Prior work has already studied Hebbian transfer in artificial networks, including [Magotra and Kim (2020)](https://www.mdpi.com/2076-3417/10/16/5631) and [Rezk et al. (2024)](https://mlanthology.org/icmlw/2024/rezk2024icmlw-liouna/). We therefore make no claim that the general research area is novel.

We ask a narrower question: does a simple Hebbian readout benefit from representations pretrained on different classes of a small visual dataset? Comparisons with untrained features and pixels help distinguish transfer of useful representations from classification that works without source pretraining. This pilot is exploratory and does not establish a general result about Hebbian learning or representation transfer.

## Study design

The study has two stages. First, a source classifier learns visual features from digits 0–4. Second, its encoder is frozen and a new readout learns to distinguish digits 5–9. The target readout is fitted separately on pixels, the untrained encoder, and the pretrained encoder. This comparison asks whether the learned representation helps the Hebbian rule beyond what the same rule achieves without pretraining.

## Methods

### Data and splits

We used scikit-learn's [digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), containing 1,797 grayscale 8 × 8 images. It consists of the test portion of the original UCI Optical Recognition of Handwritten Digits dataset; we created new splits within it, so our scores are not comparable to the original benchmark. Pixel intensities were divided by 16. Digits 0–4 formed the source task, and digits 5–9 the target task. For each of five seeds, the source task was split stratified 75/25 into encoder training and source validation sets; the target task was split stratified 60/40 into target training and test sets. Training sets of 1, 5, 20 and 100 examples per target class were sampled without replacement, nested within seed. All methods shared splits and samples. Test sets overlap across seeds; their standard deviations are descriptive, not independent-sample confidence intervals. No independent final holdout or hyperparameter search was used.

### Encoder and readouts

The visual encoder was a 64–128–64 fully connected network with ReLU activations. A five-class linear head was trained with cross-entropy, Adam (learning rate 0.001), batch size 64, and 50 epochs using only source training data. The head was discarded and encoder weights frozen. Source validation accuracy was measured by a separate logistic probe trained on source training features; this was a diagnostic, not model selection. A randomly initialized encoder of the same architecture was a control.

For each target class c, the Hebbian weights were the mean of its training feature vectors: w_c = (1/n_c) Σ_i x_i 1[y_i = c]. This is a class-clamped, supervised correlation rule, with an externally supplied one-hot postsynaptic teaching signal; it is not unsupervised Hebbian learning. The classifier selects the largest score x · w_c − ||w_c||²/2. The bias term implements nearest-centroid classification and is computed from the weights; it is not a local synaptic update. We also fit logistic regression (scikit-learn defaults, C = 1, maximum 1,000 iterations) as a supervised gradient-based baseline. Both readouts were evaluated on pixels, random features and pretrained features. There was no feature normalization beyond input scaling. Chance accuracy is approximately 20% for the five balanced classes.

### Evaluation

We report mean test accuracy and sample standard deviation over five paired seeds. Each seed changes the source and target splits, source model initialization, and labeled target samples. The test data were not used for training or model selection, but repeated evaluation of the same dataset makes the analysis exploratory. Experiment code, individual scores, software versions and generated plots accompany this report.

## Results

| Target examples per class | Pixels, Hebbian | Random, Hebbian | Pretrained, Hebbian | Pretrained, logistic |
|---:|---:|---:|---:|---:|
| 1 | 71.4 ± 9.3 | 64.6 ± 9.5 | 42.3 ± 10.3 | 43.6 ± 9.6 |
| 5 | 89.9 ± 1.3 | 80.6 ± 4.3 | 60.6 ± 6.5 | 65.9 ± 4.1 |
| 20 | 93.3 ± 2.4 | 85.7 ± 3.7 | 65.1 ± 0.9 | 79.7 ± 3.6 |
| 100 | 93.7 ± 1.1 | 86.9 ± 3.5 | 65.1 ± 0.5 | 91.1 ± 1.7 |

Values are percentages, mean ± sample standard deviation over five seeds. Source validation probe accuracy was 99.6–100.0%; successful source classification did not translate to useful target features for this readout.

![Target accuracy as a function of labeled examples per class for all representations and readouts.](../results/accuracy.png)

**Figure 1. Target accuracy by training-set size.** Points are five-seed means; error bars show sample standard deviations. Lines distinguish input representations and marker shapes distinguish readouts. The target test split is identical for all conditions within a seed.

The comparison is paired: each line in Figure 2 follows the same seed across representations. The pretrained Hebbian condition scored below both controls for every seed and every sample size. At 20 examples per class, its mean deficit was 28.2 percentage points relative to pixels and 20.6 points relative to random features. Figure 3 shows these paired differences directly. Because splits overlap and only five seeds are used, these observations should not be treated as independent replications or formal evidence of a population effect.

![Individual paired seed results for the Hebbian readout.](../results/paired_seeds.png)

**Figure 2. Individual runs.** Each line joins results from the same seed and target samples across the three representations. Panels show the four target training-set sizes.

![Paired differences between pretrained features and control representations.](../results/paired_differences.png)

**Figure 3. Paired accuracy differences.** Each point is a seed-specific difference; lines connect the mean differences across sample sizes. Values below zero favor the named control over pretrained features.

The fixed Euclidean centroid geometry may be poorly matched to the source-trained representation, as the stronger logistic readout indicates, but this experiment does not identify a causal mechanism.

## Discussion and limitations

This is negative evidence for the specific encoder, class partition, and supervised Hebbian readout tested. The encoder was trained locally on a small digit dataset rather than being a large, externally pretrained natural-image model. The fixed class partition, small image size, repeated overlapping splits, five seeds, single encoder architecture and lack of hyperparameter selection limit generality. Source and target classes come from the same dataset, and source pretraining itself uses backpropagation. Labels and the centroid bias also make the target procedure more structured than an autonomous biological circuit. Performance above chance does not establish that pretraining helped, and does not demonstrate transfer into human neural tissue.

A stronger follow-up would preregister a protocol, use independent source and target datasets and a public pretrained vision model, test multiple class partitions and feature normalizations with a validation set, and evaluate local online rules against matched baselines on a separate final test set. Any claim about humans would additionally require a safe, ethically reviewed human study with a specified interface, control groups, behavioral outcomes and appropriate clinical and neuroscience expertise. The current results support neither a claim of human knowledge transfer nor a publication-ready causal conclusion.
