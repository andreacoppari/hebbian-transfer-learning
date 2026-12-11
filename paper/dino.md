# Local teacher-driven learning transfers DINOv2 feature structure to a small multilayer network: a digit-image pilot

> This digit-only pilot is superseded by the [CIFAR-10 research draft](cifar.html), which includes stronger controls and a fuller related-work discussion.

## Abstract

Can a small neural network acquire representations of a large pretrained visual model using local learning rules? We paired images from the scikit-learn digits dataset with embeddings from a frozen DINOv2-small teacher and trained both layers of a 64–256–384 multilayer student using teacher-driven local delta updates. On three stratified 70/30 splits, the student achieved mean cosine similarity 0.563 to standardized teacher features on held-out images, compared with 0.022 when teacher targets were shuffled and 0.633 for a student trained by backpropagation. A logistic probe on the locally trained student achieved 94.6% digit accuracy, compared with 92.9% for the shuffled-target student and 96.5% for raw pixels. These results show that, in this limited setting, paired teacher activity can shape the representations of a standalone student. They do not establish an advantage over standard distillation, general-purpose visual transfer, or knowledge transfer to a human.

## Setup

The teacher is the public `facebook/dinov2-small` checkpoint at revision `ed25f3a31f01632728cabb09d1542f84ab7b0056` (approximately 22 million parameters). It remains frozen. The data are the 1,797 8×8 handwritten digits distributed by scikit-learn, originally the UCI benchmark's test subset. Images are scaled to [0,1], enlarged to 56×56, repeated across RGB channels and normalized with ImageNet statistics for the teacher. Its 384-dimensional CLS token is the target. For each split, the feature mean and standard deviation are estimated on training images only, with the standard deviation floored at 0.05; test features use those training statistics.

The student is a standalone fully connected network with 64 inputs, one 256-unit tanh hidden layer, and 384 linear outputs (115,328 weights and biases). It sees 8×8 pixels, not teacher activations, at inference. The training data do not use digit labels: the teacher produces a target for each image. Digit labels are used only for stratification and the downstream evaluation probe. We use 1,257 training and 540 test images in each of three seeded splits. Test images never train the student, but splits overlap and no independent final dataset is used.

## Local learning rule

For each input image x, let t be the standardized teacher feature vector, h = tanh(xW₁ + b₁) the student hidden activation, and z = hW₂ + b₂ the student output. A fixed random projection P creates a hidden-layer target q = tanh(0.5 tP). For each minibatch the updates are

- ΔW₁ = η₁ mean[xᵀ(q − h)], and Δb₁ = η₁ mean[q − h];
- ΔW₂ = η₂ mean[hᵀ(t − z)], and Δb₂ = η₂ mean[t − z].

Thus each weight uses a presynaptic activation and a local, teacher-dependent postsynaptic error signal. This is a supervised delta-Hebbian rule, not pure activity-correlation Hebbian learning. The hidden update does not use a tanh derivative, and neither layer receives a backpropagated gradient from the other. The fixed random teacher projection is a strong, nonlocal teaching assumption; it is not a demonstrated biological mechanism. We use batch size 64, 100 epochs, η₁ = 0.06 and η₂ = 0.04. Hyperparameters were chosen for this pilot and not independently tuned.

The shuffled control permutes teacher targets among training images before computing both teaching signals. The backpropagation baseline trains the same architecture for 100 epochs to minimize mean squared feature error with Adam (learning rate 0.001). We also evaluate the teacher and raw pixels. For each representation, a standardized logistic regression digit probe is fit using the training split and evaluated on the test split. Thus the reported digit accuracy belongs to the student **plus a separately supervised probe**, not to the student alone. Mean cosine is calculated per held-out image between the student's output and standardized teacher features; it is not a classification metric.

## Results

| Representation | Mean held-out cosine to teacher | Mean digit-probe accuracy |
|---|---:|---:|
| Locally trained student | 0.563 | 94.6% |
| Shuffled-teacher student | 0.022 | 92.9% |
| Backpropagation student | 0.633 | 96.0% |
| Raw pixels | — | 96.5% |
| DINOv2 teacher | 1.000 (identity) | 91.9% |

![Teacher similarity and digit classification across three seeds](../results/dino/transfer.png)

**Figure 1.** Bars are means across three splits; dots are individual seeds. Teacher cosine is 1 by definition and is included for reference. Cosine is undefined for the pixel representation. All student models are evaluated without the teacher; teacher features are computed separately for the similarity measurement and teacher baseline.

The paired signal produced higher held-out feature cosine than shuffled targets on all three seeds (0.557–0.569 versus 0.003–0.032). Backpropagation achieved higher similarity (0.630–0.634). The local student also had higher mean digit-probe accuracy than the shuffled control, but raw pixels performed best, showing that digit accuracy alone cannot establish useful knowledge transfer from DINO. Teacher features are evaluated on a small, strongly out-of-domain digit task at 56×56, so their probe score should not be read as a general measure of DINOv2 quality.

## Limitations and next steps

The teacher and student receive the same image during training, the student is given a full teacher feature vector, and hidden targets use a random projection of that vector. These are engineering teaching signals, not demonstrated neural pathways. This experiment is a proof of concept for representational imitation on one small dataset, with only three overlapping splits; it does not demonstrate causal benefits to generalization, robust semantic transfer, or human learning. The standardized feature cosine includes whatever structure remains in the feature vectors and is not sufficient by itself to establish semantic understanding. The hyperparameters and baselines are limited, and the backpropagation baseline was not tuned. Source data used in DINO pretraining may have overlapping visual concepts; its provenance is not controlled here.

Follow-up work should evaluate larger independent natural-image datasets, held-out domains and transfer tasks, compare feature and relational measures with controls for global feature structure, include multiple teacher architectures, tune all methods using separate validation data, test ablations for the hidden teaching signal, and report repeated independent runs with appropriate uncertainty. A human claim requires a separate study and an actual interface to people; this computer simulation does not provide either.

## Reproducibility

Run `experiments/dino_transfer.py`; the repository README specifies dependencies and checkpoint retrieval. [Per-seed results](../results/dino/metrics.csv), [versions and checkpoint hash](../results/dino/metadata.json), [figures](../results/dino/transfer.pdf), and the learned student weights are included. A student weight file contains NumPy arrays `w1`, `b1`, `w2`, `b2`; inference is `tanh((pixels / 16) @ w1 + b1) @ w2 + b2` for flattened scikit-learn digit images. No DINO model is required for student inference. The weights reproduce standardized teacher features for their training split, not unstandardized DINO features.

## Related work and references

Teacher–student distillation is established [1], as is training neural networks using local error signals [2]. The DINOv2 model used as teacher was introduced by Oquab et al. [3]. Magotra and Kim [4] previously studied Hebbian transfer learning, and Illing et al. [5] emphasize the importance of shallow and random-feature controls. The present pilot combines known ingredients and does not establish a novel method; see the later CIFAR-10 draft for a broader discussion and controls.

1. G. Hinton, O. Vinyals and J. Dean, “Distilling the Knowledge in a Neural Network,” 2015. https://arxiv.org/abs/1503.02531
2. A. Nøkland and L. H. Eidnes, “Training Neural Networks with Local Error Signals,” ICML, 2019. https://proceedings.mlr.press/v97/nokland19a.html
3. M. Oquab et al., “DINOv2: Learning Robust Visual Features without Supervision,” 2023. https://arxiv.org/abs/2304.07193
4. A. Magotra and J. Kim, “Improvement of Heterogeneous Transfer Learning Efficiency by Using Hebbian Learning Principle,” Applied Sciences, 2020. https://doi.org/10.3390/app10165631
5. B. Illing, W. Gerstner and J. Brea, “Biologically plausible deep learning — but how far can we go with shallow networks?”, Neural Networks, 2019. https://doi.org/10.1016/j.neunet.2019.06.001
