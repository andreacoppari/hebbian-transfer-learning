# Local teacher-driven representation transfer on natural images: an exploratory DINOv2 study

**Status: research draft, not submission-ready.** This report presents a controlled pilot and a negative/qualified finding. It does not claim a new state-of-the-art method, statistical generality, or biological knowledge transfer.

## Abstract

We examine whether a small multilayer perceptron trained by local, teacher-driven delta rules can recover features from a frozen pretrained vision transformer. A DINOv2-small teacher processes 56×56 CIFAR-10 images; a two-layer student receives an 8×8 downsampled view and learns from paired teacher features without backpropagating error between student layers. On one fixed split, averaging over three initializations, the student achieves 0.303 cosine similarity and 0.341 linear centered kernel alignment (CKA) to standardized teacher features on 2,000 official test images. A random fixed-hidden-layer student with the same local output rule reaches 0.295 cosine and 0.338 CKA, and a backpropagation student reaches 0.330 and 0.377. A separately supervised linear probe achieves 35.8%, 34.9% and 37.4% accuracy respectively, compared with 62.8% using the teacher. The local rule produces image-dependent teacher-feature imitation, but the fixed-hidden baseline shows that most of the measured similarity does not require the proposed hidden-layer update. The results are exploratory and do not establish publication-level novelty or general efficacy.

## 1. Introduction

Knowledge distillation transfers a trained model's behavior to a smaller model [1]. Separately, local learning research studies whether individual layers can learn from local errors without ordinary end-to-end backpropagation [2]. The intersection is relevant to computational models of learning, but matching a model with a local rule does not by itself show that the brain can receive a pretrained model's knowledge. This work asks a narrower question: **does a teacher-driven update of a small student's hidden layer provide benefits beyond fixed random features when imitating a pretrained visual teacher?**

We evaluate paired teacher signals against shuffled targets, a fixed-hidden student, a direct ridge-regression map, and a backpropagation student. We report teacher-feature similarity and separately trained class probes. The fixed-hidden control is especially important: it separates the contribution of the hidden update from learning only the output mapping. Our results are limited to one shallow architecture, one teacher, one dataset and one data split.

## 2. Related work

Distillation has long used a larger model to supervise a smaller student [1]. Beyer et al. [3] frame distillation as function matching and show the importance of training protocol and consistent views; our different-resolution views complicate direct comparison. DINOv2 is a self-supervised visual representation model [4]. Here it is a frozen teacher in a subsequent experiment, not a model pretrained by our rule.

Nøkland and Eidnes [2] study training networks with local error signals, while Bartunov et al. [5] evaluate biological alternatives to backpropagation at scale. Illing et al. [6] show that simple fixed or locally trained shallow features can be strong baselines, motivating our fixed-hidden comparison. Magotra and Kim [7] previously studied Hebbian transfer learning, and Tang et al. [8] studied biologically motivated self-supervised learning. We therefore do not claim that local errors, Hebbian transfer, or teacher–student training are new. Our present work combines known ingredients in a restricted empirical comparison; novelty relative to the full literature remains unestablished. We use CKA [9] alongside feature cosine because coordinate-wise matching and representation similarity answer different questions.

## 3. Methods

### Data and teacher

CIFAR-10 contains 50,000 training and 10,000 official test images in 10 classes [10]. We use 3,000 training and 1,000 validation images sampled from the official training split, and a stratified subset of 2,000 images from the official test split. Selection uses fixed seeds 42–44 and class labels for stratification. The same split is reused across model seeds. All results, including the official test subset, have now been inspected and are exploratory; this test subset is no longer an untouched final holdout. The validation split is reported in the raw results but was not used for a systematic hyperparameter search. The source archive is verified against its published MD5 checksum; selected images and checkpoint hashes are recorded in the metadata.

The teacher is the public `facebook/dinov2-small` checkpoint at revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`. Its 384-dimensional CLS embedding is extracted from bicubically resized 56×56 RGB inputs normalized by ImageNet statistics. Teacher features are standardized using the 3,000 training images only, with standard deviations floored at 0.05. The teacher remains frozen. The student receives RGB images area-downsampled to 8×8, flattened and centered by subtracting 0.5. This resolution gap is a design constraint and a confound; neither our teacher accuracy nor a student–teacher gap should be interpreted as a standard CIFAR-10 benchmark.

### Student and learning rules

The student has a 192–256–384 multilayer perceptron architecture, tanh hidden activations, and a linear output. If x is the student input, t the standardized teacher vector, h = tanh(xW₁ + b₁), and z = hW₂ + b₂, the hidden teaching target is q = tanh(0.5tP), where P is a fixed random Gaussian projection. The minibatch updates are ΔW₁ = 0.06 mean[xᵀ(q − h)], Δb₁ = 0.06 mean[q − h], ΔW₂ = 0.04 mean[hᵀ(t − z)], and Δb₂ = 0.04 mean[t − z]. Training uses 50 epochs, minibatches of 64, and three initialization/order seeds. No gradient passes between student layers. The first update omits the derivative of tanh. The target and error terms require a global external teaching channel, so this is a supervised local delta rule, not evidence that the full system is biologically local.

The fixed-hidden control uses the same architecture and output update but freezes W₁ and b₁. The shuffled control independently permutes teacher targets among training examples; it preserves target distribution while destroying pairing. The backpropagation control trains the same student architecture with Adam (learning rate 0.001) and teacher-feature mean squared error for 50 epochs. The ridge baseline maps pixels directly to teacher features (regularization α = 1). We also report the pixels and the teacher. These are exploratory fixed settings, not equally tuned algorithms or matched compute budgets.

### Metrics

For each test image, cosine compares student output with its standardized teacher feature; it is undefined for the pixel baseline. Linear CKA compares centered representation matrices [9]; it is computed separately on each evaluation split. For classification, a standardized logistic regression probe is trained with the 3,000 training labels on each frozen representation and evaluated on the validation and test images. Its label supervision is additional to the label-free student training, so its score belongs to the student-plus-probe system. Teacher similarity of the teacher with itself is 1 by definition. Results are means and sample standard deviations across three model seeds on the **same test images**, not confidence intervals or independent dataset replications. Ridge, pixel and teacher results are deterministic repetitions.

## 4. Results

| Representation | Teacher cosine | Linear CKA | Test probe accuracy |
|---|---:|---:|---:|
| Local student | 0.303 ± 0.000 | 0.341 ± 0.001 | 35.8 ± 0.2% |
| Fixed hidden | 0.295 ± 0.001 | 0.338 ± 0.001 | 34.9 ± 0.5% |
| Shuffled targets | −0.002 ± 0.019 | 0.085 ± 0.017 | 34.2 ± 1.0% |
| Backpropagation | 0.330 ± 0.000 | 0.377 ± 0.001 | 37.4 ± 0.3% |
| Linear ridge | 0.284 | 0.334 | 33.0% |
| Pixels | — | 0.208 | 33.9% |
| Teacher | 1.000 | 1.000 | 62.8% |

![Comparison of natural-image student conditions on test subset](../results/cifar/comparison.png)

**Figure 1.** Mean values across three model initializations on the same 2,000 CIFAR-10 official-test images; dots show seeds. Teacher values of 1 are identities, while cosine is not defined for pixels. The plot does not show uncertainty across dataset splits.

Paired teacher signals produced higher cosine and CKA than shuffled targets. However, the fixed-hidden student nearly matched the locally trained hidden layer in feature similarity, and ridge regression also obtained similar CKA. The hidden update improved mean probe accuracy by 0.85 percentage points over the fixed-hidden control in this setting; three initializations on one split cannot establish whether the difference generalizes. Backpropagation achieved the best student cosine and probe score, while the teacher was substantially stronger on the probe. Small positive CKA differences do not by themselves establish retained semantic knowledge.

### Additional teacher and input ablations

We ran two further exploratory controls on the same samples and model seeds, after inspecting the first results. First, we replaced the pretrained teacher with the same transformer architecture initialized from scratch with random seed 101. Second, we evaluated a matched-information view: the pretrained teacher received a bicubic 56×56 enlargement of the exact 8×8 area-downsampled image seen by the student. Teacher features were restandardized using the training split for each control. These are exploratory tests, not independent confirmation.

| Teacher and student condition | Test class-probe accuracy |
|---|---:|
| Pretrained teacher, original 32×32 information | 62.8% |
| Pretrained-teacher local student, 8×8 input | 35.8% |
| Randomly initialized teacher | 30.0% |
| Random-teacher local student, 8×8 input | 35.3% |
| Pretrained teacher, matched 8×8 information | 42.6% |
| Matched-view local student | 36.7% |
| Matched-view fixed-hidden student | 35.7% |
| Matched-view backpropagation student | 39.4% |

![Accuracy comparisons for teacher pretraining and matched information](../results/cifar/ablations.png)

**Figure 2.** Class-probe accuracy in teacher-pretraining and matched-information controls. Bars show mean values across three student seeds; dots are seeds, not independent data samples. Teacher features are fixed across seeds, and the random teacher uses only one random initialization.

The random-teacher student achieved mean CKA 0.916 to its **own random teacher**, much higher than the DINO student's CKA of 0.341 to DINO. These numbers compare similarity to different target representations and cannot be used to rank the students' semantic knowledge. The random-teacher student and pretrained-teacher student achieved similar class-probe accuracy in this setup (35.3% versus 35.8%); a single random teacher and a single data split are insufficient to establish equivalence or a reliable pretraining effect. When the teacher sees only the same 8×8 information as the student, the teacher probe falls to 42.6%; the local student reaches 36.7%. These observations motivate better view matching but do not isolate the causal role of resolution, because the teacher representation itself also changes.

## 5. Discussion and limitations

This experiment supports a narrow finding: a student can imitate part of a frozen DINOv2 feature vector with local teacher-driven error signals on the tested images. It does not show that learning the hidden layer is essential for most of the observed similarity, that the approach is competitive with tuned distillation, or that its transfer yields a practically strong classifier. The fixed-hidden and linear comparisons materially weaken the original interpretation of the digits pilot.

The main experiment uses different spatial resolutions; the matched-information ablation changes the teacher representation and therefore does not remove all confounding. There is one pretrained teacher architecture, one random-teacher initialization, one compact student, a single class-balanced sample and one split; seeds vary initialization and training order, not the sampled dataset. Teacher pretraining may have overlapping visual concepts or source images, which we did not audit. CKA and probe scores can reflect shared low-level image statistics, and the pixel input dimension and output alignment complicate comparisons. The local rule, backpropagation, ridge, and probe were not tuned fairly, and we did not benchmark other established local-learning algorithms. We report no compute, memory or learning-channel-cost advantage. The test subset has been repeatedly viewed during research and cannot serve as a final untouched holdout. The image-derived teaching signal is supplied through an engineered channel and does not model human perception or establish biological plausibility.

A credible major-venue submission would need an independently motivated contribution beyond combining existing techniques, stronger competitive baselines and ablations, matched teacher/student views, multiple teachers and natural-image datasets, held-out tasks and domains, separate validation-driven tuning, independent splits and an untouched final evaluation, uncertainty analysis and computational accounting. The present evidence is insufficient to claim this standard has been met.

## 6. Reproducibility

[Experiment code](../experiments/cifar_transfer.py), [per-condition data](../results/cifar/metrics.csv), [metadata](../results/cifar/metadata.json), [random-teacher results](../results/cifar/random_teacher.csv), [matched-view results](../results/cifar/matched_view.csv), and [vector figure](../results/cifar/comparison.pdf) are included. The README gives acquisition and execution instructions. The public dataset and teacher checkpoint are not redistributed. The teacher embedding cache must be regenerated if the checkpoint or preprocessing changes; it checks image identity but does not check the teacher checkpoint identity.

## References

1. G. Hinton, O. Vinyals and J. Dean, “Distilling the Knowledge in a Neural Network,” 2015. https://arxiv.org/abs/1503.02531
2. A. Nøkland and L. H. Eidnes, “Training Neural Networks with Local Error Signals,” ICML, 2019. https://proceedings.mlr.press/v97/nokland19a.html
3. L. Beyer et al., “Knowledge Distillation: A Good Teacher Is Patient and Consistent,” CVPR, 2022. https://openaccess.thecvf.com/content/CVPR2022/html/Beyer_Knowledge_Distillation_A_Good_Teacher_Is_Patient_and_Consistent_CVPR_2022_paper.html
4. M. Oquab et al., “DINOv2: Learning Robust Visual Features without Supervision,” 2023. https://arxiv.org/abs/2304.07193
5. S. Bartunov et al., “Assessing the Scalability of Biologically-Motivated Deep Learning Algorithms and Architectures,” NeurIPS, 2018. https://proceedings.neurips.cc/paper_files/paper/2018/hash/63c3ddcc7b23daa1e42dc41f9a44a873-Abstract.html
6. B. Illing, W. Gerstner and J. Brea, “Biologically plausible deep learning — but how far can we go with shallow networks?”, Neural Networks 118, 90–101, 2019. https://doi.org/10.1016/j.neunet.2019.06.001
7. A. Magotra and J. Kim, “Improvement of Heterogeneous Transfer Learning Efficiency by Using Hebbian Learning Principle,” Applied Sciences 10, 5631, 2020. https://doi.org/10.3390/app10165631
8. M. Tang, Y. Yang and Y. Amit, “Biologically Plausible Training Mechanisms for Self-Supervised Learning in Deep Networks,” Frontiers in Computational Neuroscience 16, 789253, 2022. https://doi.org/10.3389/fncom.2022.789253
9. S. Kornblith, M. Norouzi, H. Lee and G. Hinton, “Similarity of Neural Network Representations Revisited,” ICML, 2019. https://proceedings.mlr.press/v97/kornblith19a.html
10. A. Krizhevsky, “Learning Multiple Layers of Features from Tiny Images,” technical report, 2009. https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf
