# Local teacher-driven representation transfer on natural images: an exploratory DINOv2 study

**Status: research draft, not submission-ready.** This report presents a controlled pilot and a negative/qualified finding. It does not claim a new state-of-the-art method, statistical generality, or biological knowledge transfer.

## Abstract

We examine whether a small multilayer perceptron trained by local, teacher-driven delta rules can recover features from a frozen pretrained vision transformer. A DINOv2-small teacher processes 56×56 CIFAR-10 images; a two-layer student receives an 8×8 downsampled view and learns from paired teacher features without backpropagating error between student layers. On one fixed split, averaging over three initializations, the student achieves 0.303 cosine similarity and 0.341 linear centered kernel alignment (CKA) to standardized teacher features on 2,000 official test images. A random fixed-hidden-layer student with the same local output rule reaches 0.295 cosine and 0.338 CKA, and a backpropagation student reaches 0.330 and 0.377. A separately supervised linear probe achieves 35.8%, 34.9% and 37.4% accuracy respectively, compared with 62.8% using the teacher. The local rule produces image-dependent teacher-feature imitation, but the fixed-hidden baseline shows that most of the measured similarity does not require the proposed hidden-layer update. The results are exploratory and do not establish publication-level novelty or general efficacy.

## 1. Introduction

Knowledge distillation transfers a trained model's behavior to a smaller model [1]. Separately, local learning research studies whether individual layers can learn from local errors without ordinary end-to-end backpropagation [2]. The intersection is relevant to computational models of learning, but matching a model with a local rule does not by itself show that the brain can receive a pretrained model's knowledge. This work asks a narrower question: **does a teacher-driven update of a small student's hidden layer provide benefits beyond fixed random features when imitating a pretrained visual teacher?**

We evaluate paired teacher signals against shuffled targets, a fixed-hidden student, a direct ridge-regression map, and a backpropagation student. We report teacher-feature similarity and separately trained class probes. The fixed-hidden control is especially important: it separates the contribution of the hidden update from learning only the output mapping. Our results are limited to one shallow architecture, one teacher, one dataset and one data split.

## 2. Related work

### Hebbian learning and local plasticity

Hebbian-type learning rules have a long mathematical history. Oja's normalized rule extracts a principal component [48], while Sanger's generalized rule extends the analysis to multiple components [49]. Those rules are unsupervised correlations, whereas the present student receives explicit teacher-derived targets and a signed error. Competitive hidden units [38] and local image-analysis rules [40] demonstrate that local unsupervised learning can produce useful visual features; they do not establish that our supervised teaching channel exists in biological systems.

Modern approaches scale Hebbian and local methods to multilayer vision networks. Amato et al. [50] investigate Hebbian learning in convolutional models, while SoftHebb [39] and multilayer SoftHebb [36] study competitive Hebbian learning without the externally supplied target used here. FastHebb [41] investigates computationally efficient implementations. CLAPP [37] and Tang et al. [8] consider self-supervised representations under local-learning constraints, and Jaziri et al. [44] investigate architectural decomposition in that setting. PyTorch-Hebbian [43] provides a framework for investigating local updates. These are research baselines, not methods reproduced in our experiments; comparing against them is necessary before claiming a competitive local-learning result. Magotra and Kim [7] have already studied Hebbian transfer learning.

### Credit assignment and biological constraints

Backpropagation's feedback requirements have motivated feedback alignment [27], direct feedback alignment [28], weight-transport-free mechanisms [29], and difference target propagation [30]. These approaches make different assumptions about feedback and credit assignment from our layer-specific targets. Mostafa et al. [42] and Nøkland and Eidnes [2] study local errors, including fixed auxiliary mechanisms; thus the use of local targets is not itself a novel claim. Bartunov et al. [5] emphasize scaling comparisons with conventional learning, and Illing et al. [6] motivate shallow and random-feature controls. Our implementation avoids backpropagation *between student layers*, but requires a full teacher representation, normalization, a fixed projected target and per-unit error signals. Synaptic locality of an update therefore does not establish biological feasibility of the system as a whole.

### Distillation and pretrained visual teachers

Knowledge distillation [1] can use soft outputs or intermediate features. FitNets [21] uses intermediate hints, attention transfer [22] transfers attention maps, and similarity-preserving [23], relational [24] and contrastive representation distillation [25] transfer other aspects of teacher geometry. Teacher selection and student compatibility affect distillation [3, 45], and broader formulations are surveyed in [31]. Our feature-matching update is an intentionally simple comparison point; it is not shown to outperform these methods.

DINO [14] and DINOv2 [4] learn visual features through self-supervised teacher–student training, and DINOv2 is the pretrained frozen teacher in this study. Related self-supervised approaches use contrastive learning [11, 13, 46], clustering [15], teacher–student bootstrapping [12, 16, 35], redundancy reduction [19, 20], or masked reconstruction [18]. Vision Transformers [17] offer a different architecture from the convolutional backbones of VGG [34] and ResNet [33]. These citations provide context for the teacher and possible alternatives; none is evaluated as an alternative teacher in our experiments.

### Measuring representation transfer

Similarity measures such as SVCCA [26] and CKA [9] compare representations but need not establish task-relevant transfer. Ericsson et al. [47] evaluate self-supervised models across multiple tasks, which contrasts with our single task and highlights an important limitation. Model selection and evaluation require separate development and final data [32]. Accordingly, our comparison uses probes as well as feature similarity, reports a random-teacher control, and treats the inspected test set as exploratory. Stronger claims require independent datasets and a separate untouched test set.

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
11. Ting Chen et al., “A Simple Framework for Contrastive Learning of Visual Representations,” arXiv preprint, 2020. https://arxiv.org/abs/2002.05709
12. Jean-Bastien Grill et al., “Bootstrap your own latent: A new approach to self-supervised Learning,” arXiv preprint, 2020. https://arxiv.org/abs/2006.07733
13. Kaiming He et al., “Momentum Contrast for Unsupervised Visual Representation Learning,” arXiv preprint, 2019. https://arxiv.org/abs/1911.05722
14. Mathilde Caron et al., “Emerging Properties in Self-Supervised Vision Transformers,” arXiv preprint, 2021. https://arxiv.org/abs/2104.14294
15. Mathilde Caron et al., “Unsupervised Learning of Visual Features by Contrasting Cluster Assignments,” arXiv preprint, 2020. https://arxiv.org/abs/2006.09882
16. Xinlei Chen, Kaiming He, “Exploring Simple Siamese Representation Learning,” arXiv preprint, 2020. https://arxiv.org/abs/2011.10566
17. Alexey Dosovitskiy et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,” arXiv preprint, 2020. https://arxiv.org/abs/2010.11929
18. Kaiming He et al., “Masked Autoencoders Are Scalable Vision Learners,” arXiv preprint, 2021. https://arxiv.org/abs/2111.06377
19. Jure Zbontar et al., “Barlow Twins: Self-Supervised Learning via Redundancy Reduction,” arXiv preprint, 2021. https://arxiv.org/abs/2103.03230
20. Adrien Bardes, Jean Ponce, Yann LeCun, “VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning,” arXiv preprint, 2021. https://arxiv.org/abs/2105.04906
21. Adriana Romero et al., “FitNets: Hints for Thin Deep Nets,” arXiv preprint, 2014. https://arxiv.org/abs/1412.6550
22. Sergey Zagoruyko, Nikos Komodakis, “Paying More Attention to Attention: Improving the Performance of Convolutional Neural Networks via Attention Transfer,” arXiv preprint, 2016. https://arxiv.org/abs/1612.03928
23. Frederick Tung, Greg Mori, “Similarity-Preserving Knowledge Distillation,” arXiv preprint, 2019. https://arxiv.org/abs/1907.09682
24. Wonpyo Park et al., “Relational Knowledge Distillation,” arXiv preprint, 2019. https://arxiv.org/abs/1904.05068
25. Yonglong Tian, Dilip Krishnan, Phillip Isola, “Contrastive Representation Distillation,” arXiv preprint, 2019. https://arxiv.org/abs/1910.10699
26. Maithra Raghu et al., “SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning Dynamics and Interpretability,” arXiv preprint, 2017. https://arxiv.org/abs/1706.05806
27. Timothy P. Lillicrap et al., “Random feedback weights support learning in deep neural networks,” arXiv preprint, 2014. https://arxiv.org/abs/1411.0247
28. Arild Nøkland, “Direct Feedback Alignment Provides Learning in Deep Neural Networks,” arXiv preprint, 2016. https://arxiv.org/abs/1609.01596
29. Mohamed Akrout et al., “Deep Learning without Weight Transport,” arXiv preprint, 2019. https://arxiv.org/abs/1904.05391
30. Dong-Hyun Lee et al., “Difference Target Propagation,” arXiv preprint, 2014. https://arxiv.org/abs/1412.7525
31. Jianping Gou et al., “Knowledge Distillation: A Survey,” arXiv preprint, 2020. https://arxiv.org/abs/2006.05525
32. Sebastian Raschka, “Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning,” arXiv preprint, 2018. https://arxiv.org/abs/1811.12808
33. Kaiming He et al., “Deep Residual Learning for Image Recognition,” arXiv preprint, 2015. https://arxiv.org/abs/1512.03385
34. Karen Simonyan, Andrew Zisserman, “Very Deep Convolutional Networks for Large-Scale Image Recognition,” arXiv preprint, 2014. https://arxiv.org/abs/1409.1556
35. Alexei Baevski et al., “data2vec: A General Framework for Self-supervised Learning in Speech, Vision and Language,” arXiv preprint, 2022. https://arxiv.org/abs/2202.03555
36. Adrien Journé et al., “Hebbian Deep Learning Without Feedback,” arXiv preprint, 2022. https://arxiv.org/abs/2209.11883
37. Bernd Illing et al., “Local plasticity rules can learn deep representations using self-supervised contrastive predictions,” arXiv preprint, 2020. https://arxiv.org/abs/2010.08262
38. Dmitry Krotov, John Hopfield, “Unsupervised Learning by Competing Hidden Units,” arXiv preprint, 2018. https://arxiv.org/abs/1806.10181
39. Timoleon Moraitis et al., “SoftHebb: Bayesian Inference in Unsupervised Hebbian Soft Winner-Take-All Networks,” arXiv preprint, 2021. https://arxiv.org/abs/2107.05747
40. Leopold Grinberg, John Hopfield, Dmitry Krotov, “Local Unsupervised Learning for Image Analysis,” arXiv preprint, 2019. https://arxiv.org/abs/1908.08993
41. Gabriele Lagani et al., “FastHebb: Scaling Hebbian Training of Deep Neural Networks to ImageNet Level,” arXiv preprint, 2022. https://arxiv.org/abs/2207.03172
42. Hesham Mostafa, Vishwajith Ramesh, Gert Cauwenberghs, “Deep supervised learning using local errors,” arXiv preprint, 2017. https://arxiv.org/abs/1711.06756
43. Jules Talloen, Joni Dambre, Alexander Vandesompele, “PyTorch-Hebbian: facilitating local learning in a deep learning framework,” arXiv preprint, 2021. https://arxiv.org/abs/2102.00428
44. Achref Jaziri et al., “Representation Learning in a Decomposed Encoder Design for Bio-inspired Hebbian Learning,” arXiv preprint, 2023. https://arxiv.org/abs/2401.08603
45. Dae Young Park et al., “Learning Student-Friendly Teacher Networks for Knowledge Distillation,” arXiv preprint, 2021. https://arxiv.org/abs/2102.07650
46. Aaron van den Oord, Yazhe Li, Oriol Vinyals, “Representation Learning with Contrastive Predictive Coding,” arXiv preprint, 2018. https://arxiv.org/abs/1807.03748
47. Linus Ericsson, Henry Gouk, Timothy M. Hospedales, “How Well Do Self-Supervised Models Transfer?,” arXiv preprint, 2020. https://arxiv.org/abs/2011.13377
48. E. Oja, “Simplified neuron model as a principal component analyzer,” Journal of Mathematical Biology 15, 267–273, 1982. https://doi.org/10.1007/BF00275687
49. T. D. Sanger, “Optimal unsupervised learning in a single-layer linear feedforward neural network,” Neural Networks 2, 459–473, 1989. https://doi.org/10.1016/0893-6080(89)90044-0
50. G. Amato, F. Carrara, F. Falchi, C. Gennaro and G. Lagani, “Hebbian Learning Meets Deep Convolutional Neural Networks,” ICIAP, 2019. https://falchi.isti.cnr.it/Draft/2019-ICIAP-HLMSD.pdf
