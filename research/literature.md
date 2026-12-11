# Literature and novelty audit

The core idea of teacher–student knowledge transfer is established, and the use of local error signals for training neural networks is established. This project should not claim either concept as novel. A possible research contribution would have to be a specific new method or a carefully controlled finding about the circumstances under which a local rule can recover features from a modern pretrained vision model. The experiments completed so far are exploratory and do not yet establish such a contribution.

## Related work

**Knowledge distillation.** Hinton, Vinyals and Dean [1] describe transferring behavior from a larger trained model to a smaller one. Beyer et al. [2] study distillation as function matching, emphasizing consistent teacher–student inputs and training protocol. Our present teacher and student receive the same image but different resolutions; this difference is a significant confound when comparing representational accuracy.

**Vision teachers.** DINOv2 [3] learns visual representations through large-scale self-supervised training. Our work freezes a public DINOv2 checkpoint and trains a different student after that pretraining; it does not reproduce DINOv2's own self-distillation procedure or claim that DINOv2 was trained by our local rule.

**Local learning and credit assignment.** Nøkland and Eidnes [4] train networks using local error signals. Bartunov et al. [5] evaluate biologically motivated methods against backpropagation on challenging recognition tasks, emphasizing the importance of matched practical baselines. Illing et al. [6] explicitly study how far shallow local-learning methods and fixed features can go. The present fixed-random-hidden control is essential for assessing whether hidden-layer learning adds anything. Closely related work means random projections and local objectives cannot be claimed as novel without a deeper prior-art search.

**Hebbian transfer and biological constraints.** Magotra and Kim [7] explicitly study Hebbian transfer learning. Tang et al. [8] investigate self-supervised deep learning under biologically motivated training constraints. Our teacher-driven error vector and projected hidden targets require an external teaching channel; a per-synapse update being local does not make the entire system biologically plausible. The source teacher was itself trained by conventional methods, and no experiment involves a brain.

**Representation evaluation.** Kornblith et al. [9] introduce CKA as a way to compare learned representations. Similarity to a pretrained teacher is useful evidence of feature imitation, but it does not prove semantic transfer or downstream usefulness. Linear probes, label-free controls, and independent datasets are needed alongside representational metrics.

## Publication gaps

- Establish a genuinely distinct contribution against these and newer papers, not merely a different teacher model.
- Use multiple pretrained teachers, multiple datasets and tasks, multiple data budgets and strong contemporary local-learning baselines.
- Match teacher and student views, report training budgets and tune each baseline fairly on development data; reserve an untouched test set.
- Extend the random-weight teacher, shuffled-target, fixed hidden and linear-map controls already tested to multiple independently initialized teachers, datasets and data splits; add further hidden-teaching ablations.
- Address uncertainty over data splits and model initializations, not just repeated seeds on one split. Audit dataset overlap with teacher pretraining where possible.
- Quantify memory, computation and teaching-channel costs; the local update does not automatically imply a more efficient system.
- Provide a complete independent reproducibility package and critical expert review. Major-venue acceptance cannot be guaranteed.

## References

1. G. Hinton, O. Vinyals, and J. Dean, “Distilling the Knowledge in a Neural Network,” 2015. https://arxiv.org/abs/1503.02531
2. L. Beyer et al., “Knowledge Distillation: A Good Teacher Is Patient and Consistent,” CVPR, 2022. https://openaccess.thecvf.com/content/CVPR2022/html/Beyer_Knowledge_Distillation_A_Good_Teacher_Is_Patient_and_Consistent_CVPR_2022_paper.html
3. M. Oquab et al., “DINOv2: Learning Robust Visual Features without Supervision,” 2023. https://arxiv.org/abs/2304.07193
4. A. Nøkland and L. H. Eidnes, “Training Neural Networks with Local Error Signals,” ICML, 2019. https://proceedings.mlr.press/v97/nokland19a.html
5. S. Bartunov et al., “Assessing the Scalability of Biologically-Motivated Deep Learning Algorithms and Architectures,” NeurIPS, 2018. https://proceedings.neurips.cc/paper_files/paper/2018/hash/63c3ddcc7b23daa1e42dc41f9a44a873-Abstract.html
6. B. Illing, W. Gerstner and J. Brea, “Biologically plausible deep learning — but how far can we go with shallow networks?”, 2019. https://arxiv.org/abs/1905.04101
7. A. Magotra and J. Kim, “Improvement of Heterogeneous Transfer Learning Efficiency by Using Hebbian Learning Principle,” Applied Sciences, 2020. https://www.mdpi.com/2076-3417/10/16/5631
8. M. Tang, Y. Yang and Y. Amit, “Biologically Plausible Training Mechanisms for Self-Supervised Learning in Deep Networks,” Frontiers in Computational Neuroscience, 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC8977509/
9. S. Kornblith, M. Norouzi, H. Lee and G. Hinton, “Similarity of Neural Network Representations Revisited,” ICML, 2019. https://proceedings.mlr.press/v97/kornblith19a.html
