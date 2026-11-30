# UniMAP (CVPR 2025): Pascal-Context → Cityscapes reproduction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AIVIETNAM-AIO-khaisiubeo/Domain_Adaption_Self-study/blob/main/UniMAP_CVPR2025/UniMAP_PascalContext_to_Cityscapes.ipynb)

A step-by-step, from-scratch PyTorch re-implementation of
**Universal Domain Adaptation for Semantic Segmentation** (Choe et al., CVPR 2025, [arXiv 2505.22458](https://arxiv.org/abs/2505.22458)).
The official code is not released yet. This version is built from the paper, its supplementary material, and the public code of
[BUS](https://github.com/KHU-AGI/BUS) (CVPR 2024), which UniMAP extends.

**Scope:** the main semantic-segmentation result on **Pascal-Context → Cityscapes** (OPDA-SS, Table 1) and **Figure 3** (Image / Ground Truth / UniMAP).

| Paper, Table 1 (UniMAP) | Common mIoU | Private IoU | H-score |
|---|---|---|---|
| reported | 60.94 | 31.27 | 41.33 |
| this notebook | *run it and fill in* | | |

## Files
| File | What it is |
|---|---|
| `UniMAP_PascalContext_to_Cityscapes.ipynb` | The whole pipeline, one step per section: data → labels → model → ETF → DSPD → TIM → training → evaluation → Figure 3 |

## How to run
1. Open the notebook (Colab badge above, Kaggle, or local Jupyter) and run all cells with the default `RUN_MODE = 'smoke'`.
   It builds a tiny synthetic dataset with the real file layout and runs every step on CPU in ~2 minutes.
2. Set `RUN_MODE = 'paper'`, mount Drive on Colab (checkpoints go to `WORK_DIR`), and run all cells.
   * Cityscapes needs a free account. The notebook asks for the credentials and downloads ~11 GB.
   * Pascal-Context (VOC2010 images + Stanford annotations) downloads automatically (~1.3 GB).
   * Training is 40k iterations, batch 2 of 512 × 512 crops, MiT-B5 + HRDA. It needs one GPU with at least 16 GB.
     Re-running the notebook resumes from `latest.pth`.
     On slow GPUs set `CFG['amp'] = 'fp16'` (T4/P100) or `'bf16'` (A100/L4).

## What was verified while building it
* The MiT-B5 implementation reproduces HuggingFace `SegformerModel` on the ImageNet weights (max abs diff < 1e-3, all 4 stages).
* The Pascal-Context converter, run on the real annotation files, reproduces the standard 59-class ids.
* `proto_loss` matches a literal per-pixel implementation of Eq. 6–9.
* The fixed ETF is the *standard* simplex ETF of Definition 1 in Papyan, Han & Donoho, [*Prevalence of neural collapse during the terminal phase of deep learning training*](https://arxiv.org/abs/2008.08186) (PNAS 2020), which UniMAP cites for it. Nothing is generated randomly; the notebook checks ‖p‖ = 1 and cos = −1/110 for every pair.
* Pseudo-labelling (Eq. 2/3/10–12), TIM (Eq. 13–15), target RCS, HRDA gradients, DECON, the metrics, checkpoint resume and bf16 autocast all have unit tests.
* A 250-iteration CPU run shows the expected dynamics: q_t rises, the unknown ratio falls, and L_proto^t switches on.

The notebook has **not** been trained on the real data yet, so the paper-mode numbers are still to be measured.
The last section of the notebook lists every place where the paper is silent and a choice had to be made.
Those choices are the main reasons a result could differ from Table 1.
