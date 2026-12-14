# Video RDM analysis: comparing a 28-dimensional action space with visual, motion and posture models

This repository contains the Jupyter notebooks used to compare how **768 short video clips** are organised in a 28-dimensional action space with how the same clips are organised by five _control models_: low-level visual features, high-level visual features, global scene structure, motion energy and body posture.

The comparison uses **representational similarity analysis (RSA)**. For every model, a **representational dissimilarity matrix (RDM)** of size 768 × 768 is built, where entry _(i, j)_ is the distance between video _i_ and video _j_ in that model's feature space. RDMs are then compared with Spearman correlation and a permutation test.

- **Model of interest:** the 28-dimensional action-space RDM (and the RDM of each single dimension).
- **Control models:** AlexNet Conv1, AlexNet FC8, GIST, motion energy, body posture.

## Pipeline

```mermaid
flowchart LR
    V[("768 video clips")]
    W[("ws.csv<br/>768 x 28 weights")]

    V --> N1["01 AlexNet"] --> R1["conv1_rdm.npy<br/>fc8_rdm.npy"]
    V --> N2["02 GIST"] --> R2["RDM_gist_euclidean_raw.npy"]
    V --> N3["03 Motion energy"] --> R3["rdm_raw_normalized.npy"]
    V --> N4["04 Body posture"] --> R4["rdm.npy<br/>(rdm_body_posture.npy)"]
    W --> N5["05 Dimension weights"] --> R5["rdm_28_dim.npy<br/>rdm_0.npy ... rdm_27.npy"]

    R1 & R2 & R3 & R4 & R5 --> ALL(["RDMs collected in one folder"])
    ALL --> N6["06 Similarity<br/>control models vs 28-D RDM"]
    ALL --> N7["07 Similarity<br/>control models vs each dimension"]
```

## Repository structure

```
video-rdm-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── figures/                                  # example outputs shown below
└── notebooks/
    ├── 01_Feature_extraction_Alexnet.ipynb   # control model: Conv1 + FC8
    ├── 02_GIST.ipynb                         # control model: GIST
    ├── 03_Motion_Energy_v3.ipynb             # control model: motion energy
    ├── 04_Body_posture_rdm.ipynb             # control model: body posture
    ├── 05_28-dimensional_RDM.ipynb           # Model of interest: 28-D + per-dimension RDMs
    ├── 06_similarity_28-dimensional action space.ipynb          # RSA: control models vs 28-D RDM
    ├── 07_similarity_per-28-dimensional action space.ipynb       # RSA: control models vs each single dimension
    └── 08_Pose_extraction_vitpose.ipynb      # Standalone: raw ViTPose keypoints
```

Notebooks 01–05 are independent of each other and can be run in any order. Notebooks 06 and 07 need their outputs. Every notebook starts with a description of its inputs, outputs, method and parameters.

## Notebooks

| #   | Notebook                                        | What it does                                                                                                                           | Main output                                                        |
| --- | ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| 01  | `01_Feature_extraction_Alexnet`                 | Pretrained AlexNet on every 5th frame; averages **Conv1** (low-level) and **FC8** (high-level) activations per video; Euclidean RDMs   | `conv1_rdm.npy`, `fc8_rdm.npy`                                     |
| 02  | `02_GIST`                                       | GIST descriptor (32 Gabor filters, 4 × 4 grid → 512 features) from 5 frames per video; Euclidean RDM                                   | `RDM_gist_euclidean_raw.npy` (+ z-scored version)                  |
| 03  | `03_Motion_Energy_v3`                           | Motion-energy filter pyramid (`pymoten`, 1840 filters) on luminance movies; mean over time; Euclidean RDM                              | `rdm_raw_normalized.npy`, `rdm_zscored_normalized.npy`             |
| 04  | `04_Body_posture_rdm`                           | RT-DETR person detection + ViTPose keypoints → 43 posture features (normalised coordinates, 8 joint angles, trunk lean); Euclidean RDM | `rdm.npy`, `features_raw.npy`                                      |
| 05  | `05_Dimension_weight_RDM`                       | Euclidean RDM from the 768 × 28 dimension weights, plus one RDM per dimension                                                          | `rdm_euclidean_768x768.npy`, `rdm_0.npy … rdm_27.npy`              |
| 06  | `06_similarity_28-dimensional action space`     | Spearman correlation of each control RDM with the 28-D RDM; permutation test (1000 shuffles)                                           | `similarity_summary.csv`, bar plot                                 |
| 07  | `07_similarity_per-28-dimensional action space` | Same, separately for each dimension                                                                                                    | `similarity_summary_all_dims_new2.csv`, one bar plot per dimension |
| 08  | `08_Pose_extraction_vitpose`                    | _Standalone._ Saves all detected persons' ViTPose keypoints per video as JSON (run on a different video set)                           | one `.json` per video                                              |

## Data

The data are **not included** in this repository.

- **Videos:** 768 short clips (`001.mp4` … `768.mp4`), about 1 second each, 25 fps, 480 × 360 px, in one folder. Notebooks 01–04 read them from there.
- **Dimension weights `ws.csv`:** header-less table, 768 rows (one per video, **in the same order as the sorted file names**) × 28 columns (one per dimension). Notebook 05 reads it.
- The 28 dimensions are, in column order: craft, sport, speaking, interaction, food, crowd, mouth, nature / outdoor, child, vehicle, water, body, female, drawing, cleaning, gestures, aiming, knotting, winter sports, relaxation, force, animals, music, entering / leaving, handicraft, foot / stomping, sport / locomotion, hiking.
- Notebook 08 uses a different stimulus set (the `Archery` folder of the OpenNeuro dataset `ds004488`).

> **Row order matters.** Row/column _i_ of every RDM must refer to the same video in all notebooks: the _i_-th video in sorted file-name order (`001.mp4` is row 0). The file names are zero-padded, so alphabetical and natural sorting give the same order.

## Setup

The notebooks were run with Python 3.11.

**Paths.** All input/output paths are hard-coded in each notebook's configuration cell. Change them to your own folders before running. Cells that call `drive.mount(...)` are only needed on Colab and can be skipped locally.

## How to run

1. Put the videos in one folder and `ws.csv` somewhere accessible.
2. Run notebooks **01, 02, 03, 04, 05** (any order) after editing their paths. Each saves its RDM(s) as `.npy`.
3. Collect the RDMs in one folder. The similarity notebooks look for these file names:

   | Used as           | File name                    | Created by                                            |
   | ----------------- | ---------------------------- | ----------------------------------------------------- |
   | Conv1             | `conv1_rdm.npy`              | 01                                                    |
   | FC8               | `fc8_rdm.npy`                | 01                                                    |
   | Gist              | `RDM_gist_euclidean_raw.npy` | 02                                                    |
   | Motion Energy     | `rdm_raw_normalized.npy`     | 03                                                    |
   | Body Posture      | `rdm_body_posture.npy`       | 04 — saved as `rdm.npy`, **rename**                   |
   | 28-D model        | `rdm_28_dim.npy`             | 05 — saved as `rdm_euclidean_768x768.npy`, **rename** |
   | single dimensions | `rdm_0.npy … rdm_27.npy`     | 05                                                    |

4. Run **06** (all 28 dimensions combined) and **07** (single dimensions) after editing the paths in their configuration cells.

## Method summary

| Model             | Features per video                                                                          | Distance  |
| ----------------- | ------------------------------------------------------------------------------------------- | --------- |
| AlexNet Conv1     | 193,600 (64 × 55 × 55 activations, averaged over frames)                                    | Euclidean |
| AlexNet FC8       | 1,000 (ImageNet output layer, averaged over frames)                                         | Euclidean |
| GIST              | 512 (32 Gabor filters × 4 × 4 grid, averaged over 5 frames)                                 | Euclidean |
| Motion energy     | 1,840 (`pymoten` filter responses, averaged over time)                                      | Euclidean |
| Body posture      | 43 (34 normalised keypoint coordinates + 8 joint angles + trunk lean, averaged over frames) | Euclidean |
| 28-D action space | 28 dimension weights                                                                        | Euclidean |

**RSA.** The upper triangles of two RDMs (768 · 767 / 2 = 294,528 video pairs) are correlated with Spearman's rank correlation. Significance comes from a permutation test: the video labels of one RDM are shuffled (rows and columns together) 1000 times, and _p_ is the fraction of shuffled correlations that are at least as large as the observed one (one-sided).

## Note

- **Notebook 07 analyses only 5 of 28 dimensions** (`DIMS_TO_RUN = range(0, 5)`). Change it to `range(28)` for all.
- **Permutation test.** _p_-values are one-sided, have a resolution of 0.001 and are computed without a "+1" correction; negative correlations therefore get _p_ ≈ 1.
