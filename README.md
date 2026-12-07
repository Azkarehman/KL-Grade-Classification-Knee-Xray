# KL Grade Classification in Knee X-ray Images

Deep-learning experiments for automatically grading knee osteoarthritis (OA) severity on the **Kellgren–Lawrence (KL) scale** (grades 0–4) from plain knee radiographs.

This work was carried out at the **Healthhub AI Research Center**.

![Python](https://img.shields.io/badge/Python-3.7-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.x-orange)
![License](https://img.shields.io/badge/License-AGPL--3.0-green)

---

## Table of contents

- [Background](#background)
- [Approaches](#approaches)
  - [1. Dual-input CNN](#1-dual-input-cnn)
  - [2. Autoencoder with cascade pipeline](#2-autoencoder-with-cascade-pipeline)
  - [3. Adversarial autoencoder](#3-adversarial-autoencoder)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Dataset layout](#dataset-layout)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Background

The KL scale is the standard radiographic grading system for knee OA:

| Grade | Meaning |
|:-----:|---------|
| 0 | No OA |
| 1 | Doubtful – possible osteophyte, doubtful joint-space narrowing |
| 2 | Minimal – definite osteophytes, possible narrowing |
| 3 | Moderate – multiple osteophytes, definite narrowing, some sclerosis |
| 4 | Severe – large osteophytes, marked narrowing, severe sclerosis |

Neighbouring grades (especially 0/1/2) look very similar, which makes this a hard fine-grained classification problem. The experiments below explore different ways of tackling it.

---

## Approaches

### 1. Dual-input CNN

📁 [`dual input model/`](dual%20input%20model)

![Dual input model architecture](dual%20input%20model/dual_input_model_description.png)

- Each 224×224 knee image is cropped around the joint and split into **medial** and **lateral** halves (mirrored for left/right knees so the halves are always aligned).
- Each half is passed through its own convolutional branch; the features are **concatenated** and fed to dense layers that predict the KL grade.
- **Pre-processing:** histogram equalization + min–max normalization.
- **Multi-task learning:** an auxiliary head predicts whether the image is a **left or right** knee. This task converges quickly and regularizes the main task. Loss weights of **0.75 : 0.35** (KL grade : side) gave the best accuracy.
- Evaluated with **5-fold cross-validation**.
- A trained checkpoint is included: `dual input model/tito(77.4).hdf5`.

![Dual input model results](https://user-images.githubusercontent.com/21049855/102966384-21f0a600-4533-11eb-8491-8ef4c599afe3.png)

### 2. Autoencoder with cascade pipeline

📁 [`Latest/Autoencoder with Cascade Pipeline/`](Latest/Autoencoder%20with%20Cascade%20Pipeline)

A hierarchical (coarse-to-fine) approach built on a convolutional autoencoder. Each classifier shares an encoder that is trained jointly with a decoder (reconstruction loss), and a classification head operates on the latent representation.

```
                    ┌──────────────────────┐
   X-ray  ───────►  │ Stage 1: binary       │
                    │ {0,1,2}  vs  {3,4}    │
                    └─────────┬────────────┘
                 ┌────────────┴────────────┐
                 ▼                         ▼
     ┌──────────────────────┐   ┌──────────────────────┐
     │ Stage 2a: 3-class     │   │ Stage 2b: binary      │
     │ grade 0 / 1 / 2       │   │ grade 3 / 4           │
     └──────────────────────┘   └──────────────────────┘
```

- Input size 128×128, grayscale.
- Custom **macro-F1-based loss** for the binary classifiers to handle class imbalance, combined with an MSE reconstruction loss.
- Final KL grade is obtained by routing each image through the cascade.

### 3. Adversarial autoencoder

📁 [`adversarial autoencoder/`](adversarial%20autoencoder)

- An adversarial autoencoder (AAE) whose latent space is regularized to follow a standard normal distribution N(0, 1).
- The decoder reconstructs the original image, while a **KL grader** head predicts the grade from the latent vector.
- Includes utilities to reconstruct images, generate images from latent vectors and plot the latent space (t-SNE).

![Adversarial autoencoder](https://user-images.githubusercontent.com/21049855/103620420-cb458c00-4f76-11eb-9d3c-018ce6209d7b.png)

---

## Results

| Model | Evaluation | Accuracy |
|-------|-----------|:--------:|
| Dual-input CNN (multi-task) | 5-fold CV | **~80 %** mean (near-perfect on grade 2) |
| Adversarial autoencoder | Test split | ~50 % |
| Autoencoder + cascade pipeline | Test split | see notebook |

> Results were obtained on the authors' private data split and are not directly comparable to published benchmarks.

---

## Repository structure

```
.
├── dual input model/
│   ├── main.ipynb                       # data loading, model, 5-fold CV training & evaluation
│   ├── dual_input_model_description.png # architecture diagram
│   └── tito(77.4).hdf5                  # trained weights
├── Latest/
│   └── Autoencoder with Cascade Pipeline/
│       └── main.ipynb                   # autoencoder + cascaded classifiers
├── adversarial autoencoder/
│   └── aae_main.py                      # adversarial autoencoder (CLI with absl flags)
├── SEMIXUP/                             # copy of the Collagen framework (MIPT-Oulu) used for SeMixup experiments
├── requirements.txt
└── LICENSE
```

---

## Getting started

```bash
git clone https://github.com/Azkarehman/-KL-Grade-Classification-in-Knee-Xray-Images-.git
cd -KL-Grade-Classification-in-Knee-Xray-Images-
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Notebooks:** open `dual input model/main.ipynb` or `Latest/Autoencoder with Cascade Pipeline/main.ipynb` in Jupyter and set `DATASET_PATH` to your data folder.

**Adversarial autoencoder:**

```bash
cd "adversarial autoencoder"
python aae_main.py --train --epochs 50 --batchsize 100 --latent_dim 2
python aae_main.py --reconstruct        # reconstruct test images
python aae_main.py --plot               # visualize latent space
```

> The scripts set `CUDA_VISIBLE_DEVICES` near the top — change it to match your GPU setup.

---

## Dataset layout

The loaders expect 224×224 grayscale PNG knee images organized by split and KL grade, where the **folder name ends with the grade** and the **file name ends with `L` or `R`** (knee side):

```
kneeKL224/
├── train/
│   ├── 0/  xxxxL.png, xxxxR.png, ...
│   ├── 1/
│   ├── 2/
│   ├── 3/
│   └── 4/
├── val/
│   └── 0 … 4/
└── test/
    └── 0 … 4/
```

The dataset itself is **not** included in this repository.

---

## Acknowledgements

- Healthhub AI Research Center.
- The `SEMIXUP/` folder contains the [Collagen](https://github.com/MIPT-Oulu/Collagen) framework by the Research Unit of Medical Imaging, Physics and Technology (University of Oulu), distributed under the MIT License (see `SEMIXUP/LICENSE`).

## License

This project is licensed under the **GNU AGPL-3.0** – see [LICENSE](LICENSE). Third-party code in `SEMIXUP/` keeps its original MIT license.
