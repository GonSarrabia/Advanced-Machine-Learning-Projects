# Advanced Machine Learning — Projects Portfolio

<p align="center">
  <img src="https://images.unsplash.com/photo-1550751827-4bd374c3f58b?auto=format&fit=crop&w=1200&q=80" width="600" alt="Abstract AI visualization">
</p>

This repository collects my projects from the **Advanced Machine Learning (AML)** course at the Hebrew University of Jerusalem.  
Datasets and trained artifacts are **excluded** from version control (see `.gitignore`).

## Table of Contents
- [Projects](#projects)
- [Quickstart](#quickstart)
- [Datasets](#datasets)
- [Repository Structure](#repository-structure)
- [Contributing](#contributing)
- [License](#license)

## Projects
| Project | Topics | Highlights | Folder |
|---|---|---|---|
| Supervised Classification & VAE | CNNs, MLPs, Autoencoders | Baseline supervised pipeline + Variational Autoencoder experiments | [`supervised_classification_VAE`](./supervised_classification_VAE) |
| Normalizing Flows & Flow Matching | NF, FM, density modeling | Reproducible flows; utilities for synthetic data | [`normalizing_flows_flow_matching`](./normalizing_flows_flow_matching) |
| VICReg-based SSL | Self-Supervised Learning, VICReg | Augmentations, representation learning, evaluation scripts | [`VICReg_SSL`](./VICReg_SSL) |
| RL Reward Models (bonus) | RL, preference/reward modeling | GMM experiments / analysis utilities | [`RL_reward_models`](./RL_reward_models) |

> Outputs (plots/checkpoints) may appear under `Outputs/` or project-specific folders and are ignored by Git.

## Quickstart
- **Python**: 3.10+ recommended  
- Create a virtual environment:
  ```bash
  python -m venv .venv
  # Windows:
  .\.venv\Scripts\activate
  # Unix/Mac:
  source .venv/bin/activate
