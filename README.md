# SRTP Spiking Dynamic Gaussians

This repository contains experimental code for an undergraduate SRTP / Xinmiao project on applying SNN-style learnable threshold gates to dynamic 3D Gaussian representations.

The project includes two exploratory implementations:

## 1. `deformable-spiking-gs/`

An exploratory integration of a SpikingGS-inspired opacity gate into a Deformable-3D-Gaussians style dynamic reconstruction pipeline.

Main idea:

- use an Integrate-and-Fire inspired `SpikingNeuron` gate on Gaussian opacity;
- learn the opacity threshold through surrogate gradients;
- reduce low-contribution Gaussians while preserving dynamic deformation.

Representative result from the project report:

| Metric | Deformable GS | Ours |
|---|---:|---:|
| Training speed | 123.10 it/s | 166.36 it/s |
| Gaussian count | 21.25k | 8.37k |
| Model size | 5.03 MB | 1.98 MB |
| PSNR | 34.47 dB | 34.45 dB |
| SSIM | 0.9792 | 0.9766 |

## 2. `mosca-snn-semantic-anchor/`

An exploratory integration of an SNN semantic anchor gate into a MoSca-style 4D reconstruction system.

Main idea:

- add learnable semantic features to Gaussian points and scaffold nodes;
- compute Gaussian-node semantic similarity;
- apply a learnable SNN-style gate to modulate skinning weights.

Representative result from the project report:

| Metric | MoSca | Ours |
|---|---:|---:|
| Dynamic Gaussian count | 140.83k | 120.61k |
| FPS | 29.72 | 34.92 |
| PSNR | 33.49 dB | 33.08 dB |
| SSIM | 0.9013 | 0.8954 |

## Notes

- This is a research-training code release, not a polished production implementation.
- Datasets, trained weights, rendered videos, checkpoints, logs, and large intermediate outputs are intentionally excluded.
- The code builds on existing open-source research projects. Please refer to the license files and original project documentation inside each subdirectory.
- Some scripts may still contain project-specific paths from the original experimental environment and may need path adjustments before reuse.
