# Deformable Spiking GS Notes

This folder contains the project-stage implementation that integrates a SpikingGS-inspired opacity gate into a Deformable-3D-Gaussians style pipeline.

Important files:

- `utils/spiking_neuron.py`: SNN-style opacity gate.
- `scene/gaussian_model.py`: Gaussian model integration.
- `compare_experiments.py`: comparison runner used during the project.
- `evaluate_models.py`: evaluation helper used for PSNR / SSIM / LPIPS and Gaussian statistics.
- `comparison_hook_20251116_174936.json`, `evaluation_hook_20000.json`: representative recorded experiment outputs.

Large datasets, checkpoints and rendered outputs are not included.
