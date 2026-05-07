# MoSca SNN Semantic Anchor Notes

This folder contains the project-stage implementation that adds an SNN-style semantic anchor gate to a MoSca-style dynamic reconstruction system.

Important files:

- `lib_mosca/snn_semantic_anchor.py`: SNN semantic gate, semantic losses and sparse threshold regularization.
- `lib_mosca/dynamic_gs.py`: dynamic Gaussian integration points.
- `lib_mosca/mosca.py`: scaffold / skinning integration points.
- `lib_mosca/test_snn_semantic.py`: unit tests for the SNN semantic anchor module.
- `eval_train_quality.py`, `eval_wild.py`: evaluation helpers used during the project.

Large datasets, checkpoints, logs, rendered videos and downloaded model weights are not included.
