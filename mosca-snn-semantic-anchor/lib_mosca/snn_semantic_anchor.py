"""
SNN Semantic Anchoring for MoSca
=================================
Adds learnable semantic features to Gaussian points and MoSca scaffold nodes,
then gates skinning weights via a Spiking Neural Network (SNN), preventing
Gaussian stickiness between geometrically close but semantically distinct objects.

Key insight borrowed from SpikingGS (scene/gaussian_model.py):
  - Use a learnable threshold Vth with a triangular surrogate gradient so the
    hard thresholding step becomes end-to-end differentiable.
  - A sparsity loss 1/(Vth + eps) gradually drives the threshold up, pruning
    weak semantic connections while preserving strong ones.

Main components:
  SpikingGate           – autograd Function with surrogate gradient
  SemanticAnchorSNN     – nn.Module wrapping SpikingGate
  compute_semantic_comoving_loss  – InfoNCE-style contrastive supervision
  compute_semantic_sparsity_loss  – sparsity regulariser (drives Vth up)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Surrogate-gradient Spiking Gate
# ---------------------------------------------------------------------------

class SpikingGate(torch.autograd.Function):
    """
    Hard threshold gate with triangular surrogate gradient.

    Forward
    -------
    out = (sim >= thresh).float()   # 1 if semantically compatible, 0 otherwise

    Backward
    --------
    grad_sim   : gradient passes through only on activated connections (out=1).
    grad_thresh: triangular hat surrogate, non-zero only when |sim - thresh| < k.

    Design mirrors SpikingNeuron in SpikingGS (scene/gaussian_model.py lines 111-129).
    The main difference: input is cosine similarity ∈ [-1,1] rather than opacity.
    """

    @staticmethod
    def forward(ctx, sim: torch.Tensor, thresh: torch.Tensor) -> torch.Tensor:
        # sim   : [N, K]  cosine similarities
        # thresh: scalar  learnable global threshold
        out = (sim >= thresh).float()  # [N, K]
        ctx.save_for_backward(sim, out, thresh)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        sim, out, thresh = ctx.saved_tensors
        # Gradient for sim: flow only where gate was active
        grad_sim = grad_output * out
        # Surrogate gradient for thresh: triangular hat around thresh
        lm = 10.0   # amplitude scale (same as SpikingGS)
        k  = 0.1    # half-width of triangle window
        hat = ((k - torch.abs(sim - thresh)) / k ** 2).clamp(min=0.0)
        grad_thresh = (-lm * sim * grad_output * hat).sum().reshape(thresh.shape)
        return grad_sim, grad_thresh


# ---------------------------------------------------------------------------
# SemanticAnchorSNN module
# ---------------------------------------------------------------------------

class SemanticAnchorSNN(nn.Module):
    """
    SNN-based semantic gating module for Gaussian anchoring.

    Given per-Gaussian and per-node semantic feature vectors, this module
    computes cosine similarity for each (Gaussian, candidate-node) pair and
    applies a learnable threshold gate, yielding a binary (or soft) gate
    tensor that modulates the RBF skinning weights inside MoSca.

    Parameters
    ----------
    semantic_dim : int
        Dimensionality of the semantic feature space. Default 64.
    init_thresh : float
        Initial value for Vth_sem. Start at 0.0 (= pass all) for warm-up;
        the sparsity loss will push it upward during training. Default 0.0.

    Forward inputs
    --------------
    gs_semantic   : Tensor [N, D]  – Gaussian point semantic features
    node_semantic : Tensor [M, D]  – Scaffold node semantic features
    sk_ind        : Tensor [N, K]  – K candidate node indices per Gaussian
                                     (= topo_knn_ind[attach_ind] from MoSca)

    Forward output
    --------------
    gate : Tensor [N, K]  – Binary gate (1 = active, 0 = suppressed)
    """

    def __init__(self, semantic_dim: int = 64, init_thresh: float = 0.0):
        super().__init__()
        self.D = semantic_dim
        # Single global learnable threshold – analogous to Vth_opa in SpikingGS
        self.Vth_sem = nn.Parameter(torch.tensor([init_thresh]))
        self._gate_fn = SpikingGate.apply

    def forward(
        self,
        gs_semantic: torch.Tensor,    # [N, D]
        node_semantic: torch.Tensor,  # [M, D]
        sk_ind: torch.Tensor,         # [N, K]
    ) -> torch.Tensor:                # [N, K]
        # Gather candidate node semantics for each Gaussian
        candidate_sem = node_semantic[sk_ind]               # [N, K, D]

        # L2-normalise for cosine similarity
        gs_norm   = F.normalize(gs_semantic, dim=-1)        # [N, D]
        cand_norm = F.normalize(candidate_sem, dim=-1)      # [N, K, D]

        # Cosine similarity
        sim = (gs_norm[:, None, :] * cand_norm).sum(-1)     # [N, K]

        # SNN gate
        gate = self._gate_fn(sim, self.Vth_sem)             # [N, K]
        return gate

    @torch.no_grad()
    def get_sparsity_ratio(
        self,
        gs_semantic: torch.Tensor,
        node_semantic: torch.Tensor,
        sk_ind: torch.Tensor,
    ) -> float:
        """Fraction of connections that are currently suppressed (gate==0)."""
        gate = self.forward(gs_semantic, node_semantic, sk_ind)
        return (gate == 0).float().mean().item()


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def compute_semantic_comoving_loss(
    gs_semantic: torch.Tensor,    # [N, D]
    attach_ind: torch.Tensor,     # [N]   node index per Gaussian
    node_grouping: torch.Tensor,  # [M]   object-group id per node
    temperature: float = 0.1,
    max_pairs: int = 2048,
) -> torch.Tensor:
    """
    InfoNCE-style co-motion contrastive loss.

    Grouping strategy (adaptive):
      - Multi-object scene (>1 unique group): positives = same object,
        negatives = different objects.
      - Single-object / wild mode (1 unique group): fall back to node-level
        grouping — positives = same scaffold node, negatives = different nodes.
        This creates a part-level semantic embedding useful for preventing
        intra-object Gaussian drift to distant scaffold nodes.

    Gradient guard: when features are exactly zero (cold-start), add a small
    L2 regularisation term so that gradients are non-zero from the start.
    """
    N = gs_semantic.shape[0]

    gs_norm = F.normalize(gs_semantic, dim=-1, eps=1e-8)   # [N, D]

    # Choose grouping level
    n_obj_groups = len(node_grouping.unique())
    if n_obj_groups > 1:
        # Multi-object: object-level contrastive
        gs_group = node_grouping[attach_ind].long()        # [N]
    else:
        # Single-object (wild mode): node-level contrastive
        # Each scaffold node acts as a "part" — Gaussians on the same node
        # should have similar features; across nodes they should differ.
        gs_group = attach_ind.long()                       # [N]

    # Subsample for memory efficiency
    if N > max_pairs:
        idx = torch.randperm(N, device=gs_semantic.device)[:max_pairs]
        gs_norm  = gs_norm[idx]
        gs_group = gs_group[idx]

    S = gs_norm.shape[0]
    sim_matrix = torch.mm(gs_norm, gs_norm.t()) / temperature  # [S, S]

    eye      = torch.eye(S, dtype=torch.bool, device=gs_semantic.device)
    pos_mask = (gs_group[:, None] == gs_group[None, :]) & ~eye

    if not pos_mask.any():
        # Degenerate: only one group in subsample — use L2 feature norm loss
        return (1.0 - gs_semantic.norm(dim=-1).clamp(max=1.0)).mean()

    # Numerically stable InfoNCE
    sim_max  = sim_matrix.max(dim=1, keepdim=True).values.detach()
    exp_sim  = torch.exp(sim_matrix - sim_max)
    pos_sum  = (exp_sim * pos_mask.float()).sum(dim=1).clamp(min=1e-8)
    all_sum  = (exp_sim * (~eye).float()).sum(dim=1).clamp(min=1e-8)
    loss     = -torch.log(pos_sum / all_sum)

    has_pos = pos_mask.any(dim=1)
    return loss[has_pos].mean() if has_pos.any() else (
        (1.0 - gs_semantic.norm(dim=-1).clamp(max=1.0)).mean()
    )


def compute_semantic_sparsity_loss(
    Vth_sem: torch.Tensor,
    eps: float = 1e-3,
    margin: float = 0.3,
) -> torch.Tensor:
    """
    Sparsity-driving loss that encourages Vth_sem to grow above *margin*.

    Uses a hinge + quadratic composite that has non-zero gradient at Vth_sem=0:

        loss = relu(margin - Vth_sem)^2

    This pushes Vth_sem toward `margin` (default 0.3) and beyond.
    Once Vth_sem > margin, the loss is zero and the threshold is free to grow
    driven by the co-motion contrastive signal.

    Unlike the original 1/(|Vth|+eps) formulation, gradient is non-zero
    everywhere below the margin (including at Vth_sem = 0).
    """
    return torch.relu(margin - Vth_sem).pow(2)


def compute_dino_distill_loss(
    gs_semantic: torch.Tensor,       # [N, D]  Gaussian semantic features
    dino_feats: torch.Tensor,        # [N, D_dino]  projected DINO features
    projector: nn.Module,            # linear D_dino → D projector
) -> torch.Tensor:
    """
    Optional DINO distillation loss: align Gaussian semantic features with
    a pre-computed DINO feature map (projected to D dimensions).

    Usage
    -----
    Train a lightweight nn.Linear(D_dino, D) projector alongside the semantic
    features.  The distillation provides a stable initialisation signal during
    the cold-start phase before the co-motion loss takes over.

    Parameters
    ----------
    gs_semantic : [N, D]       optimisable Gaussian semantics
    dino_feats  : [N, D_dino]  DINO features sampled at each Gaussian's 2-D
                               projection (computed offline, no_grad)
    projector   : nn.Module    learned linear projection D_dino → D

    Returns
    -------
    Cosine similarity loss (1 - cos_sim), scalar.
    """
    target = F.normalize(projector(dino_feats.detach()), dim=-1)   # [N, D]
    pred   = F.normalize(gs_semantic, dim=-1)                       # [N, D]
    return (1.0 - (pred * target).sum(-1)).mean()
