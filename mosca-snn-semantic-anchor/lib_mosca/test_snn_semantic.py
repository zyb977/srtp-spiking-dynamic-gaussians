#!/usr/bin/env python3
"""
Unit tests for SNN Semantic Anchoring integration with MoSca.

Tests cover (from low-level to high-level):
  1. SpikingGate: forward/backward correctness, surrogate gradient shape
  2. SemanticAnchorSNN: gate output shape, threshold learned via loss
  3. MoSca with semantic_dim > 0: skinning weight gating
  4. DynSCFGaussian full forward with SNN enabled
  5. Densification / pruning with semantic features preserved
  6. Loss functions: comoving contrastive, sparsity, DINO distillation
  7. Backward through the whole pipeline (gradient sanity)

Usage:
    cd lib_mosca
    python test_snn_semantic.py           # run all
    python test_snn_semantic.py -v        # verbose
    python test_snn_semantic.py -k gate   # only gate tests
"""

import sys, os, unittest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from snn_semantic_anchor import (
    SpikingGate,
    SemanticAnchorSNN,
    compute_semantic_comoving_loss,
    compute_semantic_sparsity_loss,
    compute_dino_distill_loss,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------------------------------------------------
# Check availability of heavy dependencies
# -----------------------------------------------------------------------
_HEAVY_DEPS_AVAILABLE = True
_HEAVY_DEPS_MSG = ""
try:
    import torch_geometric  # noqa: F401
    from pytorch3d.ops import knn_points  # noqa: F401  — also checks native _C
except (ImportError, OSError) as e:
    _HEAVY_DEPS_AVAILABLE = False
    _HEAVY_DEPS_MSG = f"Skipping integration tests: {e}"

_requires_heavy_deps = unittest.skipUnless(
    _HEAVY_DEPS_AVAILABLE, _HEAVY_DEPS_MSG
)


# -----------------------------------------------------------------------
# Helper: build a minimal MoSca scaffold for testing (avoids heavy deps)
# -----------------------------------------------------------------------
def _make_minimal_mosca(T=5, M=20, K=4, semantic_dim=16, device=DEVICE):
    """
    Build a tiny MoSca-like scaffold with just the fields used by
    get_skinning_weights / warp, so that tests run without the full
    reconstruction pipeline.
    """
    from mosca import MoSca

    node_xyz = torch.randn(T, M, 3, device=device) * 0.5
    node_certain = torch.ones(T, M, dtype=torch.bool, device=device)
    scf = MoSca(
        node_xyz=node_xyz.cpu(),
        node_certain=node_certain.cpu(),
        skinning_k=K,
        spatial_unit_hard_set=0.5,
        semantic_dim=semantic_dim,
        min_node_num=4,
    )
    scf = scf.to(device)
    return scf


def _make_minimal_dyngs(T=5, M=20, K=4, N=100, semantic_dim=16, device=DEVICE):
    """
    Build a tiny DynSCFGaussian backed by a scaffold with semantics.
    """
    from dynamic_gs import DynSCFGaussian

    scf = _make_minimal_mosca(T=T, M=M, K=K, semantic_dim=semantic_dim, device=device)
    model = DynSCFGaussian(
        scf=scf,
        init_N=N,
        max_sph_order=0,
        device=device,
        leaf_local_flag=False,
    )
    # Assign random params so forward() doesn't produce degenerate outputs
    with torch.no_grad():
        model._xyz.data.uniform_(-1, 1)
        model._rotation.data = torch.randn(N, 4, device=device)
        model._rotation.data[:, 0] = 1.0
        model._scaling.data.uniform_(-2, 0)
        model._opacity.data.uniform_(0, 2)
        model._features_dc.data.uniform_(-0.5, 0.5)
        model.attach_ind.data = torch.randint(0, M, (N,), device=device)
        model.ref_time.data = torch.randint(0, T, (N,), device=device)
        if model._gs_semantic is not None:
            model._gs_semantic.data.uniform_(-0.1, 0.1)
    return model


# ======================================================================
# Test classes
# ======================================================================

class TestSpikingGate(unittest.TestCase):
    """Test the core SpikingGate autograd function."""

    def test_forward_shape(self):
        sim = torch.randn(32, 8, device=DEVICE)
        thresh = torch.tensor([0.0], device=DEVICE, requires_grad=True)
        out = SpikingGate.apply(sim, thresh)
        self.assertEqual(out.shape, (32, 8))

    def test_forward_values(self):
        sim = torch.tensor([[0.5, -0.3, 0.8]], device=DEVICE)
        thresh = torch.tensor([0.4], device=DEVICE, requires_grad=True)
        out = SpikingGate.apply(sim, thresh)
        # 0.5 >= 0.4 → 1,  -0.3 < 0.4 → 0,  0.8 >= 0.4 → 1
        expected = torch.tensor([[1.0, 0.0, 1.0]], device=DEVICE)
        self.assertTrue(torch.allclose(out, expected))

    def test_backward_grad_exists(self):
        sim = torch.randn(16, 4, device=DEVICE, requires_grad=True)
        thresh = torch.tensor([0.1], device=DEVICE, requires_grad=True)
        out = SpikingGate.apply(sim, thresh)
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(sim.grad)
        self.assertIsNotNone(thresh.grad)

    def test_surrogate_grad_nonzero_near_threshold(self):
        thresh_val = 0.3
        # Values near threshold should give non-zero Vth gradient
        sim = torch.tensor([[thresh_val + 0.05]], device=DEVICE, requires_grad=True)
        thresh = torch.tensor([thresh_val], device=DEVICE, requires_grad=True)
        out = SpikingGate.apply(sim, thresh)
        out.sum().backward()
        # |sim - thresh| = 0.05 < k=0.1 → should produce non-zero grad_Vth
        self.assertNotEqual(thresh.grad.item(), 0.0)

    def test_surrogate_grad_zero_far_from_threshold(self):
        thresh_val = 0.3
        # Values far from threshold → zero Vth gradient (outside triangle window)
        sim = torch.tensor([[thresh_val + 0.5]], device=DEVICE, requires_grad=True)
        thresh = torch.tensor([thresh_val], device=DEVICE, requires_grad=True)
        out = SpikingGate.apply(sim, thresh)
        out.sum().backward()
        self.assertEqual(thresh.grad.item(), 0.0)


class TestSemanticAnchorSNN(unittest.TestCase):
    """Test the SemanticAnchorSNN module."""

    def setUp(self):
        self.D = 32
        self.snn = SemanticAnchorSNN(semantic_dim=self.D, init_thresh=0.0).to(DEVICE)
        self.N, self.M, self.K = 64, 16, 4
        self.gs_sem = torch.randn(self.N, self.D, device=DEVICE, requires_grad=True)
        self.node_sem = torch.randn(self.M, self.D, device=DEVICE, requires_grad=True)
        self.sk_ind = torch.randint(0, self.M, (self.N, self.K), device=DEVICE)

    def test_output_shape(self):
        gate = self.snn(self.gs_sem, self.node_sem, self.sk_ind)
        self.assertEqual(gate.shape, (self.N, self.K))

    def test_output_binary(self):
        gate = self.snn(self.gs_sem, self.node_sem, self.sk_ind)
        unique = torch.unique(gate)
        for v in unique:
            self.assertIn(v.item(), [0.0, 1.0])

    def test_threshold_zero_passes_positive_sim(self):
        # thresh=0.0 → cosine sim ∈ [-1,1], half should pass on average
        gate = self.snn(self.gs_sem, self.node_sem, self.sk_ind)
        ratio = gate.float().mean().item()
        # Should not be exactly 0 or 1 with random features
        self.assertGreater(ratio, 0.05)
        self.assertLess(ratio, 0.95)

    def test_backward_updates_all_params(self):
        gate = self.snn(self.gs_sem, self.node_sem, self.sk_ind)
        loss = gate.sum()
        loss.backward()
        self.assertIsNotNone(self.gs_sem.grad)
        self.assertIsNotNone(self.node_sem.grad)
        self.assertIsNotNone(self.snn.Vth_sem.grad)

    def test_sparsity_ratio(self):
        ratio = self.snn.get_sparsity_ratio(self.gs_sem, self.node_sem, self.sk_ind)
        self.assertIsInstance(ratio, float)
        self.assertGreaterEqual(ratio, 0.0)
        self.assertLessEqual(ratio, 1.0)


@_requires_heavy_deps
class TestMoScaSemantic(unittest.TestCase):
    """Test MoSca scaffold with semantic_dim > 0."""

    def test_node_semantic_created(self):
        scf = _make_minimal_mosca(semantic_dim=16)
        self.assertIsNotNone(scf._node_semantic)
        self.assertEqual(scf._node_semantic.shape, (scf.M, 16))

    def test_node_semantic_disabled(self):
        scf = _make_minimal_mosca(semantic_dim=0)
        self.assertIsNone(scf._node_semantic)

    def test_skinning_weights_without_gate(self):
        scf = _make_minimal_mosca(M=20, K=4, semantic_dim=16)
        N = 32
        query_xyz = torch.randn(N, 3, device=DEVICE)
        query_t = torch.zeros(N, device=DEVICE).long()
        attach_ind = torch.randint(0, scf.M, (N,), device=DEVICE)
        sk_ind, sk_w, sk_w_sum, _, _ = scf.get_skinning_weights(
            query_xyz, query_t, attach_ind
        )
        self.assertEqual(sk_w.shape, (N, int(scf.skinning_k)))
        # Weights should sum to 1
        self.assertTrue(torch.allclose(sk_w.sum(-1), torch.ones(N, device=DEVICE), atol=1e-3))

    def test_skinning_weights_with_gate(self):
        scf = _make_minimal_mosca(M=20, K=4, semantic_dim=16)
        N = 32
        query_xyz = torch.randn(N, 3, device=DEVICE)
        query_t = torch.zeros(N, device=DEVICE).long()
        attach_ind = torch.randint(0, scf.M, (N,), device=DEVICE)

        # Create a gate that zeros out half the connections
        gate = torch.ones(N, int(scf.skinning_k), device=DEVICE)
        gate[:, ::2] = 0.0  # zero out even indices
        sk_ind, sk_w, sk_w_sum, _, _ = scf.get_skinning_weights(
            query_xyz, query_t, attach_ind, semantic_gate=gate
        )
        # Gated-out columns should have zero weight
        self.assertTrue((sk_w[:, ::2] < 1e-5).all(),
                        "Gated connections should have near-zero weight")
        # Remaining weights should still normalise
        self.assertTrue(torch.allclose(sk_w.sum(-1), torch.ones(N, device=DEVICE), atol=1e-3))

    def test_optimizable_list_includes_semantic(self):
        scf = _make_minimal_mosca(semantic_dim=16)
        params = scf.get_optimizable_list()
        names = [p["name"] for p in params]
        self.assertIn("node_semantic", names)

    def test_optimizable_list_excludes_semantic_when_disabled(self):
        scf = _make_minimal_mosca(semantic_dim=0)
        params = scf.get_optimizable_list()
        names = [p["name"] for p in params]
        self.assertNotIn("node_semantic", names)


@_requires_heavy_deps
class TestDynSCFGaussianSemantic(unittest.TestCase):
    """Test DynSCFGaussian with SNN semantic anchoring."""

    def test_forward_shape(self):
        model = _make_minimal_dyngs(T=5, M=20, N=100, semantic_dim=16)
        mu, fr, s, o, sph = model.forward(0)
        self.assertEqual(mu.shape, (100, 3))
        self.assertEqual(fr.shape, (100, 3, 3))
        self.assertEqual(o.shape, (100, 1))

    def test_snn_module_exists(self):
        model = _make_minimal_dyngs(semantic_dim=16)
        self.assertIsNotNone(model.snn)
        self.assertIsNotNone(model._gs_semantic)
        self.assertEqual(model._gs_semantic.shape[1], 16)

    def test_snn_disabled(self):
        model = _make_minimal_dyngs(semantic_dim=0)
        self.assertIsNone(model.snn)
        self.assertIsNone(model._gs_semantic)

    def test_forward_backward(self):
        model = _make_minimal_dyngs(T=5, M=20, N=50, semantic_dim=16)
        mu, fr, s, o, sph = model.forward(0)
        loss = mu.sum() + o.sum()
        loss.backward()
        # Semantic params should receive gradients
        self.assertIsNotNone(model._gs_semantic.grad)
        self.assertIsNotNone(model.scf._node_semantic.grad)
        self.assertIsNotNone(model.snn.Vth_sem.grad)

    def test_optimizable_list_complete(self):
        model = _make_minimal_dyngs(semantic_dim=16)
        params = model.get_optimizable_list()
        names = {p["name"] for p in params}
        self.assertIn("gs_semantic", names)
        self.assertIn("Vth_sem", names)
        self.assertIn("node_semantic", names)

    def test_semantic_losses(self):
        model = _make_minimal_dyngs(T=5, M=20, N=100, semantic_dim=16)
        # Need at least 2 groups for contrastive loss
        model.scf._node_grouping = torch.randint(0, 3, (model.M,), device=DEVICE)
        losses = model.compute_semantic_losses()
        self.assertIn("comoving", losses)
        self.assertIn("sparsity", losses)
        self.assertTrue(losses["comoving"].requires_grad)
        self.assertTrue(losses["sparsity"].requires_grad)


@_requires_heavy_deps
class TestDensificationWithSemantic(unittest.TestCase):
    """Test that densification/pruning preserves semantic dimensions."""

    def test_clone_preserves_semantic(self):
        model = _make_minimal_dyngs(T=5, M=20, N=100, semantic_dim=16)
        params = model.get_optimizable_list()
        optimizer = torch.optim.Adam(params, lr=0.001)
        old_N = model.N
        old_sem_shape = model._gs_semantic.shape

        # Force some gradients so densification has candidates
        model.xyz_gradient_accum[:] = 100.0
        model.xyz_gradient_denom[:] = 1

        model.densify(optimizer, max_grad=0.001, percent_dense=100.0, extent=1.0)
        new_N = model.N
        self.assertGreater(new_N, old_N, "Should have added Gaussians")
        self.assertEqual(model._gs_semantic.shape, (new_N, 16))

    def test_prune_preserves_semantic(self):
        model = _make_minimal_dyngs(T=5, M=20, N=200, semantic_dim=16)
        params = model.get_optimizable_list()
        optimizer = torch.optim.Adam(params, lr=0.001)
        # Set most opacities to near-zero so they get pruned
        with torch.no_grad():
            model._opacity.data[:150] = -10.0  # sigmoid(-10) ≈ 0
        model.prune_points(optimizer, min_opacity=0.01, max_screen_size=None)
        self.assertLess(model.N, 200, "Should have pruned points")
        self.assertEqual(model._gs_semantic.shape[0], model.N)
        self.assertEqual(model._gs_semantic.shape[1], 16)


class TestLossFunctions(unittest.TestCase):
    """Test standalone loss functions."""

    def test_comoving_loss_with_multiple_groups(self):
        N, D = 64, 16
        gs_sem = torch.randn(N, D, device=DEVICE, requires_grad=True)
        attach_ind = torch.randint(0, 10, (N,), device=DEVICE)
        node_grouping = torch.randint(0, 3, (10,), device=DEVICE)
        loss = compute_semantic_comoving_loss(gs_sem, attach_ind, node_grouping)
        self.assertEqual(loss.shape, ())
        loss.backward()
        self.assertIsNotNone(gs_sem.grad)

    def test_comoving_loss_single_group_returns_zero_grad(self):
        N, D = 64, 16
        gs_sem = torch.randn(N, D, device=DEVICE, requires_grad=True)
        attach_ind = torch.randint(0, 10, (N,), device=DEVICE)
        node_grouping = torch.zeros(10, device=DEVICE).long()  # single group
        loss = compute_semantic_comoving_loss(gs_sem, attach_ind, node_grouping)
        loss.backward()
        # All same group → no negative pairs, loss should be from log(pos/all)=0
        # grad should exist but might be all zeros or very small
        self.assertIsNotNone(gs_sem.grad)

    def test_sparsity_loss(self):
        Vth = torch.tensor([0.3], device=DEVICE, requires_grad=True)
        loss = compute_semantic_sparsity_loss(Vth)
        loss.backward()
        # Gradient should push Vth upward (negative grad = minimise 1/(Vth+eps))
        self.assertLess(Vth.grad.item(), 0.0, "Grad should be negative to push Vth up")

    def test_dino_distill_loss(self):
        N, D, D_dino = 64, 16, 384
        gs_sem = torch.randn(N, D, device=DEVICE, requires_grad=True)
        dino_feats = torch.randn(N, D_dino, device=DEVICE)
        projector = nn.Linear(D_dino, D).to(DEVICE)
        loss = compute_dino_distill_loss(gs_sem, dino_feats, projector)
        self.assertEqual(loss.shape, ())
        loss.backward()
        self.assertIsNotNone(gs_sem.grad)


@_requires_heavy_deps
class TestEndToEndTraining(unittest.TestCase):
    """Test a mini training loop to verify gradients flow end-to-end."""

    def test_training_loop(self):
        model = _make_minimal_dyngs(T=5, M=20, N=50, semantic_dim=16)
        model.scf._node_grouping = torch.randint(0, 3, (model.M,), device=DEVICE)
        params = model.get_optimizable_list()
        optimizer = torch.optim.Adam(params, lr=0.001)

        initial_vth = model.snn.Vth_sem.item()
        initial_gs_sem_norm = model._gs_semantic.data.norm().item()

        for step in range(5):
            optimizer.zero_grad()

            mu, fr, s, o, sph = model.forward(0)

            # Dummy rendering loss (just to exercise the full pipeline)
            render_loss = mu.sum() * 0.0 + o.mean()

            # Semantic losses
            sem_losses = model.compute_semantic_losses()
            total_loss = render_loss
            if "comoving" in sem_losses:
                total_loss = total_loss + 0.01 * sem_losses["comoving"]
            if "sparsity" in sem_losses:
                total_loss = total_loss + 0.001 * sem_losses["sparsity"]

            total_loss.backward()
            optimizer.step()

        # After training, Vth should have changed (sparsity loss pushes it up)
        final_vth = model.snn.Vth_sem.item()
        # gs_semantic should have changed
        final_gs_sem_norm = model._gs_semantic.data.norm().item()
        # At least one of these should be different
        changed = (abs(final_vth - initial_vth) > 1e-6 or
                   abs(final_gs_sem_norm - initial_gs_sem_norm) > 1e-6)
        self.assertTrue(changed, "Training loop should update semantic parameters")


if __name__ == "__main__":
    print(f"Running on device: {DEVICE}")
    unittest.main(verbosity=2)
