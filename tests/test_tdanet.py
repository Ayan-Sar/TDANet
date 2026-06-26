"""
Unit and integration tests for TDANet components.

Run with:
    pytest tests/ -v

For coverage report:
    pytest tests/ -v --cov=tdanet --cov-report=html
"""
from __future__ import annotations

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small_hsi_batch():
    """Return a small (batch=2, C=30, H=25, W=25) HSI patch tensor."""
    torch.manual_seed(0)
    return torch.randn(2, 30, 25, 25)


@pytest.fixture(scope="module")
def small_labels():
    """Return class labels for the small batch."""
    return torch.tensor([0, 1], dtype=torch.long)


# ---------------------------------------------------------------------------
# PersistenceLandscapeLayer tests
# ---------------------------------------------------------------------------

class TestPersistenceLandscapeLayer:
    """Tests for the PersistenceLandscapeLayer module."""

    def test_import(self):
        from tdanet.landscape import PersistenceLandscapeLayer
        assert PersistenceLandscapeLayer is not None

    def test_empty_diagram(self):
        from tdanet.landscape import PersistenceLandscapeLayer
        layer = PersistenceLandscapeLayer(n_samples=50, n_landscapes=3)
        # Empty diagram -> zero output
        out = layer([torch.zeros(0, 2)])
        assert out.shape == (1, 3 * 50)
        assert torch.all(out == 0)

    def test_single_diagram(self):
        from tdanet.landscape import PersistenceLandscapeLayer
        layer = PersistenceLandscapeLayer(n_samples=100, n_landscapes=5)
        diag = torch.tensor([[0.1, 0.8], [0.2, 0.6], [0.3, 0.5]])
        out = layer([diag])
        assert out.shape == (1, 5 * 100)
        assert not torch.isnan(out).any()

    def test_batch_consistency(self):
        from tdanet.landscape import PersistenceLandscapeLayer
        layer = PersistenceLandscapeLayer(n_samples=50, n_landscapes=3)
        diag1 = torch.tensor([[0.1, 0.9]])
        diag2 = torch.tensor([[0.2, 0.7], [0.4, 0.6]])
        out = layer([diag1, diag2])
        assert out.shape == (2, 3 * 50)


# ---------------------------------------------------------------------------
# SpectralSpatialEncoder tests
# ---------------------------------------------------------------------------

class TestSpectralSpatialEncoder:
    """Tests for the SpectralSpatialEncoder module."""

    def test_output_shape(self, small_hsi_batch):
        from tdanet.encoder import SpectralSpatialEncoder
        enc = SpectralSpatialEncoder(in_channels=30, out_channels=128)
        with torch.no_grad():
            out = enc(small_hsi_batch)
        assert out.shape == (2, 128)

    def test_different_out_channels(self, small_hsi_batch):
        from tdanet.encoder import SpectralSpatialEncoder
        for out_ch in [64, 128, 256]:
            enc = SpectralSpatialEncoder(in_channels=30, out_channels=out_ch)
            with torch.no_grad():
                out = enc(small_hsi_batch)
            assert out.shape == (2, out_ch), f"Failed for out_channels={out_ch}"

    def test_no_nan(self, small_hsi_batch):
        from tdanet.encoder import SpectralSpatialEncoder
        enc = SpectralSpatialEncoder(in_channels=30, out_channels=128)
        with torch.no_grad():
            out = enc(small_hsi_batch)
        assert not torch.isnan(out).any()


# ---------------------------------------------------------------------------
# TopologyAwareFusionModule tests
# ---------------------------------------------------------------------------

class TestFusionModule:
    """Tests for the TopologyAwareFusionModule."""

    def test_output_shape(self):
        from tdanet.fusion import TopologyAwareFusionModule
        fusion = TopologyAwareFusionModule(topo_dim=180, ss_dim=128, fusion_dim=256)
        topo = torch.randn(4, 180)
        ss   = torch.randn(4, 128)
        with torch.no_grad():
            out = fusion(topo, ss)
        # May return tuple (fused, gate) or just fused
        if isinstance(out, tuple):
            fused, gate = out
        else:
            fused = out
        assert fused.shape == (4, 256)

    def test_gate_range(self):
        """Gate values should be in (0, 1) due to Sigmoid."""
        from tdanet.fusion import TopologyAwareFusionModule
        fusion = TopologyAwareFusionModule(topo_dim=180, ss_dim=128, fusion_dim=256)
        topo = torch.randn(4, 180)
        ss   = torch.randn(4, 128)
        with torch.no_grad():
            out = fusion(topo, ss)
        if isinstance(out, tuple):
            _, gate = out
            assert gate.min() >= 0.0 and gate.max() <= 1.0


# ---------------------------------------------------------------------------
# BettiRegularizedLoss tests
# ---------------------------------------------------------------------------

class TestBettiLoss:
    """Tests for the BettiRegularizedLoss module."""

    def test_ce_only(self):
        from tdanet.loss import BettiRegularizedLoss
        criterion = BettiRegularizedLoss(num_classes=4, lambda_betti=0.0)
        logits = torch.randn(8, 4)
        labels = torch.randint(0, 4, (8,))
        total, ce, betti = criterion(logits, labels)
        assert betti.item() == pytest.approx(0.0, abs=1e-6)
        assert total.item() == pytest.approx(ce.item(), abs=1e-6)

    def test_loss_is_positive(self):
        from tdanet.loss import BettiRegularizedLoss
        criterion = BettiRegularizedLoss(num_classes=4, lambda_betti=0.1)
        logits = torch.randn(8, 4)
        labels = torch.randint(0, 4, (8,))
        total, ce, betti = criterion(logits, labels)
        assert total.item() > 0

    def test_backprop(self):
        """Loss must be differentiable (no RuntimeError during backward)."""
        from tdanet.loss import BettiRegularizedLoss
        criterion = BettiRegularizedLoss(num_classes=4, lambda_betti=0.1)
        logits = torch.randn(8, 4, requires_grad=True)
        labels = torch.randint(0, 4, (8,))
        total, ce, betti = criterion(logits, labels)
        try:
            total.backward()
        except Exception as exc:
            pytest.fail(f"Backward failed: {exc}")


# ---------------------------------------------------------------------------
# TDANet integration test
# ---------------------------------------------------------------------------

class TestTDANetIntegration:
    """End-to-end integration tests for TDANet."""

    def test_forward_pass(self, small_hsi_batch, small_labels):
        from tdanet.model import TDANet
        model = TDANet(
            in_channels=30,
            num_classes=2,
            topo_dim=60,      # Smaller for speed in tests
            ss_dim=64,
            fusion_dim=128,
            n_scales=1,       # Single scale for speed
            n_landscapes=2,
            landscape_samples=20,
            lambda_betti=0.1,
        )
        model.eval()
        with torch.no_grad():
            logits = model(small_hsi_batch)
        assert logits.shape == (2, 2)
        assert not torch.isnan(logits).any()

    def test_compute_loss(self, small_hsi_batch, small_labels):
        from tdanet.model import TDANet
        model = TDANet(
            in_channels=30, num_classes=2,
            topo_dim=60, ss_dim=64, fusion_dim=128,
            n_scales=1, n_landscapes=2, landscape_samples=20,
        )
        logits = model(small_hsi_batch)
        total, ce, betti = model.compute_loss(logits, small_labels)
        assert total.item() > 0

    def test_count_parameters(self):
        from tdanet.model import TDANet
        model = TDANet(in_channels=30, num_classes=5)
        n_params = model.count_parameters()
        assert n_params > 0
        print(f"\n  TDANet parameter count: {n_params:,}")

    def test_from_config(self):
        from tdanet.model import TDANet
        config = {
            "in_channels": 30,
            "num_classes": 5,
            "topo_dim": 60,
            "ss_dim": 64,
            "fusion_dim": 128,
            "n_scales": 1,
            "n_landscapes": 2,
            "landscape_samples": 20,
            "lambda_betti": 0.1,
        }
        model = TDANet.from_config(config)
        assert isinstance(model, TDANet)


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------

class TestMetrics:
    """Tests for tdanet.utils.metrics."""

    def setup_method(self):
        np.random.seed(0)
        self.n = 200
        self.n_classes = 4
        self.y_true = np.random.randint(0, self.n_classes, self.n)
        self.y_pred = np.random.randint(0, self.n_classes, self.n)

    def test_oa_range(self):
        from tdanet.utils.metrics import compute_oa
        oa = compute_oa(self.y_true, self.y_pred)
        assert 0.0 <= oa <= 1.0

    def test_aa_range(self):
        from tdanet.utils.metrics import compute_aa
        aa = compute_aa(self.y_true, self.y_pred, self.n_classes)
        assert 0.0 <= aa <= 1.0

    def test_kappa_range(self):
        from tdanet.utils.metrics import compute_kappa
        kappa = compute_kappa(self.y_true, self.y_pred)
        assert -1.0 <= kappa <= 1.0

    def test_perfect_prediction(self):
        from tdanet.utils.metrics import compute_oa, compute_aa, compute_kappa
        assert compute_oa(self.y_true, self.y_true) == pytest.approx(1.0)
        assert compute_aa(self.y_true, self.y_true, self.n_classes) == pytest.approx(1.0)
        assert compute_kappa(self.y_true, self.y_true) == pytest.approx(1.0)

    def test_all_metrics_keys(self):
        from tdanet.utils.metrics import compute_all_metrics
        results = compute_all_metrics(self.y_true, self.y_pred, self.n_classes)
        for key in ("OA", "AA", "Kappa", "per_class_accuracy", "confusion_matrix"):
            assert key in results

    def test_format_results_table(self):
        from tdanet.utils.metrics import compute_all_metrics, format_results_table
        results = compute_all_metrics(self.y_true, self.y_pred, self.n_classes)
        table = format_results_table(results)
        assert "OA" in table
        assert "AA" in table
        assert "Kappa" in table


# ---------------------------------------------------------------------------
# Reproducibility tests
# ---------------------------------------------------------------------------

class TestReproducibility:
    """Tests for tdanet.utils.reproducibility."""

    def test_set_seed(self):
        from tdanet.utils.reproducibility import set_seed
        set_seed(42)
        a = torch.randn(5)
        set_seed(42)
        b = torch.randn(5)
        assert torch.allclose(a, b)

    def test_save_load_config(self, tmp_path):
        from tdanet.utils.reproducibility import save_config, load_config
        config = {"model": {"topo_dim": 180}, "training": {"lr": 1e-3}}
        path = tmp_path / "test_config.yaml"
        save_config(config, path)
        loaded = load_config(path)
        assert loaded["model"]["topo_dim"] == 180
        assert loaded["training"]["lr"] == pytest.approx(1e-3)
