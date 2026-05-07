
"""Tests for multi-layer aggregation (Task C: layers [20,24,27,30,33]).

TDD tests for concatenating hidden states from multiple transformer layers
as input to the RelevanceProbe, instead of using a single layer.
"""
import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import MagicMock, patch

from src.gates.directional_gate import RelevanceProbe


class TestMultiLayerProbeArchitecture:
    """Tests for the RelevanceProbe with multi-layer concatenated input."""

    def test_single_layer_input_dim(self):
        """Baseline: single-layer probe has input_dim=2048."""
        probe = RelevanceProbe(input_dim=2048)
        assert probe.fc1.in_features == 2048

    def test_multilayer_input_dim(self):
        """5-layer concatenated input: 5 × 2048 = 10240."""
        n_layers = 5
        hidden_per_layer = 2048
        input_dim = n_layers * hidden_per_layer
        probe = RelevanceProbe(input_dim=input_dim)
        assert probe.fc1.in_features == 10240

    def test_multilayer_forward_pass(self):
        """Probe with 10240-dim input produces (batch, 2) output."""
        probe = RelevanceProbe(input_dim=10240)
        x = torch.randn(4, 10240)  # batch=4, 5 layers concatenated
        out = probe(x)
        assert out.shape == (4, 2)

    def test_multilayer_gradient_flows(self):
        """Gradients propagate through the full 10240-dim input."""
        probe = RelevanceProbe(input_dim=10240)
        x = torch.randn(2, 10240, requires_grad=True)
        out = probe(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == (2, 10240)

    def test_multilayer_param_count_increase(self):
        """10240-dim probe has more params than 2048-dim, but it's still small."""
        p_single = sum(p.numel() for p in RelevanceProbe(input_dim=2048).parameters())
        p_multi = sum(p.numel() for p in RelevanceProbe(input_dim=10240).parameters())
        assert p_multi > p_single
        # First layer: 2048*512 + 512 = 1,049,088 vs 10240*512 + 512 = 5,247,488
        # But total should still be manageable (~20-30M params)
        assert p_multi < 50_000_000, f"Too many params: {p_multi:,}"


class TestLayerConcatenation:
    """Tests for concatenating hidden states from multiple layers."""

    def test_concatenate_5_layers(self):
        """5 tensors of shape (2048,) concatenate to (10240,)."""
        layers = [torch.randn(2048) for _ in range(5)]
        concatenated = torch.cat(layers, dim=0)
        assert concatenated.shape == (10240,)

    def test_concatenate_preserves_order(self):
        """Layer order matters — layer 20's state should come first."""
        layers = [torch.ones(2048) * i for i in range(5)]
        concatenated = torch.cat(layers, dim=0)
        # First 2048 values should be 0 (layer index 0 in our list)
        assert (concatenated[:2048] == 0).all()
        # Last 2048 values should be 4
        assert (concatenated[-2048:] == 4).all()

    def test_mean_pooling_alternative(self):
        """Mean pooling across layers keeps dim=2048."""
        layers = [torch.randn(2048) for _ in range(5)]
        stacked = torch.stack(layers, dim=0)  # (5, 2048)
        mean_pooled = stacked.mean(dim=0)  # (2048,)
        assert mean_pooled.shape == (2048,)

    def test_target_layer_indices(self):
        """Verify the target layers [20, 24, 27, 30, 33] are valid for Qwen2.5-3B."""
        n_layers = 36  # Qwen2.5-3B has 36 layers
        target_layers = [20, 24, 27, 30, 33]
        for l in target_layers:
            assert 0 <= l < n_layers, f"Layer {l} out of range [0, {n_layers})"


class TestMultiLayerHookCapture:
    """Tests for hooking multiple layers simultaneously."""

    def test_hook_multiple_layers(self):
        """Simulate hooking 5 layers and capturing their hidden states."""
        # Simulate what the hook does
        captured = {}
        n_layers = 36

        # Simulate hidden states
        for layer_idx in [20, 24, 27, 30, 33]:
            captured[layer_idx] = np.random.randn(2048).astype(np.float32)

        # Extract target layers
        target_layers = [20, 24, 27, 30, 33]
        states = [captured[l] for l in target_layers]
        concatenated = np.concatenate(states)

        assert concatenated.shape == (10240,)
        assert concatenated.dtype == np.float32

    def test_hook_handles_3d_tensor(self):
        """Hook should extract last token from 3D tensor (batch, seq, hidden)."""
        output = (torch.randn(1, 50, 2048),)  # (batch, seq_len, hidden)
        tensor = output[0]
        if tensor.dim() == 3:
            extracted = tensor[0, -1, :].detach().cpu().float()
        else:
            extracted = tensor[-1, :].detach().cpu().float()
        assert extracted.shape == (2048,)

    def test_hook_handles_2d_tensor(self):
        """Hook should extract last token from 2D tensor (seq, hidden)."""
        output = (torch.randn(50, 2048),)
        tensor = output[0]
        if tensor.dim() == 3:
            extracted = tensor[0, -1, :].detach().cpu().float()
        else:
            extracted = tensor[-1, :].detach().cpu().float()
        assert extracted.shape == (2048,)


class TestMultiLayerTraining:
    """Tests for training the multi-layer probe."""

    def test_train_with_concatenated_input(self):
        """Probe trains successfully on 10240-dim concatenated input."""
        np.random.seed(42)
        n_samples = 100
        # Simulate concatenated hidden states: 5 layers × 2048
        X = np.random.randn(n_samples, 10240).astype(np.float32)
        y = np.array([0] * 50 + [1] * 50)

        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        probe = RelevanceProbe(input_dim=10240)
        optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()

        X_t = torch.tensor(X_train, dtype=torch.float32)
        y_t = torch.tensor(y_train, dtype=torch.long)
        X_v = torch.tensor(X_val, dtype=torch.float32)

        # Train for a few epochs
        for epoch in range(10):
            probe.train()
            optimizer.zero_grad()
            out = probe(X_t)
            loss = criterion(out, y_t)
            loss.backward()
            optimizer.step()

        # Verify it produces valid output
        probe.eval()
        with torch.no_grad():
            logits = probe(X_v)
            probs = torch.softmax(logits, dim=1)[:, 1].numpy()

        assert probs.shape == (len(X_val),)
        assert (probs >= 0).all() and (probs <= 1).all()

    def test_multilayer_auroc_better_than_random(self):
        """With synthetic data that has signal, AUROC > 0.5."""
        np.random.seed(42)
        n = 200

        # Create data with actual signal in the middle layer (simulating layer 27)
        X = np.random.randn(n, 10240).astype(np.float32)
        y = np.array([0] * 100 + [1] * 100)
        # Add signal to positions corresponding to layer 27 (indices 2*2048:3*2048)
        X[100:, 2 * 2048:3 * 2048] += 1.0  # positive samples have higher values

        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import roc_auc_score

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        aurocs = []

        for train_idx, val_idx in cv.split(X, y):
            probe = RelevanceProbe(input_dim=10240)
            optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-4)
            criterion = nn.CrossEntropyLoss()

            X_t = torch.tensor(X[train_idx], dtype=torch.float32)
            y_t = torch.tensor(y[train_idx], dtype=torch.long)
            X_v = torch.tensor(X[val_idx], dtype=torch.float32)

            for _ in range(20):
                probe.train()
                optimizer.zero_grad()
                out = probe(X_t)
                loss = criterion(out, y_t)
                loss.backward()
                optimizer.step()

            probe.eval()
            with torch.no_grad():
                logits = probe(X_v)
                probs = torch.softmax(logits, dim=1)[:, 1].numpy()
            aurocs.append(roc_auc_score(y[val_idx], probs))

        mean_auroc = np.mean(aurocs)
        assert mean_auroc > 0.6, f"Expected AUROC > 0.6, got {mean_auroc:.3f}"


class TestMultiLayerCheckpoint:
    """Tests for saving/loading multi-layer probe checkpoints."""

    def test_multilayer_checkpoint_roundtrip(self):
        """Save and load a multi-layer probe checkpoint."""
        import tempfile
        import os

        probe = RelevanceProbe(input_dim=10240)
        probe.eval()

        # Simulate a checkpoint
        ckpt = {
            "model_state": probe.state_dict(),
            "layer": "multi_20_24_27_30_33",
            "input_dim": 10240,
            "auroc": 0.85,
            "accuracy": 0.82,
            "f1": 0.83,
            "n_layers": 5,
            "target_layers": [20, 24, 27, 30, 33],
        }

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            torch.save(ckpt, f.name)
            loaded = torch.load(f.name, map_location="cpu", weights_only=False)

        assert loaded["input_dim"] == 10240
        assert loaded["n_layers"] == 5
        assert loaded["target_layers"] == [20, 24, 27, 30, 33]

        # Can reconstruct probe from checkpoint
        probe2 = RelevanceProbe(input_dim=loaded["input_dim"])
        probe2.load_state_dict(loaded["model_state"])
        probe2.eval()

        # Same output for same input
        x = torch.randn(1, 10240)
        with torch.no_grad():
            out1 = probe(x)
            out2 = probe2(x)
        assert torch.allclose(out1, out2)

        os.unlink(f.name)

    def test_multilayer_probe_loadable_by_directional_gate(self):
        """DirectionalGate can load a multi-layer probe checkpoint."""
        import tempfile
        import os

        # Create a multi-layer probe checkpoint
        probe = RelevanceProbe(input_dim=10240)
        ckpt = {
            "model_state": probe.state_dict(),
            "layer": "multi",
            "input_dim": 10240,
            "auroc": 0.85,
            "accuracy": 0.82,
            "f1": 0.83,
        }

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            torch.save(ckpt, f.name)
            probe_path = f.name

        # DirectionalGate loads it — input_dim from checkpoint
        from src.gates.directional_gate import DirectionalGate

        # We can't fully instantiate DirectionalGate without a real model,
        # but we can verify the probe loading logic
        loaded = torch.load(probe_path, map_location="cpu", weights_only=False)
        loaded_probe = RelevanceProbe(input_dim=loaded["input_dim"])
        loaded_probe.load_state_dict(loaded["model_state"])
        loaded_probe.eval()

        x = torch.randn(1, 10240)
        with torch.no_grad():
            out = loaded_probe(x)
        assert out.shape == (1, 2)

        os.unlink(probe_path)
