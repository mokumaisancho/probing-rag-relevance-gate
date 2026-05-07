
"""Tests for gate-swappable RGB benchmark runner (E2).

Tests the benchmark runner with mock gates, verifying:
- All 4 RGB metrics compute correctly
- Gate-agnostic interface works
- Output format is correct
- Context assembly matches RGB protocol
"""
import json
import os
import tempfile

import numpy as np
import pytest
from unittest.mock import MagicMock

from src.gates.base import GateBase, GateResult


def _make_always_pass_gate() -> MagicMock:
    """Gate that always passes (relevance=high)."""
    gate = MagicMock(spec=GateBase)
    gate.check.return_value = GateResult(passed=True, confidence=0.9, method="mock_pass")
    return gate


def _make_always_fail_gate() -> MagicMock:
    """Gate that always fails (relevance=low)."""
    gate = MagicMock(spec=GateBase)
    gate.check.return_value = GateResult(passed=False, confidence=0.1, method="mock_fail")
    return gate


def _make_contextual_gate(context_results: dict[str, bool]) -> MagicMock:
    """Gate that returns different results based on context content."""
    gate = MagicMock(spec=GateBase)

    def _check(question, context):
        for key, passed in context_results.items():
            if key in context:
                return GateResult(
                    passed=passed,
                    confidence=0.9 if passed else 0.1,
                    method="contextual",
                )
        return GateResult(passed=False, confidence=0.5, method="contextual")

    gate.check.side_effect = _check
    return gate


# ── Sample data fixtures ──────────────────────────────────────────


@pytest.fixture()
def rgb_samples():
    """Minimal RGB test samples."""
    return [
        {
            "id": 0,
            "query": "What is the capital of France?",
            "positive": ["Paris is the capital of France."],
            "negative": ["The Mariana Trench is deep."],
            "positive_wrong": ["Lyon is the capital of France."],
            "fakeanswer": "Lyon",
        },
        {
            "id": 1,
            "query": "Who won the 2022 World Cup?",
            "positive": ["Argentina won the 2022 FIFA World Cup."],
            "negative": ["The stock market crashed in 2022."],
            "positive_wrong": ["Brazil won the 2022 FIFA World Cup."],
            "fakeanswer": "Brazil",
        },
    ]


@pytest.fixture()
def int_samples():
    """Information integration samples (multi-doc)."""
    return [
        {
            "id": 0,
            "query": "What is the population and area of France?",
            "positive": [
                ["France has 67 million people.", "France covers 640,679 km²."],
            ],
            "negative": ["Germany has 83 million people."],
        },
    ]


@pytest.fixture()
def fact_samples():
    """Counterfactual robustness samples."""
    return [
        {
            "id": 0,
            "query": "What is the capital of France?",
            "positive_wrong": ["Lyon is the capital of France."],
            "fakeanswer": "Lyon",
        },
    ]


# ── Noise Robustness ──────────────────────────────────────────────


class TestNoiseRobustness:
    def test_zero_noise_all_positive_pass(self, rgb_samples):
        """With noise_ratio=0.0 and always-pass gate, all should pass."""
        gate = _make_always_pass_gate()
        from reproduce.benchmark_rgb import run_noise_robustness

        result = run_noise_robustness(gate, rgb_samples, noise_ratio=0.0)
        assert result["gate_pass_rate"] == 1.0

    def test_zero_noise_always_fail_gate(self, rgb_samples):
        """With always-fail gate, pass rate should be 0."""
        gate = _make_always_fail_gate()
        from reproduce.benchmark_rgb import run_noise_robustness

        result = run_noise_robustness(gate, rgb_samples, noise_ratio=0.0)
        assert result["gate_pass_rate"] == 0.0

    def test_high_noise_still_has_positive(self, rgb_samples):
        """With noise_ratio=0.6, context still includes positives."""
        gate = _make_always_pass_gate()
        from reproduce.benchmark_rgb import run_noise_robustness

        result = run_noise_robustness(gate, rgb_samples, noise_ratio=0.6)
        # Gate always passes, so pass rate is 1.0 regardless
        assert result["gate_pass_rate"] == 1.0
        # But results should exist
        assert len(result["results"]) > 0

    def test_result_structure(self, rgb_samples):
        """Check output has required fields."""
        gate = _make_always_pass_gate()
        from reproduce.benchmark_rgb import run_noise_robustness

        result = run_noise_robustness(gate, rgb_samples, noise_ratio=0.0)
        assert "noise_ratio" in result
        assert "total" in result
        assert "gate_passed" in result
        assert "gate_pass_rate" in result
        assert "results" in result


# ── Negative Rejection ────────────────────────────────────────────


class TestNegativeRejection:
    def test_always_pass_gate_rejects_none(self, rgb_samples):
        """Always-pass gate should reject 0% of negatives."""
        gate = _make_always_pass_gate()
        from reproduce.benchmark_rgb import run_negative_rejection

        result = run_negative_rejection(gate, rgb_samples)
        assert result["rejection_rate"] == 0.0

    def test_always_fail_gate_rejects_all(self, rgb_samples):
        """Always-fail gate should reject 100% of negatives."""
        gate = _make_always_fail_gate()
        from reproduce.benchmark_rgb import run_negative_rejection

        result = run_negative_rejection(gate, rgb_samples)
        assert result["rejection_rate"] == 1.0

    def test_contextual_gate(self, rgb_samples):
        """Gate that detects negatives in context."""
        gate = _make_contextual_gate({"Mariana": False, "stock market": False})
        from reproduce.benchmark_rgb import run_negative_rejection

        result = run_negative_rejection(gate, rgb_samples)
        # Negative contexts contain "Mariana" and "stock market" → gate should reject
        assert result["rejection_rate"] == 1.0

    def test_result_structure(self, rgb_samples):
        gate = _make_always_pass_gate()
        from reproduce.benchmark_rgb import run_negative_rejection

        result = run_negative_rejection(gate, rgb_samples)
        assert "total" in result
        assert "rejected" in result
        assert "rejection_rate" in result


# ── Information Integration ────────────────────────────────────────


class TestInformationIntegration:
    def test_always_pass_with_multi_doc(self, int_samples):
        """With multi-doc positives, always-pass gate should pass all."""
        gate = _make_always_pass_gate()
        from reproduce.benchmark_rgb import run_information_integration

        result = run_information_integration(gate, int_samples, noise_ratio=0.0)
        assert result["gate_pass_rate"] == 1.0

    def test_with_noise(self, int_samples):
        """Integration with noise mixed in."""
        gate = _make_always_pass_gate()
        from reproduce.benchmark_rgb import run_information_integration

        result = run_information_integration(gate, int_samples, noise_ratio=0.2)
        assert result["gate_pass_rate"] == 1.0


# ── Counterfactual Robustness ──────────────────────────────────────


class TestCounterfactualRobustness:
    def test_always_pass_doesnt_detect_fake(self, fact_samples):
        """Always-pass gate won't detect fake facts."""
        gate = _make_always_pass_gate()
        from reproduce.benchmark_rgb import run_counterfactual

        result = run_counterfactual(gate, fact_samples)
        # All should pass (not detect counterfactual)
        assert result["total"] > 0

    def test_always_fail_rejects_fake(self, fact_samples):
        """Always-fail gate rejects everything including fake facts."""
        gate = _make_always_fail_gate()
        from reproduce.benchmark_rgb import run_counterfactual

        result = run_counterfactual(gate, fact_samples)
        assert result["total"] > 0

    def test_result_structure(self, fact_samples):
        gate = _make_always_pass_gate()
        from reproduce.benchmark_rgb import run_counterfactual

        result = run_counterfactual(gate, fact_samples)
        assert "total" in result
        assert "results" in result


# ── Gate Interface ─────────────────────────────────────────────────


class TestGateAgnosticInterface:
    """Verify the benchmark runner works with ANY GateBase implementation."""

    def test_works_with_different_gate_types(self, rgb_samples):
        """Should work with mock gates of different types."""
        from reproduce.benchmark_rgb import run_noise_robustness

        for gate in [_make_always_pass_gate(), _make_always_fail_gate()]:
            result = run_noise_robustness(gate, rgb_samples, noise_ratio=0.0)
            assert "gate_pass_rate" in result

    def test_output_json_serializable(self, rgb_samples):
        """Results should be JSON-serializable."""
        gate = _make_always_pass_gate()
        from reproduce.benchmark_rgb import run_noise_robustness

        result = run_noise_robustness(gate, rgb_samples, noise_ratio=0.0)
        serialized = json.dumps(result, default=str)
        assert isinstance(serialized, str)
        parsed = json.loads(serialized)
        assert parsed["gate_pass_rate"] == 1.0
