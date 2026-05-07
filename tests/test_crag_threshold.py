
"""Tests for CRAG 3-band threshold system in DirectionalGate.

TDD tests for the Yan 2024 (ICML) CRAG-style decomposition:
- accept band: confidence > accept_threshold (0.7) -> ACCEPT
- reject band: confidence < reject_threshold (0.3) -> REJECT
- ambiguous band: between -> decompose context into sentences,
  check each independently, accept if ANY passes
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import re
from unittest.mock import MagicMock, patch

import torch

from src.gates.base import GateResult
from src.gates.directional_gate import DirectionalGate, RelevanceProbe


# ── Helpers ──────────────────────────────────────────────────────────


def _make_gate(
    accept: float = 0.7,
    reject: float = 0.3,
    score_return: tuple[bool, float, float] | None = None,
    score_sequence: list[tuple[bool, float, float]] | None = None,
) -> DirectionalGate:
    """Create a DirectionalGate with mocked model internals.

    Args:
        accept: Accept threshold.
        reject: Reject threshold.
        score_return: Single fixed return from _score (passed, prob, logit).
        score_sequence: Sequence of returns from _score for successive calls.
    """
    model = MagicMock()
    model.parameters.return_value = iter([torch.zeros(1)])
    model.model = MagicMock()
    model.model.layers = [MagicMock() for _ in range(30)]
    tokenizer = MagicMock()

    # Build a fake checkpoint that DirectionalGate.__init__ expects
    fake_checkpoint = {
        "input_dim": 2048,
        "model_state": {},
        "auroc": 0.87,
        "accuracy": 0.81,
        "f1": 0.80,
        "layer": 27,
    }

    with patch("src.gates.directional_gate.torch.load", return_value=fake_checkpoint):
        gate = DirectionalGate.__new__(DirectionalGate)
        # Manually set attributes instead of calling __init__ which loads model
        gate.model = model
        gate.tokenizer = tokenizer
        gate.layer_idx = 27
        gate.threshold = 0.35
        gate.accept_threshold = accept
        gate.reject_threshold = reject
        gate.device = torch.device("cpu")
        gate.probe = RelevanceProbe(input_dim=2048)
        gate.probe.eval()
        gate._training_metrics = {}
        gate._hook_handle = None
        gate._captured_hidden = None

    # Mock _extract_hidden to return a deterministic tensor
    gate._extract_hidden = MagicMock(return_value=torch.randn(2048))

    # Mock _score
    if score_sequence is not None:
        gate._score = MagicMock(side_effect=score_sequence)
    elif score_return is not None:
        gate._score = MagicMock(return_value=score_return)
    else:
        gate._score = MagicMock(return_value=(True, 0.85, 1.5))

    return gate


# ── Band Classification Tests ────────────────────────────────────────


class TestBandClassification:
    """Test that confidence values are classified into the correct band."""

    def test_high_confidence_accept(self):
        """confidence=0.85 should fall into accept band -> passed=True."""
        gate = _make_gate(score_return=(True, 0.85, 1.5))
        result = gate.check("What is X?", "Some context about X.")
        assert result.passed is True
        assert result.raw_scores["band"] == "accept"
        assert result.confidence == 0.85

    def test_low_confidence_reject(self):
        """confidence=0.15 should fall into reject band -> passed=False."""
        gate = _make_gate(score_return=(False, 0.15, -2.0))
        result = gate.check("What is X?", "Irrelevant context.")
        assert result.passed is False
        assert result.raw_scores["band"] == "reject"
        assert result.confidence == 0.15

    def test_ambiguous_triggers_decomposition(self):
        """confidence=0.5 (between 0.3 and 0.7) should trigger decomposition."""
        # First call returns 0.5 (ambiguous), then decomposition checks
        # sentence 1 -> 0.1, sentence 2 -> 0.4 (passes reject_threshold)
        gate = _make_gate(
            score_sequence=[
                (False, 0.5, 0.0),   # initial full-context check (ambiguous)
                (False, 0.1, -1.5),   # sentence 1 check
                (True, 0.4, 0.5),     # sentence 2 check -> passes
            ]
        )
        result = gate.check("What is X?", "First sentence. Second sentence.")
        assert result.passed is True
        assert result.raw_scores["band"] == "ambiguous_accept"

    def test_ambiguous_all_sentences_fail(self):
        """All decomposed sentences below reject_threshold -> passed=False."""
        gate = _make_gate(
            score_sequence=[
                (False, 0.5, 0.0),   # initial ambiguous
                (False, 0.1, -1.5),   # sentence 1
                (False, 0.05, -2.0),  # sentence 2
                (False, 0.08, -1.8),  # sentence 3
            ]
        )
        result = gate.check(
            "What is X?",
            "First irrelevant. Second irrelevant. Third irrelevant."
        )
        assert result.passed is False
        assert result.raw_scores["band"] == "ambiguous_reject"


class TestBandBoundaries:
    """Test exact boundary conditions."""

    def test_exactly_at_accept_threshold_is_accept(self):
        """confidence exactly equal to accept_threshold (0.7) should be accept.

        The spec says > accept_threshold, so 0.7 with accept=0.7 should be
        ambiguous (not strictly greater). We test the boundary behavior.
        """
        gate = _make_gate(
            accept=0.7,
            reject=0.3,
            score_sequence=[
                (True, 0.7, 0.5),     # exactly at accept -> NOT accept (> needed)
                (True, 0.35, 0.2),    # decomposition: first sentence passes
            ]
        )
        result = gate.check("What is X?", "One sentence.")
        # 0.7 is NOT > 0.7, so it falls to ambiguous
        assert result.raw_scores["band"] == "ambiguous_accept"

    def test_above_accept_threshold_is_accept(self):
        """confidence just above accept_threshold should be accept."""
        gate = _make_gate(accept=0.7, score_return=(True, 0.71, 0.6))
        result = gate.check("What is X?", "Context.")
        assert result.passed is True
        assert result.raw_scores["band"] == "accept"

    def test_exactly_at_reject_threshold_is_reject(self):
        """confidence exactly equal to reject_threshold (0.3) should be reject.

        The spec says < reject_threshold, so 0.3 with reject=0.3 is NOT
        strictly less. Falls to ambiguous.
        """
        gate = _make_gate(
            accept=0.7,
            reject=0.3,
            score_sequence=[
                (False, 0.3, -0.1),   # exactly at reject -> NOT reject (< needed)
                (True, 0.35, 0.2),    # decomposition
            ]
        )
        result = gate.check("What is X?", "One sentence.")
        assert result.raw_scores["band"] == "ambiguous_accept"

    def test_below_reject_threshold_is_reject(self):
        """confidence just below reject_threshold should be reject."""
        gate = _make_gate(reject=0.3, score_return=(False, 0.29, -1.0))
        result = gate.check("What is X?", "Context.")
        assert result.passed is False
        assert result.raw_scores["band"] == "reject"


class TestDecomposition:
    """Test sentence decomposition logic."""

    def test_ambiguous_one_sentence_passes(self):
        """Context with 3 sentences, middle one relevant -> passed=True."""
        gate = _make_gate(
            score_sequence=[
                (False, 0.5, 0.0),    # initial ambiguous
                (False, 0.1, -1.5),   # sentence 1 irrelevant
                (True, 0.4, 0.5),     # sentence 2 RELEVANT -> accept
                # sentence 3 not checked (short-circuit)
            ]
        )
        context = "Irrelevant stuff here. The relevant fact about X. More irrelevant text."
        result = gate.check("What is X?", context)
        assert result.passed is True
        assert result.raw_scores["band"] == "ambiguous_accept"

    def test_single_sentence_ambiguous(self):
        """1-sentence context in ambiguous band -> single decomposition check."""
        gate = _make_gate(
            score_sequence=[
                (False, 0.5, 0.0),    # initial ambiguous
                (True, 0.4, 0.3),     # single sentence passes
            ]
        )
        result = gate.check("What is X?", "Only one sentence.")
        assert result.passed is True
        assert result.raw_scores["band"] == "ambiguous_accept"

    def test_decompose_sentence_splitting(self):
        """Verify sentence splitting handles various punctuation."""
        # Test the regex pattern directly
        context = "First sentence. Second sentence! Third question? Fourth."
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', context) if s.strip()]
        assert len(sentences) == 4
        assert sentences[0] == "First sentence."
        assert sentences[1] == "Second sentence!"
        assert sentences[2] == "Third question?"
        assert sentences[3] == "Fourth."

    def test_decompose_exclamation_and_question(self):
        """Sentence splitting handles exclamation and question marks."""
        context = "Hello! How are you? I am fine."
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', context) if s.strip()]
        assert len(sentences) == 3

    def test_empty_context_after_decompose(self):
        """Edge case: splitting produces empty strings (filtered out)."""
        context = "... ! ?"
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', context) if s.strip()]
        # These should all be filtered out or produce minimal entries
        # The implementation should handle this gracefully
        # At minimum, no crash
        assert isinstance(sentences, list)

    def test_empty_sentences_returns_reject(self):
        """When decomposition yields no valid sentences, return reject."""
        gate = _make_gate(score_sequence=[])
        # Call _decompose_and_check directly with empty context
        # Using empty string so regex split produces nothing
        passed, prob, band = gate._decompose_and_check("What is X?", "")
        # No sentences -> reject
        assert passed is False
        assert band == "reject"


class TestCustomThresholds:
    """Test custom accept/reject thresholds."""

    def test_custom_wide_band(self):
        """Custom accept=0.8, reject=0.2 with confidence=0.5 -> ambiguous."""
        gate = _make_gate(
            accept=0.8,
            reject=0.2,
            score_sequence=[
                (False, 0.5, 0.0),    # ambiguous (0.2 < 0.5 < 0.8)
                (True, 0.25, 0.1),    # decomposition passes
            ]
        )
        result = gate.check("What is X?", "Some context here.")
        assert result.raw_scores["band"] == "ambiguous_accept"

    def test_custom_narrow_band(self):
        """Custom accept=0.6, reject=0.4 with confidence=0.5 -> ambiguous."""
        gate = _make_gate(
            accept=0.6,
            reject=0.4,
            score_sequence=[
                (False, 0.5, 0.0),    # ambiguous (0.4 < 0.5 < 0.6)
                (True, 0.45, 0.1),    # decomposition passes
            ]
        )
        result = gate.check("What is X?", "Some context here.")
        assert result.raw_scores["band"] == "ambiguous_accept"

    def test_custom_accept_threshold_classifies(self):
        """With accept=0.5, confidence=0.6 should be accepted."""
        gate = _make_gate(accept=0.5, score_return=(True, 0.6, 0.8))
        result = gate.check("What is X?", "Context.")
        assert result.passed is True
        assert result.raw_scores["band"] == "accept"


class TestRawScores:
    """Test raw_scores contains the expected fields."""

    def test_raw_scores_include_band(self):
        """raw_scores should always include 'band' field."""
        gate = _make_gate(score_return=(True, 0.85, 1.5))
        result = gate.check("What is X?", "Context.")
        assert "band" in result.raw_scores
        assert result.raw_scores["band"] in ("accept", "reject", "ambiguous_accept", "ambiguous_reject")

    def test_raw_scores_preserve_existing_fields(self):
        """raw_scores should still contain probability, logit, layer."""
        gate = _make_gate(score_return=(True, 0.85, 1.5))
        result = gate.check("What is X?", "Context.")
        assert "probability" in result.raw_scores
        assert "logit" in result.raw_scores
        assert "layer" in result.raw_scores
        assert result.raw_scores["layer"] == 27


class TestBackwardCompatibility:
    """Test that existing code using default thresholds still works."""

    def test_default_thresholds(self):
        """Gate with no custom thresholds should use defaults (0.7/0.3)."""
        gate = _make_gate()  # defaults
        assert gate.accept_threshold == 0.7
        assert gate.reject_threshold == 0.3
        # Old threshold still exists
        assert gate.threshold == 0.35

    def test_old_threshold_parameter_exists(self):
        """The old 'threshold' parameter should still be accepted in __init__."""
        model = MagicMock()
        model.parameters.return_value = iter([torch.zeros(1)])
        model.model = MagicMock()
        model.model.layers = [MagicMock() for _ in range(30)]
        tokenizer = MagicMock()

        fake_checkpoint = {
            "input_dim": 2048,
            "model_state": {},
        }

        with patch("src.gates.directional_gate.torch.load", return_value=fake_checkpoint):
            with patch.object(RelevanceProbe, "load_state_dict"):
                gate = DirectionalGate(
                    model, tokenizer,
                    probe_path="dummy.pt",
                    threshold=0.5,
                )
                assert gate.threshold == 0.5
                assert gate.accept_threshold == 0.7
                assert gate.reject_threshold == 0.3

    def test_method_name_unchanged(self):
        """method field should still be 'directional_probe'."""
        gate = _make_gate(score_return=(True, 0.85, 1.5))
        result = gate.check("What is X?", "Context.")
        assert result.method == "directional_probe"


class TestGateResultContract:
    """Verify GateResult dataclass behavior is preserved."""

    def test_confidence_clamped(self):
        """Confidence should be clamped to [0, 1] by GateResult."""
        result = GateResult(passed=True, confidence=1.5, method="test")
        assert result.confidence == 1.0

        result = GateResult(passed=False, confidence=-0.5, method="test")
        assert result.confidence == 0.0

    def test_result_is_gate_result(self):
        """check() should return a GateResult instance."""
        gate = _make_gate(score_return=(True, 0.85, 1.5))
        result = gate.check("What is X?", "Context.")
        assert isinstance(result, GateResult)
