
"""Tests for 2-stage cascade gate (Strategy 1: high recall + secondary rejection).

Stage 1: DirectionalGate at low threshold (0.20) — high recall, catches 95% relevant
Stage 2: Secondary gate (JSDEntropyGate) runs ONLY on Stage 1 passes — filters false positives
"""
import pytest
from unittest.mock import MagicMock, patch

from src.gates.base import GateBase, GateResult


def _make_gate(passed, confidence, method="mock"):
    gate = MagicMock(spec=GateBase)
    gate.check.return_value = GateResult(
        passed=passed, confidence=confidence, method=method
    )
    return gate


class TestCascadeGateInit:
    def test_requires_two_gates(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(True, 0.9)
        secondary = _make_gate(False, 0.3)
        cg = CascadeGate(primary, secondary)
        assert cg._primary is primary
        assert cg._secondary is secondary

    def test_default_secondary_threshold(self):
        from src.gates.cascade_gate import CascadeGate
        cg = CascadeGate(_make_gate(True, 0.9), _make_gate(False, 0.3))
        assert cg._secondary_threshold == 0.5

    def test_custom_secondary_threshold(self):
        from src.gates.cascade_gate import CascadeGate
        cg = CascadeGate(
            _make_gate(True, 0.9), _make_gate(False, 0.3),
            secondary_threshold=0.6
        )
        assert cg._secondary_threshold == 0.6


class TestCascadeStage1Reject:
    """When Stage 1 rejects, Stage 2 never runs."""

    def test_primary_reject_returns_reject(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(False, 0.1, "probe")
        secondary = _make_gate(True, 0.9, "jsd")
        cg = CascadeGate(primary, secondary)

        result = cg.check("question", "context")
        assert result.passed is False
        assert result.confidence == 0.1
        assert result.raw_scores["stage"] == "primary_reject"

    def test_primary_reject_does_not_call_secondary(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(False, 0.1)
        secondary = _make_gate(True, 0.9)
        cg = CascadeGate(primary, secondary)

        cg.check("question", "context")
        primary.check.assert_called_once()
        secondary.check.assert_not_called()


class TestCascadeStage1PassStage2Pass:
    """Stage 1 passes, Stage 2 also passes — overall PASS."""

    def test_both_pass_returns_pass(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(True, 0.9, "probe")
        secondary = _make_gate(True, 0.8, "jsd")
        cg = CascadeGate(primary, secondary)

        result = cg.check("question", "context")
        assert result.passed is True
        assert result.raw_scores["stage"] == "cascade_accept"

    def test_uses_secondary_confidence(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(True, 0.25, "probe")
        secondary = _make_gate(True, 0.85, "jsd")
        cg = CascadeGate(primary, secondary)

        result = cg.check("question", "context")
        assert result.confidence == 0.85


class TestCascadeStage1PassStage2Reject:
    """Stage 1 passes, Stage 2 rejects — overall REJECT."""

    def test_primary_pass_secondary_reject(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(True, 0.25, "probe")
        secondary = _make_gate(False, 0.2, "jsd")
        cg = CascadeGate(primary, secondary)

        result = cg.check("question", "context")
        assert result.passed is False
        assert result.raw_scores["stage"] == "cascade_reject"

    def test_primary_pass_secondary_low_confidence(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(True, 0.25, "probe")
        # Secondary passes but with confidence below threshold
        secondary = _make_gate(True, 0.4, "jsd")
        cg = CascadeGate(primary, secondary, secondary_threshold=0.5)

        result = cg.check("question", "context")
        # confidence 0.4 < threshold 0.5, so rejected
        assert result.passed is False
        assert result.raw_scores["stage"] == "cascade_reject"


class TestCascadeRawScores:
    def test_raw_scores_contain_both_stages(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(True, 0.25, "probe")
        secondary = _make_gate(True, 0.8, "jsd")
        cg = CascadeGate(primary, secondary)

        result = cg.check("question", "context")
        assert "primary_result" in result.raw_scores
        assert "secondary_result" in result.raw_scores
        assert result.raw_scores["primary_confidence"] == 0.25
        assert result.raw_scores["secondary_confidence"] == 0.8

    def test_primary_reject_has_no_secondary_result(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(False, 0.1, "probe")
        secondary = _make_gate(True, 0.9, "jsd")
        cg = CascadeGate(primary, secondary)

        result = cg.check("question", "context")
        assert "secondary_result" not in result.raw_scores


class TestCascadeMethod:
    def test_method_name(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(True, 0.9)
        secondary = _make_gate(True, 0.8)
        cg = CascadeGate(primary, secondary)

        result = cg.check("question", "context")
        assert result.method == "cascade_gate"


class TestCascadeGateBaseContract:
    def test_inherits_gate_base(self):
        from src.gates.cascade_gate import CascadeGate
        from src.gates.base import GateBase
        primary = _make_gate(True, 0.9)
        secondary = _make_gate(True, 0.8)
        cg = CascadeGate(primary, secondary)
        assert isinstance(cg, GateBase)

    def test_result_is_gate_result(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(True, 0.9)
        secondary = _make_gate(True, 0.8)
        cg = CascadeGate(primary, secondary)

        result = cg.check("q", "ctx")
        assert isinstance(result, GateResult)

    def test_check_batch_delegates(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(True, 0.9)
        secondary = _make_gate(True, 0.8)
        cg = CascadeGate(primary, secondary)

        results = cg.check_batch("q", ["ctx1", "ctx2"])
        assert len(results) == 2
        assert all(isinstance(r[1], GateResult) for r in results)
        # Sorted by confidence descending
        assert results[0][1].confidence >= results[1][1].confidence


class TestCascadeEfficiency:
    """Verify secondary gate only runs when needed."""

    def test_secondary_not_called_on_reject(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(False, 0.1)
        secondary = _make_gate(True, 0.9)
        cg = CascadeGate(primary, secondary)

        cg.check("q", "ctx")
        assert secondary.check.call_count == 0

    def test_secondary_called_on_pass(self):
        from src.gates.cascade_gate import CascadeGate
        primary = _make_gate(True, 0.25)
        secondary = _make_gate(True, 0.8)
        cg = CascadeGate(primary, secondary)

        cg.check("q", "ctx")
        assert secondary.check.call_count == 1

    def test_batch_only_calls_secondary_for_passes(self):
        """In a batch, secondary should only run for contexts that pass Stage 1."""
        from src.gates.cascade_gate import CascadeGate

        primary = MagicMock(spec=GateBase)
        primary.check.side_effect = [
            GateResult(passed=True, confidence=0.25, method="probe"),   # pass -> run secondary
            GateResult(passed=False, confidence=0.1, method="probe"),   # reject -> skip
            GateResult(passed=True, confidence=0.3, method="probe"),    # pass -> run secondary
        ]
        secondary = _make_gate(True, 0.8, "jsd")
        cg = CascadeGate(primary, secondary)

        cg.check_batch("q", ["ctx1", "ctx2", "ctx3"])
        assert secondary.check.call_count == 2  # only for ctx1 and ctx3
