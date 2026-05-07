
"""Tests for GateBase interface and GateResult."""
import pytest
from dataclasses import FrozenInstanceError


class TestGateResult:
    def test_creation_with_required_fields(self):
        from src.gates.base import GateResult

        r = GateResult(passed=True, confidence=0.85, method="crossencoder", raw_scores={"relevance": 0.85})
        assert r.passed is True
        assert r.confidence == 0.85
        assert r.method == "crossencoder"
        assert r.raw_scores["relevance"] == 0.85

    def test_passed_must_be_bool(self):
        from src.gates.base import GateResult

        r = GateResult(passed=False, confidence=0.1, method="test", raw_scores={})
        assert isinstance(r.passed, bool)

    def test_confidence_clamped_to_01(self):
        from src.gates.base import GateResult

        r = GateResult(passed=True, confidence=1.5, method="test", raw_scores={})
        assert r.confidence == 1.0

        r2 = GateResult(passed=True, confidence=-0.5, method="test", raw_scores={})
        assert r2.confidence == 0.0

    def test_default_raw_scores(self):
        from src.gates.base import GateResult

        r = GateResult(passed=True, confidence=0.5, method="test")
        assert r.raw_scores == {}


class TestGateBase:
    def test_cannot_instantiate_directly(self):
        from src.gates.base import GateBase

        with pytest.raises(TypeError):
            GateBase()

    def test_subclass_must_implement_check(self):
        from src.gates.base import GateBase

        class IncompleteGate(GateBase):
            pass

        with pytest.raises(TypeError):
            IncompleteGate()

    def test_subclass_with_check_works(self):
        from src.gates.base import GateBase, GateResult

        class DummyGate(GateBase):
            def check(self, question: str, context: str) -> GateResult:
                return GateResult(passed=True, confidence=1.0, method="dummy")

        gate = DummyGate()
        result = gate.check("What is X?", "X is Y")
        assert result.passed is True
        assert result.method == "dummy"

    def test_check_batch_returns_list(self):
        from src.gates.base import GateBase, GateResult

        class DummyGate(GateBase):
            def check(self, question: str, context: str) -> GateResult:
                return GateResult(passed=True, confidence=0.9, method="dummy")

        gate = DummyGate()
        results = gate.check_batch("What is X?", ["ctx1", "ctx2", "ctx3"])
        assert len(results) == 3
        assert all(r.passed for _, r in results)

    def test_check_batch_sorted_by_confidence(self):
        from src.gates.base import GateBase, GateResult

        class DummyGate(GateBase):
            def __init__(self):
                self._call = 0

            def check(self, question: str, context: str) -> GateResult:
                self._call += 1
                return GateResult(
                    passed=True,
                    confidence=self._call / 10.0,
                    method="dummy",
                    raw_scores={"context": context},
                )

        gate = DummyGate()
        results = gate.check_batch("q?", ["a", "b", "c"])
        assert results[0][1].confidence >= results[1][1].confidence >= results[2][1].confidence

    def test_check_batch_returns_tuples_with_index(self):
        from src.gates.base import GateBase, GateResult

        class DummyGate(GateBase):
            def check(self, question: str, context: str) -> GateResult:
                return GateResult(passed=True, confidence=0.5, method="dummy", raw_scores={"ctx": context})

        gate = DummyGate()
        results = gate.check_batch("q?", ["ctx_a", "ctx_b"])
        assert isinstance(results[0], tuple)
        assert results[0][0] == 0
        assert results[1][0] == 1
