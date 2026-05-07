"""Ensemble gate — combines multiple gate signals."""
from __future__ import annotations

from .base import GateBase, GateResult


class EnsembleGate(GateBase):
    """Combine multiple gates via majority vote or weighted scoring."""

    def __init__(
        self,
        gates: list[GateBase],
        strategy: str = "majority",
        weights: list[float] | None = None,
        threshold: float = 0.5,
    ):
        self._gates = gates
        self._strategy = strategy
        self._threshold = threshold

        if strategy == "weighted" and weights is not None:
            if len(weights) != len(gates):
                raise ValueError(
                    f"weights length ({len(weights)}) must match gates ({len(gates)})"
                )
            total = sum(weights)
            self._weights = [w / total for w in weights]
        else:
            self._weights = [1.0 / len(gates)] * len(gates)

    def check(self, question: str, context: str) -> GateResult:
        sub_results = [g.check(question, context) for g in self._gates]

        if self._strategy == "majority":
            votes_for = sum(1 for r in sub_results if r.passed)
            passed = votes_for > len(sub_results) / 2
            confidence = votes_for / len(sub_results)
        elif self._strategy == "weighted":
            confidence = sum(
                w * r.confidence for w, r in zip(self._weights, sub_results)
            )
            passed = confidence >= self._threshold
        else:
            raise ValueError(f"Unknown strategy: {self._strategy}")

        return GateResult(
            passed=passed,
            confidence=confidence,
            method="ensemble",
            raw_scores={"sub_results": sub_results},
        )
