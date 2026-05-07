"""CascadeGate — 2-stage relevance filtering for high recall + precision.

Stage 1: Primary gate (DirectionalGate) at permissive threshold — maximizes recall.
Stage 2: Secondary gate (e.g., JSDEntropyGate) runs ONLY on Stage 1 passes — filters
         false positives to recover precision.

Reference: Two-Gate Adaptive Context Selection (Tripathi & Adil, TechRxiv 2025).

Typical configuration:
    primary = DirectionalGate(model, tokenizer, threshold=0.20)   # 95% recall
    secondary = JSDEntropyGate(llm)                                # precision filter
    cascade = CascadeGate(primary, secondary, secondary_threshold=0.5)
"""
from __future__ import annotations

from .base import GateBase, GateResult


class CascadeGate(GateBase):
    """Two-stage cascade: primary for recall, secondary for precision.

    Args:
        primary: First-stage gate (e.g., DirectionalGate at low threshold).
        secondary: Second-stage gate (e.g., JSDEntropyGate) for false positive removal.
        secondary_threshold: Confidence threshold for the secondary gate.
            A result from secondary is accepted only if confidence >= this value.
            Default 0.5.
    """

    def __init__(
        self,
        primary: GateBase,
        secondary: GateBase,
        secondary_threshold: float = 0.5,
    ) -> None:
        self._primary = primary
        self._secondary = secondary
        self._secondary_threshold = secondary_threshold

    def check(self, question: str, context: str) -> GateResult:
        # Stage 1: Primary gate
        primary_result = self._primary.check(question, context)

        if not primary_result.passed:
            return GateResult(
                passed=False,
                confidence=primary_result.confidence,
                method="cascade_gate",
                raw_scores={
                    "stage": "primary_reject",
                    "primary_result": primary_result,
                    "primary_confidence": primary_result.confidence,
                },
            )

        # Stage 2: Secondary gate (only runs if primary passed)
        secondary_result = self._secondary.check(question, context)

        passed = (
            secondary_result.passed
            and secondary_result.confidence >= self._secondary_threshold
        )

        stage = "cascade_accept" if passed else "cascade_reject"

        return GateResult(
            passed=passed,
            confidence=secondary_result.confidence,
            method="cascade_gate",
            raw_scores={
                "stage": stage,
                "primary_result": primary_result,
                "secondary_result": secondary_result,
                "primary_confidence": primary_result.confidence,
                "secondary_confidence": secondary_result.confidence,
            },
        )
