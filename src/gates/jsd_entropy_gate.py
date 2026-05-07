"""JSD-Entropy hybrid gate — combines entropy magnitude with JSD direction."""
from __future__ import annotations

import numpy as np

from ._logit_utils import (
    entropy_from_logits,
    get_raw_logits,
    jensen_shannon_divergence,
    sigmoid,
    softmax_from_logits,
)
from .base import GateBase, GateResult

NOISE_CONTEXT = (
    "The Mariana Trench is the deepest oceanic trench on Earth. It is located "
    "in the western Pacific Ocean, approximately 200 kilometers east of the "
    "Mariana Islands. The trench is about 2,550 kilometers long but has an "
    "average width of only 69 kilometers. The maximum known depth is 10,984 "
    "meters at the Challenger Deep."
)


class JSDEntropyGate(GateBase):
    """Passes if entropy dropped AND context distribution diverged from noise.

    Hybrid gate combining entropy magnitude (how much uncertainty decreased)
    with JSD direction (how much the context shifted the distribution away
    from the noise baseline). Both signals must agree for a pass.
    """

    def __init__(
        self,
        llm,
        noise_context: str = NOISE_CONTEXT,
        entropy_weight: float = 3.0,
        direction_weight: float = 5.0,
        margin: float = 0.5,
    ) -> None:
        self._llm = llm
        self._noise = noise_context
        self._ew = entropy_weight
        self._dw = direction_weight
        self._margin = margin

    def check(self, question: str, context: str) -> GateResult:
        """Check if context is relevant for answering the question."""
        bare = get_raw_logits(self._llm, question)
        ctx = get_raw_logits(self._llm, f"{context}\n\n{question}")
        noise = get_raw_logits(self._llm, f"{self._noise}\n\n{question}")
        return self._evaluate(bare, ctx, noise)

    def check_from_logits(
        self, logits: dict[str, np.ndarray], **kwargs: object
    ) -> GateResult:
        """Evaluate using pre-computed logits (avoids redundant forward passes).

        Args:
            logits: dict with 'bare', 'ctx', 'noise' float32 arrays.

        Returns:
            Same as :meth:`check`.
        """
        return self._evaluate(logits["bare"], logits["ctx"], logits["noise"])

    def _evaluate(
        self, bare: np.ndarray, ctx: np.ndarray, noise: np.ndarray
    ) -> GateResult:
        """Core evaluation logic shared by check and check_from_logits."""
        # Entropy component: how much uncertainty decreased
        h_bare = entropy_from_logits(bare)
        h_ctx = entropy_from_logits(ctx)
        entropy_gap = h_bare - h_ctx  # positive = relevant

        # Direction component: how much context diverged from noise
        p_ctx = softmax_from_logits(ctx)
        p_noise = softmax_from_logits(noise)
        jsd = jensen_shannon_divergence(p_ctx, p_noise)  # high = different = relevant

        # Combined score
        score = sigmoid(entropy_gap * self._ew + jsd * self._dw)
        score = max(0.0, min(1.0, score))
        passed = score > self._margin

        return GateResult(
            passed=passed,
            confidence=score,
            method="jsd_entropy",
            raw_scores={
                "entropy_gap": entropy_gap,
                "jsd": jsd,
                "h_bare": h_bare,
                "h_ctx": h_ctx,
            },
        )
