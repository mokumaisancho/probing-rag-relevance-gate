"""Base interface for RAG quality gates."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class GateResult:
    """Result from a quality gate check."""

    passed: bool
    confidence: float
    method: str
    raw_scores: dict = field(default_factory=dict)

    def __post_init__(self):
        self.confidence = max(0.0, min(1.0, self.confidence))


class GateBase(ABC):
    """Abstract base class for RAG quality gates."""

    @abstractmethod
    def check(self, question: str, context: str) -> GateResult:
        """Check if context is relevant for answering the question."""

    def check_batch(self, question: str, contexts: list[str]) -> list[tuple[int, GateResult]]:
        """Check multiple contexts, return sorted by confidence descending."""
        results = []
        for i, ctx in enumerate(contexts):
            result = self.check(question, ctx)
            results.append((i, result))
        results.sort(key=lambda x: x[1].confidence, reverse=True)
        return results
