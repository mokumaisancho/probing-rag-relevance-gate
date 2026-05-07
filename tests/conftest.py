"""Shared pytest fixtures for openRAG gate tests.

Provides mock LLM instances that simulate llama_cpp.Llama without loading
a real model.  Each fixture returns a MagicMock wired with deterministic
``_scores`` (raw logits) so that entropy and probe calculations produce
predictable results.
"""
from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Factory function (not a fixture — importable for parametrized / multi-call)
# ---------------------------------------------------------------------------


def make_mock_llm(logit_arrays: list[np.ndarray]) -> MagicMock:
    """Create a mock LLM that returns different logits on each ``eval()`` call.

    Args:
        logit_arrays: One ``np.ndarray`` per expected ``eval()`` invocation.
            The *i*-th call to ``eval()`` sets ``_scores`` to
            ``[logit_arrays[i]]``.

    Returns:
        A ``MagicMock`` pretending to be ``llama_cpp.Llama``.

    Usage::

        llm = make_mock_llm([
            bare_logits,   # returned on 1st eval
            ctx_logits,    # returned on 2nd eval
            noise_logits,  # returned on 3rd eval
        ])
    """
    mock = MagicMock(spec=["reset", "tokenize", "eval", "detokenize", "_scores"])
    mock.reset.return_value = None
    mock.tokenize.return_value = [1, 2, 3]

    # Advance through the provided arrays on each eval() call.
    call_count = 0
    mock._eval_call_count = 0

    def _advancing_eval(tokens: list[int]) -> None:  # noqa: ARG001
        nonlocal call_count
        if call_count >= len(logit_arrays):
            raise IndexError(
                f"make_mock_llm: eval() called {call_count + 1} times but only "
                f"{len(logit_arrays)} logit arrays were provided."
            )
        mock._scores = [logit_arrays[call_count]]
        call_count += 1
        mock._eval_call_count = call_count

    mock.eval.side_effect = _advancing_eval

    def _fake_detokenize(indices: list[int]) -> bytes:
        return f"tok_{indices[0]}".encode()

    mock.detokenize.side_effect = _fake_detokenize

    return mock


# ---------------------------------------------------------------------------
# Helper: build a single-eval mock (shared internals)
# ---------------------------------------------------------------------------


def _single_eval_mock(logits: np.ndarray) -> MagicMock:
    """Return a mock LLM that always yields *logits* on ``eval()``."""
    mock = MagicMock(spec=["reset", "tokenize", "eval", "detokenize", "_scores"])
    mock.reset.return_value = None
    mock.tokenize.return_value = [1, 2, 3]

    def _fake_eval(tokens: list[int]) -> None:  # noqa: ARG001
        mock._scores = [logits]

    mock.eval.side_effect = _fake_eval

    def _fake_detokenize(indices: list[int]) -> bytes:
        return f"tok_{indices[0]}".encode()

    mock.detokenize.side_effect = _fake_detokenize

    # Pre-set _scores so code that reads it before eval() also works.
    mock._scores = [logits]

    return mock


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


VOCAB_SIZE = 1000


@pytest.fixture()
def mock_llm() -> MagicMock:
    """Bare mock LLM with uniform (zero) logits.

    Suitable for tests that just need a valid LLM object without caring
    about specific entropy values.
    """
    logits = np.zeros(VOCAB_SIZE, dtype=np.float32)
    return _single_eval_mock(logits)


@pytest.fixture()
def uniform_logits_llm() -> MagicMock:
    """Mock LLM with uniform logits — all zeros, high entropy.

    The flat distribution means ``measure_entropy`` will report high entropy
    (~log(vocab_size)).
    """
    logits = np.zeros(VOCAB_SIZE, dtype=np.float32)
    return _single_eval_mock(logits)


@pytest.fixture()
def peaked_logits_llm() -> MagicMock:
    """Mock LLM with peaked logits — one token dominant, very low entropy.

    Token 0 has logit 10.0, all others -5.0.  After softmax, nearly all
    probability mass concentrates on token 0.
    """
    logits = np.full(VOCAB_SIZE, -5.0, dtype=np.float32)
    logits[0] = 10.0
    return _single_eval_mock(logits)


@pytest.fixture()
def two_peak_logits_llm() -> MagicMock:
    """Mock LLM with two peaks — tokens 0 and 1 dominate.

    Useful for testing logit gap / discrimination between the top-2 tokens.
    Token 0 = 5.0, token 1 = 4.0, rest = -5.0.
    """
    logits = np.full(VOCAB_SIZE, -5.0, dtype=np.float32)
    logits[0] = 5.0
    logits[1] = 4.0
    return _single_eval_mock(logits)
