"""Shared utility functions for extracting and analyzing raw logits.

All operations work on raw logit values -- NO softmax is performed.
This module provides the building blocks for fast logit-based gates
that avoid the expensive softmax in ContrastiveGate.
"""
from __future__ import annotations

import math
import threading

import numpy as np

# Per-LLM locks to serialize reset/tokenize/eval sequences.
# Same pattern as openrag.entropy._llm_locks.
_llm_locks: dict[int, threading.Lock] = {}


def get_raw_logits(llm: object, text: str) -> np.ndarray:
    """Extract raw logit vector from a llama_cpp.LLM instance.

    Thread-safe: uses a per-llm lock so concurrent calls on the same
    instance are serialized (same pattern as entropy.measure_entropy).

    Args:
        llm: llama_cpp.Llama instance (must have reset, tokenize, eval, _scores).
        text: input text to evaluate.

    Returns:
        np.ndarray of float32 -- the last-token logit vector.
    """
    lock = _llm_locks.setdefault(id(llm), threading.Lock())
    with lock:
        llm.reset()  # type: ignore[attr-defined]
        tokens = llm.tokenize(text.encode())  # type: ignore[attr-defined]
        llm.eval(tokens)  # type: ignore[attr-defined]
        scores = llm._scores[-1]  # type: ignore[attr-defined]
    return np.array(scores, dtype=np.float32)


def extract_topk(
    logits: np.ndarray, k: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Extract top-k logit indices and values, sorted descending.

    Uses np.argpartition for O(n) extraction (not O(n log n) full sort).

    Args:
        logits: 1-D array of logit values.
        k: number of top elements to extract.

    Returns:
        (indices, values) where:
          - indices: int array of shape (min(k, len(logits)),)
          - values: float32 array of shape (min(k, len(logits)),)
        Both sorted descending by value.
    """
    n = len(logits)
    actual_k = min(k, n)
    # O(n) partial sort: find the actual_k largest
    part_idx = np.argpartition(logits, -actual_k)[-actual_k:]
    # Sort just the top-k descending
    sorted_order = np.argsort(logits[part_idx])[::-1]
    top_idx = part_idx[sorted_order]
    return top_idx.astype(np.intp), logits[top_idx].astype(np.float32)


def logit_gap(logits: np.ndarray) -> float:
    """Return the gap between the largest and second-largest logit.

    Uses np.argpartition for O(n) extraction of top-2 values.

    Args:
        logits: 1-D array of logit values.

    Returns:
        max(logits) - second_largest(logits), or 0.0 if the array
        has fewer than 2 elements.
    """
    if len(logits) < 2:
        return 0.0
    # O(n): partition so top-2 are at the end
    part_idx = np.argpartition(logits, -2)[-2:]
    top2 = logits[part_idx]
    return float(np.max(top2) - np.min(top2))


def jaccard(set_a: set, set_b: set) -> float:
    """Compute Jaccard similarity between two sets.

    Args:
        set_a: first set.
        set_b: second set.

    Returns:
        |intersection| / |union|, or 0.0 if both sets are empty.
    """
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        vec_a: first vector.
        vec_b: second vector (same shape).

    Returns:
        dot(a, b) / (norm(a) * norm(b)), or 0.0 if either norm is 0.
    """
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def sigmoid(x: float) -> float:
    """Compute the logistic sigmoid function.

    Args:
        x: input value.

    Returns:
        1 / (1 + exp(-x)), always in (0, 1).
    """
    return 1.0 / (1.0 + math.exp(-x))


def softmax_from_logits(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over a logit vector."""
    exp_l = np.exp(logits - np.max(logits))
    return exp_l / np.sum(exp_l)


def entropy_from_logits(logits: np.ndarray, top_k: int = 100) -> float:
    """Compute top-k Shannon entropy (nats) from raw logits.

    Equivalent to ``measure_entropy()`` in ``openrag.entropy`` but operates
    directly on raw logits without needing an LLM instance.
    """
    probs = softmax_from_logits(logits)
    top_indices = np.argpartition(probs, -top_k)[-top_k:]
    top_probs = probs[top_indices]
    mass = np.sum(top_probs)
    normed = top_probs / mass
    return float(-np.sum(normed * np.log(normed + 1e-10)))


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence between two probability distributions.

    Symmetric, bounded [0, ln(2)].  Uses natural log (nats).
    """
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log(p / m + 1e-10)))
    kl_qm = float(np.sum(q * np.log(q / m + 1e-10)))
    return 0.5 * kl_pm + 0.5 * kl_qm


def topk_delta_jaccard(
    logits_bare: np.ndarray,
    logits_ctx: np.ndarray,
    logits_noise: np.ndarray,
    k: int = 20,
) -> float:
    """Jaccard overlap of top-k delta indices (ctx vs noise).

    Returns Jaccard similarity between the sets of tokens that moved
    the most for context vs noise.  Low overlap = different shifts = relevant.
    """
    delta_ctx = np.abs(logits_ctx - logits_bare)
    delta_noise = np.abs(logits_noise - logits_bare)

    idx_ctx = set(np.argpartition(delta_ctx, -k)[-k:].tolist())
    idx_noise = set(np.argpartition(delta_noise, -k)[-k:].tolist())

    return jaccard(idx_ctx, idx_noise)


def sign_agreement_ratio(delta_a: np.ndarray, delta_b: np.ndarray) -> float:
    """Fraction of dimensions where two delta vectors have the same sign.

    Returns value in [0, 1].  High agreement means both deltas pushed
    in the same direction (noise-like).  Low means opposite (relevant).
    """
    if len(delta_a) == 0:
        return 0.0
    agree = np.sum(np.sign(delta_a) == np.sign(delta_b))
    return float(agree) / len(delta_a)


def centroid(probs: np.ndarray) -> float:
    """Probability-weighted centroid of token indices.

    Returns: sum(prob[i] * i) / sum(prob).
    Measures where probability mass is concentrated in vocabulary space.
    """
    indices = np.arange(len(probs), dtype=np.float32)
    total = np.sum(probs)
    if total == 0:
        return 0.0
    return float(np.sum(probs * indices) / total)


def precompute_condition_logits(
    llm: object,
    question: str,
    context: str,
    noise_context: str,
) -> dict[str, np.ndarray]:
    """Precompute raw logits for all 3 conditions (bare, context, noise).

    Computes logits once so multiple gates can share them without redundant
    forward passes. Each gate's ``check_from_logits()`` method uses this dict.

    Args:
        llm: llama_cpp.Llama instance.
        question: the user question.
        context: retrieved context to evaluate.
        noise_context: irrelevant baseline context.

    Returns:
        dict with keys 'bare', 'ctx', 'noise', each mapping to a float32 array.
    """
    bare = get_raw_logits(llm, question)
    ctx = get_raw_logits(llm, f"{context}\n\n{question}")
    noise = get_raw_logits(llm, f"{noise_context}\n\n{question}")
    return {"bare": bare, "ctx": ctx, "noise": noise}
