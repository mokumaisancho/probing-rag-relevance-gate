"""Fisher-optimal threshold analysis + per-layer probe retraining.

Reads cached hidden states from .probe_cache/ and performs:
1. Fisher LDA on raw hidden states per layer (2048-dim → optimal linear projection)
2. Retrains RelevanceProbe per layer, finds Fisher-optimal threshold on probe scores
3. Compares Fisher criterion J(T) across all 17 layers
4. Reports Youden's J statistic (optimal ROC point) per layer

No model loading needed — runs entirely from cache in seconds.

Usage:
    python3 poc/fisher_threshold_analysis.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from src.gates.directional_gate import RelevanceProbe

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".probe_cache")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

TEST_LAYERS = [0, 3, 6, 9, 10, 12, 15, 16, 18, 20, 21, 24, 27, 30, 33, 34, 35]


def fisher_lda_threshold(X_pos: np.ndarray, X_neg: np.ndarray) -> dict:
    """Compute Fisher's Linear Discriminant on raw features.

    Finds the 1-dim projection w that maximizes class separation,
    then finds the optimal threshold on that projection.

    Returns Fisher J criterion, threshold, TPR, FPR at threshold.
    """
    mu_pos = X_pos.mean(axis=0)
    mu_neg = X_neg.mean(axis=0)
    S_w = np.cov(X_pos.T) + np.cov(X_neg.T)

    try:
        w = np.linalg.solve(S_w, mu_pos - mu_neg)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(S_w, mu_pos - mu_neg, rcond=None)[0]

    # Project
    proj_pos = X_pos @ w
    proj_neg = X_neg @ w

    # Fisher criterion
    between = (proj_pos.mean() - proj_neg.mean()) ** 2
    within = proj_pos.var() + proj_neg.var()
    fisher_j = between / max(within, 1e-10)

    # Find optimal threshold (midpoint of means, weighted by variance)
    mu_p, sigma_p = proj_pos.mean(), proj_pos.std()
    mu_n, sigma_n = proj_neg.mean(), proj_neg.std()

    # Optimal threshold for two Gaussians:
    # T = (mu_p * sigma_n^2 - mu_n * sigma_p^2 + sigma_p * sigma_n * ln(P(n)/P(p)) * sqrt(2*(sigma_p^2 - sigma_n^2))) / (sigma_n^2 - sigma_p^2)
    # Simplified for equal priors:
    if abs(sigma_n**2 - sigma_p**2) > 1e-10:
        t_optimal = (mu_p * sigma_n**2 - mu_n * sigma_p**2) / (sigma_n**2 - sigma_p**2)
    else:
        t_optimal = (mu_p + mu_n) / 2

    # Also sweep to find empirical optimal on projection
    all_proj = np.concatenate([proj_pos, proj_neg])
    all_labels = np.concatenate([np.ones(len(proj_pos)), np.zeros(len(proj_neg))])
    fpr, tpr, thresholds = roc_curve(all_labels, all_proj)
    youden_j = tpr - fpr
    best_idx = np.argmax(youden_j)

    return {
        "fisher_j": float(fisher_j),
        "projection_threshold": float(t_optimal),
        "youden_threshold": float(thresholds[best_idx]),
        "youden_tpr": float(tpr[best_idx]),
        "youden_fpr": float(fpr[best_idx]),
        "youden_j_value": float(youden_j[best_idx]),
        "proj_pos_mean": float(mu_p),
        "proj_neg_mean": float(mu_n),
        "proj_pos_std": float(sigma_p),
        "proj_neg_std": float(sigma_n),
        "separation": float(abs(mu_p - mu_n) / max((sigma_p + sigma_n) / 2, 1e-10)),
    }


def fisher_threshold_on_scores(scores_pos: np.ndarray, scores_neg: np.ndarray) -> dict:
    """Find Fisher-optimal threshold on 1-dim probe scores."""
    mu_p, sigma_p = scores_pos.mean(), scores_pos.std()
    mu_n, sigma_n = scores_neg.mean(), scores_neg.std()

    between = (mu_p - mu_n) ** 2
    within = sigma_p**2 + sigma_n**2
    fisher_j = between / max(within, 1e-10)

    # Optimal threshold (midpoint weighted by variance)
    if abs(sigma_n**2 - sigma_p**2) > 1e-10:
        t_fisher = (mu_p * sigma_n**2 - mu_n * sigma_p**2) / (sigma_n**2 - sigma_p**2)
    else:
        t_fisher = (mu_p + mu_n) / 2

    # Youden's J on probe scores
    all_scores = np.concatenate([scores_pos, scores_neg])
    all_labels = np.concatenate([np.ones(len(scores_pos)), np.zeros(len(scores_neg))])
    auroc = roc_auc_score(all_labels, all_scores)
    fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
    youden_j = tpr - fpr
    best_idx = np.argmax(youden_j)

    # TPR/FPR at Fisher threshold
    tpr_at_fisher = np.mean(scores_pos >= t_fisher)
    fpr_at_fisher = np.mean(scores_neg >= t_fisher)

    return {
        "fisher_j": float(fisher_j),
        "fisher_threshold": float(t_fisher),
        "tpr_at_fisher": float(tpr_at_fisher),
        "fpr_at_fisher": float(fpr_at_fisher),
        "youden_threshold": float(thresholds[best_idx]),
        "youden_tpr": float(tpr[best_idx]),
        "youden_fpr": float(fpr[best_idx]),
        "youden_j_value": float(youden_j[best_idx]),
        "auroc": float(auroc),
        "score_pos_mean": float(mu_p),
        "score_neg_mean": float(mu_n),
        "score_pos_std": float(sigma_p),
        "score_neg_std": float(sigma_n),
        "score_separation": float(abs(mu_p - mu_n) / max((sigma_p + sigma_n) / 2, 1e-10)),
    }


def train_probe_fast(X_train, y_train, epochs=30, lr=1e-3):
    """Quick probe training for per-layer analysis."""
    input_dim = X_train.shape[1]
    model = RelevanceProbe(input_dim=input_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

    return model


def main():
    t0 = time.perf_counter()

    cache_file = os.path.join(CACHE_DIR, "hidden_states_300.npz")
    if not os.path.exists(cache_file):
        print(f"ERROR: cache not found at {cache_file}")
        return

    print(f"Loading cached hidden states from {cache_file}", flush=True)
    cached = np.load(cache_file, allow_pickle=True)
    y = cached["layer_0_y"].astype(np.int64)
    n_total = len(y)
    n_pos = np.sum(y == 1)
    n_neg = np.sum(y == 0)
    print(f"  {n_total} pairs ({n_pos} relevant, {n_neg} irrelevant)", flush=True)

    results_raw_lda = {}
    results_probe_scores = {}

    print(f"\n{'='*80}", flush=True)
    print("PHASE 1: Fisher LDA on raw hidden states (2048-dim)", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  {'Layer':>6} {'Fisher J':>10} {'Separation':>12} {'Youden TPR':>11} {'Youden FPR':>11}", flush=True)
    print(f"  {'-'*55}", flush=True)

    for lidx in TEST_LAYERS:
        X = cached[f"layer_{lidx}_X"].astype(np.float32)
        X_pos = X[y == 1]
        X_neg = X[y == 0]
        lda = fisher_lda_threshold(X_pos, X_neg)
        results_raw_lda[str(lidx)] = lda
        print(f"  {lidx:>6} {lda['fisher_j']:>10.4f} {lda['separation']:>12.4f} "
              f"{lda['youden_tpr']:>10.1%} {lda['youden_fpr']:>10.1%}", flush=True)

    best_lda_layer = max(results_raw_lda, key=lambda k: results_raw_lda[k]["fisher_j"])
    print(f"\n  Best LDA layer: {best_lda_layer} (Fisher J={results_raw_lda[best_lda_layer]['fisher_j']:.4f})")

    print(f"\n{'='*80}", flush=True)
    print("PHASE 2: Retrain probes per layer + Fisher threshold on probe scores", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  {'Layer':>6} {'AUROC':>7} {'Fisher T':>10} {'Youden T':>10} {'Sep':>6} "
          f"{'TPR@F':>7} {'FPR@F':>7} {'Youden TPR':>11} {'Youden FPR':>11}", flush=True)
    print(f"  {'-'*85}", flush=True)

    # Use 80/20 split for training + score evaluation
    np.random.seed(42)
    idx = np.random.permutation(n_total)
    split = int(0.8 * n_total)
    train_idx = idx[:split]
    test_idx = idx[split:]

    for lidx in TEST_LAYERS:
        X = cached[f"layer_{lidx}_X"].astype(np.float32)

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # Train probe
        probe = train_probe_fast(X_train, y_train, epochs=30)

        # Get probe scores on test set
        with torch.no_grad():
            logits = probe(torch.tensor(X_test, dtype=torch.float32))
            scores = torch.softmax(logits, dim=1)[:, 1].numpy()

        scores_pos = scores[y_test == 1]
        scores_neg = scores[y_test == 0]

        ft = fisher_threshold_on_scores(scores_pos, scores_neg)
        results_probe_scores[str(lidx)] = ft

        print(f"  {lidx:>6} {ft['auroc']:>7.3f} {ft['fisher_threshold']:>10.4f} {ft['youden_threshold']:>10.4f} "
              f"{ft['score_separation']:>6.3f} {ft['tpr_at_fisher']:>6.1%} {ft['fpr_at_fisher']:>6.1%} "
              f"{ft['youden_tpr']:>10.1%} {ft['youden_fpr']:>10.1%}", flush=True)

    best_probe_layer = max(results_probe_scores, key=lambda k: results_probe_scores[k]["fisher_j"])
    best_probe = results_probe_scores[best_probe_layer]
    print(f"\n  Best probe layer by Fisher J: {best_probe_layer} "
          f"(J={best_probe['fisher_j']:.4f}, threshold={best_probe['fisher_threshold']:.4f})")

    best_youden_layer = max(results_probe_scores, key=lambda k: results_probe_scores[k]["youden_j_value"])
    best_youden = results_probe_scores[best_youden_layer]
    print(f"  Best probe layer by Youden J: {best_youden_layer} "
          f"(J={best_youden['youden_j_value']:.4f}, threshold={best_youden['youden_threshold']:.4f})")

    # Compare with layer 27 (current choice)
    l27 = results_probe_scores.get("27", {})
    if l27:
        print(f"\n  Current layer 27: Fisher T={l27['fisher_threshold']:.4f} Youden T={l27['youden_threshold']:.4f}")
        print(f"    TPR@Fisher: {l27['tpr_at_fisher']:.1%}  FPR@Fisher: {l27['fpr_at_fisher']:.1%}")
        print(f"    Youden TPR: {l27['youden_tpr']:.1%}  Youden FPR: {l27['youden_fpr']:.1%}")

    # Save
    out = {
        "raw_lda_per_layer": results_raw_lda,
        "probe_scores_per_layer": results_probe_scores,
        "best_lda_layer": best_lda_layer,
        "best_probe_layer_fisher": best_probe_layer,
        "best_probe_layer_youden": best_youden_layer,
        "current_layer": 27,
        "current_threshold": 0.20,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "fisher_threshold_analysis.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved to {out_path}", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"\n  Total: {elapsed:.1f}s", flush=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
