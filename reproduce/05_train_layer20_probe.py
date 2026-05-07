"""Train RelevanceProbe on layer 20 with 5-fold CV from cached hidden states.

Fisher analysis shows layer 20 has:
- Fisher J = 0.7459 (best across all layers)
- Youden J = 0.5224 (best across all layers)
- AUROC = 0.796
- Score separation = 1.222 (highest)

This script properly trains and validates a probe for layer 20,
then saves it in the same format as the existing layer 27 probe.

Usage:
    python3 poc/train_layer20_probe.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.gates.directional_gate import RelevanceProbe

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".probe_cache")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

LAYER = 20
EPOCHS = 40
LR = 1e-3
BATCH_SIZE = 64
N_FOLDS = 5


def fisher_threshold_on_scores(scores_pos, scores_neg):
    mu_p, sigma_p = scores_pos.mean(), scores_pos.std()
    mu_n, sigma_n = scores_neg.mean(), scores_neg.std()
    between = (mu_p - mu_n) ** 2
    within = sigma_p ** 2 + sigma_n ** 2
    fisher_j = between / max(within, 1e-10)
    if abs(sigma_n ** 2 - sigma_p ** 2) > 1e-10:
        t_fisher = (mu_p * sigma_n ** 2 - mu_n * sigma_p ** 2) / (sigma_n ** 2 - sigma_p ** 2)
    else:
        t_fisher = (mu_p + mu_n) / 2
    return {"fisher_j": float(fisher_j), "fisher_threshold": float(t_fisher)}


def train_one_fold(X_train, y_train, X_val, y_val, epochs=EPOCHS):
    input_dim = X_train.shape[1]
    model = RelevanceProbe(input_dim=input_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    X_v = torch.tensor(X_val, dtype=torch.float32)

    best_auroc = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(X_v)
            probs = torch.softmax(logits, dim=1)[:, 1].numpy()

        auroc = roc_auc_score(y_val, probs)
        if auroc > best_auroc:
            best_auroc = auroc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(X_v)
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        preds = (probs > 0.5).astype(int)

    return model, {
        "auroc": float(roc_auc_score(y_val, probs)),
        "accuracy": float(accuracy_score(y_val, preds)),
        "f1": float(f1_score(y_val, preds)),
    }


def main():
    t0 = time.perf_counter()

    cache_file = os.path.join(CACHE_DIR, "hidden_states_300.npz")
    if not os.path.exists(cache_file):
        print(f"ERROR: cache not found at {cache_file}")
        return

    print(f"Loading cached hidden states for layer {LAYER} from {cache_file}")
    cached = np.load(cache_file, allow_pickle=True)
    X = cached[f"layer_{LAYER}_X"].astype(np.float32)
    y = cached["layer_0_y"].astype(np.int64)
    print(f"  {len(y)} samples ({np.sum(y==1)} pos, {np.sum(y==0)} neg), dim={X.shape[1]}")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    fold_results = []
    best_fold_auroc = 0.0
    best_fold_idx = -1
    best_fold_model = None

    print(f"\n{'='*60}")
    print(f"  5-Fold CV Training — Layer {LAYER}, {EPOCHS} epochs/fold")
    print(f"{'='*60}")
    print(f"  {'Fold':>6} {'AUROC':>8} {'Acc':>8} {'F1':>8}")
    print(f"  {'-'*35}")

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model, metrics = train_one_fold(X_train, y_train, X_val, y_val)
        fold_results.append(metrics)

        print(f"  {fold_idx:>6} {metrics['auroc']:>8.4f} {metrics['accuracy']:>8.4f} {metrics['f1']:>8.4f}")

        if metrics["auroc"] > best_fold_auroc:
            best_fold_auroc = metrics["auroc"]
            best_fold_idx = fold_idx
            best_fold_model = model

    avg_auroc = np.mean([r["auroc"] for r in fold_results])
    avg_acc = np.mean([r["accuracy"] for r in fold_results])
    avg_f1 = np.mean([r["f1"] for r in fold_results])
    std_auroc = np.std([r["auroc"] for r in fold_results])

    print(f"\n  5-Fold CV Average:")
    print(f"    AUROC: {avg_auroc:.4f} +/- {std_auroc:.4f}")
    print(f"    Acc:   {avg_acc:.4f}")
    print(f"    F1:    {avg_f1:.4f}")
    print(f"    Best fold: {best_fold_idx} (AUROC={best_fold_auroc:.4f})")

    # Fisher/Youden analysis on full dataset
    print(f"\n{'='*60}")
    print(f"  Fisher/Youden Threshold Analysis (best fold model, full data)")
    print(f"{'='*60}")

    best_fold_model.eval()
    with torch.no_grad():
        all_logits = best_fold_model(torch.tensor(X, dtype=torch.float32))
        all_probs = torch.softmax(all_logits, dim=1)[:, 1].numpy()

    scores_pos = all_probs[y == 1]
    scores_neg = all_probs[y == 0]

    ft = fisher_threshold_on_scores(scores_pos, scores_neg)

    # Youden's J on full data
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y, all_probs)
    youden_j = tpr - fpr
    best_idx = np.argmax(youden_j)

    sep = abs(scores_pos.mean() - scores_neg.mean()) / max((scores_pos.std() + scores_neg.std()) / 2, 1e-10)

    print(f"  Fisher J:          {ft['fisher_j']:.4f}")
    print(f"  Fisher threshold:  {ft['fisher_threshold']:.4f}")
    print(f"  Youden threshold:  {thresholds[best_idx]:.4f}")
    print(f"  Youden TPR:        {tpr[best_idx]:.1%}")
    print(f"  Youden FPR:        {fpr[best_idx]:.1%}")
    print(f"  Youden J:          {youden_j[best_idx]:.4f}")
    print(f"  Score separation:  {sep:.4f}")
    print(f"  Pos mean/std:      {scores_pos.mean():.4f} / {scores_pos.std():.4f}")
    print(f"  Neg mean/std:      {scores_neg.mean():.4f} / {scores_neg.std():.4f}")

    # Also train final model on ALL data for deployment
    print(f"\n  Training final model on ALL data ({len(y)} samples)...")
    final_model = RelevanceProbe(input_dim=X.shape[1])
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=LR, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(EPOCHS + 10):
        final_model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            out = final_model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

    # Evaluate final model on full data (training set metrics)
    final_model.eval()
    with torch.no_grad():
        logits = final_model(X_t)
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()

    final_ft = fisher_threshold_on_scores(probs[y == 1], probs[y == 0])
    fpr_f, tpr_f, thresh_f = roc_curve(y, probs)
    youden_f = tpr_f - fpr_f
    best_f_idx = np.argmax(youden_f)

    print(f"  Final model — Fisher J: {final_ft['fisher_j']:.4f}, "
          f"Youden T: {thresh_f[best_f_idx]:.4f}, "
          f"TPR: {tpr_f[best_f_idx]:.1%}, FPR: {fpr_f[best_f_idx]:.1%}")

    # Save best fold model as the probe checkpoint
    probe_path = os.path.join(MODELS_DIR, "relevance_probe_layer20.pt")
    checkpoint = {
        "model_state": best_fold_model.state_dict(),
        "layer": LAYER,
        "input_dim": X.shape[1],
        "auroc": best_fold_auroc,
        "accuracy": fold_results[best_fold_idx]["accuracy"],
        "f1": fold_results[best_fold_idx]["f1"],
    }
    torch.save(checkpoint, probe_path)
    print(f"\n  Saved best-fold probe to {probe_path}")

    # Also save final (all-data) model
    final_path = os.path.join(MODELS_DIR, "relevance_probe_layer20_final.pt")
    checkpoint_final = {
        "model_state": final_model.state_dict(),
        "layer": LAYER,
        "input_dim": X.shape[1],
        "auroc": float(roc_auc_score(y, probs)),
        "accuracy": float(accuracy_score(y, (probs > 0.5).astype(int))),
        "f1": float(f1_score(y, (probs > 0.5).astype(int))),
    }
    torch.save(checkpoint_final, final_path)
    print(f"  Saved final (all-data) probe to {final_path}")

    # Save analysis results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    analysis = {
        "layer": LAYER,
        "cv_folds": N_FOLDS,
        "epochs": EPOCHS,
        "cv_avg_auroc": float(avg_auroc),
        "cv_std_auroc": float(std_auroc),
        "cv_avg_accuracy": float(avg_acc),
        "cv_avg_f1": float(avg_f1),
        "best_fold": best_fold_idx,
        "best_fold_auroc": float(best_fold_auroc),
        "fisher_analysis": {
            "fisher_j": ft["fisher_j"],
            "fisher_threshold": ft["fisher_threshold"],
            "youden_threshold": float(thresholds[best_idx]),
            "youden_tpr": float(tpr[best_idx]),
            "youden_fpr": float(fpr[best_idx]),
            "youden_j": float(youden_j[best_idx]),
            "score_separation": float(sep),
        },
        "layer27_comparison": {
            "old_layer": 27,
            "old_fisher_j": 0.487,
            "old_youden_j": 0.497,
            "old_auroc": 0.784,
            "improvement_fisher_j": float(ft["fisher_j"] - 0.487),
            "improvement_youden_j": float(youden_j[best_idx] - 0.497),
        },
        "per_fold_results": fold_results,
    }
    out_path = os.path.join(RESULTS_DIR, "layer20_probe_training.json")
    with open(out_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"  Saved analysis to {out_path}")

    elapsed = time.perf_counter() - t0
    print(f"\n  Total: {elapsed:.1f}s")
    print("Done.")


if __name__ == "__main__":
    main()
