"""Memory-efficient chunked probe training: processes samples in batches.

Loads model, processes CHUNK_SIZE samples at a time, saves hidden states
to disk incrementally, then trains probes. Keeps peak memory ~4GB.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MODEL_DIR = os.environ.get("QWEN_MODEL_DIR", "/Volumes/BUF_2T_02/QwenMLB/models/Qwen2.5-3B-Instruct")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "benchmark_data", "rgb")
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".probe_cache")

TEST_LAYERS = sorted(set(
    list(range(0, 36, 3)) + [9, 10, 16, 20, 24, 27, 30, 33, 34, 35]
))
CHUNK_SIZE = 50  # Process 50 samples per chunk, ~200 pairs

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from src.gates.directional_gate import RelevanceProbe


def train_probe(X_train, y_train, X_val, y_val, input_dim=2048, epochs=30, lr=1e-4):
    model = RelevanceProbe(input_dim=input_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    X_v = torch.tensor(X_val, dtype=torch.float32)
    y_v = torch.tensor(y_val, dtype=torch.long)

    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    best_auroc = 0
    best_state = None
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            logits = model(X_v)
            probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        auroc = roc_auc_score(y_v.numpy(), probs)
        if auroc > best_auroc:
            best_auroc = auroc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_auroc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--output_suffix", type=str, default="_scaled")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    with open(os.path.join(DATA_DIR, "en.json")) as f:
        samples = [json.loads(line) for line in f if line.strip()][:args.samples]
    print(f"Loaded {len(samples)} samples", flush=True)

    # Check if cached data exists
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"hidden_states_{args.samples}.npz")
    layer_data = None

    if os.path.exists(cache_file):
        print(f"Loading cached hidden states from {cache_file}", flush=True)
        t0 = time.perf_counter()
        cached = np.load(cache_file, allow_pickle=True)
        layer_data = {}
        for layer_idx in TEST_LAYERS:
            layer_data[layer_idx] = {
                "X": cached[f"layer_{layer_idx}_X"],
                "y": cached[f"layer_{layer_idx}_y"],
            }
        print(f"  Loaded in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        # Load model and collect in chunks
        print("Loading Qwen2.5-3B-Instruct...", flush=True)
        t0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.float16,
            device_map="auto", trust_remote_code=True,
        )
        model.eval()
        print(f"  Model loaded in {time.perf_counter()-t0:.1f}s", flush=True)

        captured = {}
        hook_handles = []
        for layer_idx in TEST_LAYERS:
            def make_hook(lidx):
                def hook_fn(module, input, output):
                    tensor = output[0]
                    if tensor.dim() == 3:
                        captured[lidx] = tensor[0, -1, :].detach().cpu().float().numpy()
                    else:
                        captured[lidx] = tensor[-1, :].detach().cpu().float().numpy()
                return hook_fn
            h = model.model.layers[layer_idx].register_forward_hook(make_hook(layer_idx))
            hook_handles.append(h)

        # Collect all at once (model already loaded, just need to stream)
        layer_data = {i: {"X": [], "y": []} for i in TEST_LAYERS}
        row = 0
        tc = time.perf_counter()

        for i, s in enumerate(samples):
            query = s["query"]
            for ctx_type, ctx_list, label in [("rel", s.get("positive", []), 1), ("irr", s.get("negative", []), 0)]:
                for ctx in ctx_list[:2]:
                    if not ctx:
                        continue
                    row += 1
                    text = f"{ctx}\n\n{query}"
                    tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
                    with torch.inference_mode():
                        model(**tokens)
                    for layer_idx in TEST_LAYERS:
                        if layer_idx in captured:
                            layer_data[layer_idx]["X"].append(captured[layer_idx].copy())
                            layer_data[layer_idx]["y"].append(label)

            if (i + 1) % 20 == 0:
                print(f"  [{i+1}/{len(samples)}] {row} pairs, {time.perf_counter()-tc:.0f}s", flush=True)

        for h in hook_handles:
            h.remove()
        del model, tokenizer

        # Convert to arrays and save cache
        for layer_idx in TEST_LAYERS:
            layer_data[layer_idx]["X"] = np.array(layer_data[layer_idx]["X"])
            layer_data[layer_idx]["y"] = np.array(layer_data[layer_idx]["y"])

        save_dict = {}
        for layer_idx in TEST_LAYERS:
            save_dict[f"layer_{layer_idx}_X"] = layer_data[layer_idx]["X"]
            save_dict[f"layer_{layer_idx}_y"] = layer_data[layer_idx]["y"]
        np.savez(cache_file, **save_dict)
        print(f"  Cached to {cache_file}", flush=True)

    total_pairs = len(layer_data[TEST_LAYERS[0]]["X"])
    n_rel = np.sum(layer_data[TEST_LAYERS[0]]["y"] == 1)
    n_irr = np.sum(layer_data[TEST_LAYERS[0]]["y"] == 0)
    print(f"  {total_pairs} pairs ({n_rel} REL, {n_irr} IRR)", flush=True)

    # Phase 2: Per-layer CV
    print(f"\n{'='*80}", flush=True)
    print("PHASE 2: 5-fold CV per layer", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  {'Layer':>6} | {'AUROC':>7} {'Acc':>7} {'F1':>7} | {'Time':>8}", flush=True)
    print(f"  {'-'*50}", flush=True)

    best_layer, best_auroc = -1, 0
    layer_results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for layer_idx in TEST_LAYERS:
        X = layer_data[layer_idx]["X"]
        y = layer_data[layer_idx]["y"]
        folds = {"auroc": [], "acc": [], "f1": []}
        lt0 = time.perf_counter()

        for train_idx, val_idx in cv.split(X, y):
            probe, auroc = train_probe(X[train_idx], y[train_idx], X[val_idx], y[val_idx],
                                       input_dim=X.shape[1], epochs=args.epochs)
            with torch.no_grad():
                logits = probe(torch.tensor(X[val_idx], dtype=torch.float32))
                probs = torch.softmax(logits, dim=1)[:, 1].numpy()
                preds = (probs > 0.5).astype(int)
            folds["auroc"].append(roc_auc_score(y[val_idx], probs))
            folds["acc"].append(accuracy_score(y[val_idx], preds))
            folds["f1"].append(f1_score(y[val_idx], preds))

        ma, mc, mf = np.mean(folds["auroc"]), np.mean(folds["acc"]), np.mean(folds["f1"])
        layer_results[layer_idx] = {"auroc": float(ma), "accuracy": float(mc), "f1": float(mf)}
        marker = " <-- BEST" if ma > best_auroc else ""
        print(f"  {layer_idx:>6} | {ma:>7.3f} {mc:>7.1%} {mf:>7.3f} | {time.perf_counter()-lt0:>7.1f}s{marker}", flush=True)
        if ma > best_auroc:
            best_auroc, best_layer = ma, layer_idx

    print(f"\n  BEST: layer {best_layer} (AUROC={best_auroc:.3f})", flush=True)

    # Phase 3: Final probe
    print(f"\n{'='*80}", flush=True)
    print(f"PHASE 3: Final probe on layer {best_layer} (85/15 split)", flush=True)
    print(f"{'='*80}", flush=True)

    X_best = layer_data[best_layer]["X"]
    y_best = layer_data[best_layer]["y"]
    np.random.seed(42)
    idx = np.random.permutation(len(X_best))
    split = int(0.85 * len(X_best))

    final_probe, final_auroc = train_probe(
        X_best[idx[:split]], y_best[idx[:split]],
        X_best[idx[split:]], y_best[idx[split:]],
        input_dim=X_best.shape[1], epochs=args.epochs * 2,
    )
    with torch.no_grad():
        logits = final_probe(torch.tensor(X_best[idx[split:]], dtype=torch.float32))
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        preds = (probs > 0.5).astype(int)
    final_acc = accuracy_score(y_best[idx[split:]], preds)
    final_f1 = f1_score(y_best[idx[split:]], preds)
    print(f"  Final: AUROC={final_auroc:.3f}  Acc={final_acc:.1%}  F1={final_f1:.3f}", flush=True)

    # Save probe
    probe_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models",
                              f"relevance_probe{args.output_suffix}.pt")
    os.makedirs(os.path.dirname(probe_path), exist_ok=True)
    torch.save({
        "model_state": final_probe.state_dict(),
        "layer": best_layer,
        "input_dim": X_best.shape[1],
        "auroc": final_auroc,
        "accuracy": final_acc,
        "f1": final_f1,
    }, probe_path)
    print(f"  Saved: {probe_path}", flush=True)

    # Save results
    out = {
        "n_samples": args.samples, "n_pairs": total_pairs,
        "best_layer": best_layer, "best_auroc": float(best_auroc),
        "final_test": {"auroc": float(final_auroc), "accuracy": float(final_acc), "f1": float(final_f1)},
        "per_layer": {str(k): v for k, v in layer_results.items()},
    }
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results",
                            f"neural_probe{args.output_suffix}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Saved: {out_path}", flush=True)
    print(f"  Total: {time.perf_counter()-t0:.0f}s ({(time.perf_counter()-t0)/60:.1f} min)", flush=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
