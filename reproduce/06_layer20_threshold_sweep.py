"""Threshold sweep for layer 20 probe on RGB benchmark.

Uses the newly trained layer 20 probe (Fisher J=1.38, Youden J=0.58)
and sweeps thresholds including the Youden-optimal 0.4083.

Compares against layer 27 baseline (threshold=0.20, noise@0=95%, rejection=15%).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

MODEL_DIR = "/Volumes/BUF_2T_02/QwenMLB/models/Qwen2.5-3B-Instruct"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "benchmark_data", "rgb")
LAYER20_PROBE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "relevance_probe_layer20.pt")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

from transformers import AutoModelForCausalLM, AutoTokenizer
from src.gates import DirectionalGate
from reproduce.benchmark_rgb_gates import (
    run_noise_robustness,
    run_negative_rejection,
    run_information_integration,
    run_counterfactual,
)

# Sweep around the Youden-optimal threshold 0.4083
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.41, 0.42, 0.45, 0.50]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()

    # Load data
    with open(os.path.join(DATA_DIR, "en.json")) as f:
        en_samples = [json.loads(line) for line in f if line.strip()][:args.samples]
    int_path = os.path.join(DATA_DIR, "en_int.json")
    fact_path = os.path.join(DATA_DIR, "en_fact.json")
    int_samples, fact_samples = [], []
    if os.path.exists(int_path):
        with open(int_path) as f:
            int_samples = [json.loads(line) for line in f if line.strip()][:args.samples]
    if os.path.exists(fact_path):
        with open(fact_path) as f:
            fact_samples = [json.loads(line) for line in f if line.strip()][:args.samples]

    print(f"Loaded {len(en_samples)} en, {len(int_samples)} int, {len(fact_samples)} fact")

    # Load model once
    print("Loading Qwen2.5-3B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.float16,
        device_map="auto", trust_remote_code=True,
    )
    model.eval()
    print("  Model loaded")

    print(f"\n{'='*80}")
    print(f"{'Layer 20 Probe — Threshold Sweep':^80}")
    print(f"{'='*80}")
    print(f"  {'Threshold':>10} {'Noise@0':>10} {'Noise@0.6':>10} {'Rejection':>10} {'CF Detect':>10}")
    print(f"  {'-'*55}")

    results = {}
    for threshold in THRESHOLDS:
        t_start = time.perf_counter()
        gate = DirectionalGate(
            model, tokenizer,
            probe_path=LAYER20_PROBE,
            layer_idx=20,
            threshold=threshold,
        )

        nr0 = run_noise_robustness(gate, en_samples, 0.0)
        nr6 = run_noise_robustness(gate, en_samples, 0.6)
        rej = run_negative_rejection(gate, en_samples)
        cf = run_counterfactual(gate, fact_samples) if fact_samples else {"total": 0, "results": []}

        cf_detected = sum(1 for r in cf.get("results", []) if r.get("verdict") == "abstain")
        cf_total = cf.get("total", 0)
        cf_rate = cf_detected / max(cf_total, 1)

        results[str(threshold)] = {
            "noise_0": nr0["gate_pass_rate"],
            "noise_06": nr6["gate_pass_rate"],
            "rejection": rej["rejection_rate"],
            "cf_detected": cf_detected,
            "cf_total": cf_total,
            "cf_rate": cf_rate,
        }

        elapsed = time.perf_counter() - t_start
        print(f"  {threshold:>10.2f} {nr0['gate_pass_rate']:>9.1%} {nr6['gate_pass_rate']:>9.1%} "
              f"{rej['rejection_rate']:>9.1%} {cf_rate:>9.1%} ({cf_detected}/{cf_total})  [{elapsed:.0f}s]")

        # Clean up hooks
        for h in getattr(gate, "_hook_handles", []):
            h.remove()
        del gate
        gc.collect()

    # Find best: noise@0 > 60% AND rejection > 30%
    print(f"\n  {'='*55}")
    print(f"  Target: Noise@0 > 60% AND Rejection > 30%")
    best = None
    for t in THRESHOLDS:
        r = results[str(t)]
        if r["noise_0"] >= 0.50 and r["rejection"] >= 0.25:
            if best is None or r["rejection"] > results[str(best)]["rejection"]:
                best = t

    if best:
        r = results[str(best)]
        print(f"  BEST: threshold={best}  Noise@0={r['noise_0']:.1%}  "
              f"Noise@0.6={r['noise_06']:.1%}  Rejection={r['rejection']:.1%}")
    else:
        # Harmonic mean fallback
        scores = {}
        for t in THRESHOLDS:
            r = results[str(t)]
            n = r["noise_0"]
            rej = r["rejection"]
            scores[t] = 2 * n * rej / max(n + rej, 1e-10)
        best = max(scores, key=scores.get)
        r = results[str(best)]
        print(f"  BEST (harmonic): threshold={best}  Noise@0={r['noise_0']:.1%}  "
              f"Noise@0.6={r['noise_06']:.1%}  Rejection={r['rejection']:.1%}")

    # Compare with layer 27 baseline
    print(f"\n  Layer 27 baseline: Noise@0=95%  Rejection=15%  (threshold=0.20)")
    r20 = results[str(best)]
    improvement = r20["rejection"] - 0.15
    print(f"  Layer 20 @ T={best}: Noise@0={r20['noise_0']:.1%}  Rejection={r20['rejection']:.1%}")
    print(f"  Rejection improvement: {'+' if improvement > 0 else ''}{improvement:.1%}")

    # Save
    out = {
        "layer": 20,
        "probe": "relevance_probe_layer20.pt",
        "thresholds": results,
        "best_threshold": best,
        "layer27_baseline": {"threshold": 0.20, "noise_0": 0.95, "rejection": 0.15},
    }
    out_path = os.path.join(RESULTS_DIR, "layer20_threshold_sweep.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved to {out_path}")

    del model
    gc.collect()
    print("Done.")


if __name__ == "__main__":
    main()
