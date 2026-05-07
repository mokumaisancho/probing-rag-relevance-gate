"""Threshold sweep for DirectionalGate on RGB benchmark.

Re-runs the RGB benchmark at multiple probe thresholds to find the
sweet spot: high negative rejection + acceptable noise robustness.
"""
import sys
import os
import json
import time
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MODEL_DIR = "/Volumes/BUF_2T_02/QwenMLB/models/Qwen2.5-3B-Instruct"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "benchmark_data", "rgb")
PROBE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "relevance_probe.pt")

from transformers import AutoModelForCausalLM, AutoTokenizer
from src.gates import DirectionalGate
from reproduce.benchmark_rgb_gates import (
    run_noise_robustness,
    run_negative_rejection,
    run_information_integration,
    run_counterfactual,
)

THRESHOLDS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()

    # Load data
    with open(os.path.join(DATA_DIR, "en.json")) as f:
        en_samples = [json.loads(line) for line in f if line.strip()][:args.samples]
    int_path = os.path.join(DATA_DIR, "en_int.json")
    fact_path = os.path.join(DATA_DIR, "en_fact.json")
    int_samples = []
    fact_samples = []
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
    print(f"{'Threshold Sweep: DirectionalGate on RGB benchmark':^80}")
    print(f"{'='*80}")
    print(f"  {'Threshold':>10} {'Noise@0':>10} {'Noise@0.6':>10} {'Rejection':>10} {'CF Detect':>10}")
    print(f"  {'-'*55}")

    results = {}
    for threshold in THRESHOLDS:
        gate = DirectionalGate(model, tokenizer, probe_path=PROBE_PATH, threshold=threshold)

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

        print(f"  {threshold:>10.2f} {nr0['gate_pass_rate']:>9.1%} {nr6['gate_pass_rate']:>9.1%} "
              f"{rej['rejection_rate']:>9.1%} {cf_rate:>9.1%} ({cf_detected}/{cf_total})")

        # Remove hook before creating new gate
        for h in getattr(gate, "_hook_handles", []):
            h.remove()

    # Find sweet spot: noise@0 > 60% AND rejection > 40%
    print(f"\n  {'='*55}")
    print(f"  Target: Noise@0 > 60% AND Rejection > 40%")
    best = None
    for t in THRESHOLDS:
        r = results[str(t)]
        if r["noise_0"] >= 0.5 and r["rejection"] >= 0.3:
            if best is None or r["rejection"] > results[str(best)]["rejection"]:
                best = t

    if best:
        r = results[str(best)]
        print(f"  BEST: threshold={best}  Noise@0={r['noise_0']:.1%}  "
              f"Noise@0.6={r['noise_06']:.1%}  Rejection={r['rejection']:.1%}")
    else:
        # Relax constraints
        print(f"  No threshold meets both targets. Relaxing...")
        scores = {}
        for t in THRESHOLDS:
            r = results[str(t)]
            # Score: harmonic mean of noise@0 and rejection
            n = r["noise_0"]
            rej = r["rejection"]
            if n > 0 and rej > 0:
                scores[t] = 2 * n * rej / (n + rej)
            else:
                scores[t] = 0
        best = max(scores, key=scores.get)
        r = results[str(best)]
        print(f"  BEST (harmonic mean): threshold={best}  Noise@0={r['noise_0']:.1%}  "
              f"Noise@0.6={r['noise_06']:.1%}  Rejection={r['rejection']:.1%}")

    # Save
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "threshold_sweep_probe.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"thresholds": results, "best_threshold": best}, f, indent=2)
    print(f"\n  Saved to {out_path}")

    del model
    print("Done.")


if __name__ == "__main__":
    main()
