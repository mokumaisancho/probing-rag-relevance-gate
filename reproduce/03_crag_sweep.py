"""CRAG 3-band threshold sweep on RGB benchmark.

Sweeps 3 band configurations across 20 RGB samples and measures
noise robustness, negative rejection, and counterfactual metrics.

Configs:
    wide:   accept=0.8, reject=0.2
    medium: accept=0.7, reject=0.3
    narrow: accept=0.6, reject=0.4

Usage:
    python3 poc/crag_probe.py
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.gates import DirectionalGate
from reproduce.benchmark_rgb_gates import (
    run_counterfactual,
    run_negative_rejection,
    run_noise_robustness,
)

MODEL_PATH = os.environ.get("QWEN_MODEL_DIR", "/tmp/qwen_model")
PROBE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "models", "relevance_probe_scaled.pt"
)
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "benchmark_data", "rgb"
)
RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "results", "crag_threshold_sweep.json"
)
N_SAMPLES = 20

CONFIGS = [
    {"accept": 0.8, "reject": 0.2, "name": "wide"},
    {"accept": 0.7, "reject": 0.3, "name": "medium"},
    {"accept": 0.6, "reject": 0.4, "name": "narrow"},
]


def main() -> None:
    # Load data
    with open(os.path.join(DATA_DIR, "en.json")) as f:
        samples = [json.loads(line) for line in f if line.strip()][:N_SAMPLES]
    print(f"Loaded {len(samples)} RGB samples")

    # Load model once
    print(f"Loading model from {MODEL_PATH} ...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        offload_folder="offload",
        trust_remote_code=True,
    )
    model.eval()
    print(f"Model loaded in {time.perf_counter() - t0:.1f}s")

    results = {}
    for cfg in CONFIGS:
        name = cfg["name"]
        print(f"\n{'=' * 50}")
        print(f"  Config: {name} (accept={cfg['accept']}, reject={cfg['reject']})")
        print(f"{'=' * 50}")

        t_start = time.perf_counter()
        gate = DirectionalGate(
            model,
            tokenizer,
            probe_path=PROBE_PATH,
            accept_threshold=cfg["accept"],
            reject_threshold=cfg["reject"],
        )

        noise0 = run_noise_robustness(gate, samples, noise_ratio=0.0)
        noise06 = run_noise_robustness(gate, samples, noise_ratio=0.6)
        rej = run_negative_rejection(gate, samples)
        cf = run_counterfactual(gate, samples)

        elapsed = time.perf_counter() - t_start
        results[name] = {
            "config": cfg,
            "noise_0": noise0,
            "noise_06": noise06,
            "rejection": rej,
            "counterfactual": cf,
            "elapsed_s": round(elapsed, 1),
        }

        print(f"  noise@0.0:    {noise0['gate_pass_rate']:.1%}")
        print(f"  noise@0.6:    {noise06['gate_pass_rate']:.1%}")
        print(f"  rejection:    {rej['rejection_rate']:.1%}")
        print(f"  elapsed:      {elapsed:.1f}s")

        del gate

    # Summary table
    print(f"\n{'=' * 60}")
    print("CRAG THRESHOLD SWEEP SUMMARY")
    print(f"{'=' * 60}")
    print(f"  {'Config':<10} {'Noise@0':>10} {'Noise@0.6':>10} {'Rejection':>10}")
    print(f"  {'-' * 45}")
    for name, data in results.items():
        n0 = data["noise_0"]["gate_pass_rate"]
        n6 = data["noise_06"]["gate_pass_rate"]
        rj = data["rejection"]["rejection_rate"]
        print(f"  {name:<10} {n0:>9.1%} {n6:>9.1%} {rj:>9.1%}")

    # Find best config by noise@0.0
    best_name = max(results, key=lambda k: results[k]["noise_0"]["gate_pass_rate"])
    best_noise0 = results[best_name]["noise_0"]["gate_pass_rate"]
    print(f"\n  Best config: {best_name} (noise@0.0 = {best_noise0:.1%})")

    # Save
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved to {RESULTS_PATH}")

    # Cleanup
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
