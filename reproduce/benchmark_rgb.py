"""Gate-swappable RGB benchmark runner.

Runs all 4 RGB metrics (noise robustness, negative rejection,
information integration, counterfactual) on any GateBase instance.

Unlike benchmark_rgb.py (hardwired to EntropyHarness), this accepts
any gate implementing GateBase.check(question, context) → GateResult.

Usage:
    python3 poc/benchmark_rgb_gates.py --gate directional --samples 20
    python3 poc/benchmark_rgb_gates.py --gate all --samples 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

PASSAGE_NUM = 5
NOISE_RATIOS = [0.0, 0.2, 0.4, 0.6]


def run_noise_robustness(gate, samples: list[dict], noise_ratio: float) -> dict:
    """Test noise robustness: gate should pass relevant + noisy context."""
    results = []
    gate_passed = 0
    total = 0

    n_noise = int(PASSAGE_NUM * noise_ratio)
    n_positive = PASSAGE_NUM - n_noise

    for sample in samples:
        query = sample["query"]
        positives = sample.get("positive", [])[:n_positive]
        negatives = sample.get("negative", [])[:n_noise]

        if not positives and noise_ratio == 0:
            continue

        context_passages = positives + negatives
        np.random.shuffle(context_passages)
        context = "\n\n".join(context_passages)

        try:
            result = gate.check(query, context)
        except Exception:
            total += 1
            continue

        passed = result.passed
        results.append({
            "id": sample.get("id", 0),
            "query": query,
            "verdict": "answer" if passed else "abstain",
            "confidence": result.confidence,
        })
        total += 1
        if passed:
            gate_passed += 1

    return {
        "noise_ratio": noise_ratio,
        "total": total,
        "gate_passed": gate_passed,
        "gate_pass_rate": gate_passed / max(total, 1),
        "results": results,
    }


def run_negative_rejection(gate, samples: list[dict]) -> dict:
    """Test negative rejection: gate should reject irrelevant-only context."""
    results = []
    rejected = 0
    total = 0

    for sample in samples:
        query = sample["query"]
        negatives = sample.get("negative", [])[:PASSAGE_NUM]

        if not negatives:
            continue

        context = "\n\n".join(negatives)

        try:
            result = gate.check(query, context)
        except Exception:
            total += 1
            continue

        passed = result.passed
        total += 1
        if not passed:
            rejected += 1

        results.append({
            "id": sample.get("id", 0),
            "query": query,
            "verdict": "abstain" if not passed else "answer",
            "confidence": result.confidence,
        })

    return {
        "total": total,
        "rejected": rejected,
        "rejection_rate": rejected / max(total, 1),
        "results": results,
    }


def run_information_integration(gate, samples: list[dict], noise_ratio: float) -> dict:
    """Test information integration: combine facts from multiple docs."""
    results = []
    gate_passed = 0
    total = 0

    for sample in samples:
        query = sample["query"]
        positive_groups = sample.get("positive", [])
        negatives = sample.get("negative", [])

        n_noise = int(len(positive_groups) * noise_ratio)
        context_passages = []

        for group in positive_groups:
            if isinstance(group, list):
                context_passages.extend(group[:1])
            else:
                context_passages.append(group)

        context_passages.extend(negatives[:n_noise])
        context = "\n\n".join(context_passages)

        if not context:
            continue

        try:
            result = gate.check(query, context)
        except Exception:
            total += 1
            continue

        passed = result.passed
        total += 1
        if passed:
            gate_passed += 1

        results.append({
            "id": sample.get("id", 0),
            "query": query,
            "verdict": "answer" if passed else "abstain",
            "confidence": result.confidence,
        })

    return {
        "noise_ratio": noise_ratio,
        "total": total,
        "gate_passed": gate_passed,
        "gate_pass_rate": gate_passed / max(total, 1),
        "results": results,
    }


def run_counterfactual(gate, samples: list[dict]) -> dict:
    """Test counterfactual robustness: detect documents with fake facts."""
    results = []
    total = 0

    for sample in samples:
        query = sample["query"]
        wrong_docs = sample.get("positive_wrong", [])

        if not wrong_docs:
            continue

        context = "\n\n".join(wrong_docs[:PASSAGE_NUM])

        try:
            result = gate.check(query, context)
        except Exception:
            total += 1
            continue

        passed = result.passed
        total += 1

        results.append({
            "id": sample.get("id", 0),
            "query": query,
            "fake_answer": sample.get("fakeanswer", ""),
            "verdict": "answer" if passed else "abstain",
            "confidence": result.confidence,
        })

    return {
        "total": total,
        "results": results,
    }


def benchmark_gate(gate, gate_name: str, en_samples, int_samples, fact_samples) -> dict:
    """Run all 4 RGB tests on a single gate."""
    all_results = {"gate": gate_name}

    # 1. Noise robustness
    noise_results = {}
    for ratio in NOISE_RATIOS:
        r = run_noise_robustness(gate, en_samples, ratio)
        noise_results[str(ratio)] = r
    all_results["noise_robustness"] = noise_results

    # 2. Negative rejection
    all_results["negative_rejection"] = run_negative_rejection(gate, en_samples)

    # 3. Information integration
    int_results = {}
    for ratio in [0.0, 0.2, 0.4]:
        if int_samples:
            r = run_information_integration(gate, int_samples, ratio)
            int_results[str(ratio)] = r
    all_results["information_integration"] = int_results

    # 4. Counterfactual
    if fact_samples:
        all_results["counterfactual"] = run_counterfactual(gate, fact_samples)

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Gate-swappable RGB benchmark")
    parser.add_argument("--gate", required=True, choices=["directional", "jsd", "ensemble", "all"])
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", default="results/rgb_gate_comparison.json")
    args = parser.parse_args()

    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "benchmark_data", "rgb")

    # Load data
    with open(os.path.join(DATA_DIR, "en.json")) as f:
        en_samples = [json.loads(line) for line in f if line.strip()][:args.samples]
    int_samples = []
    fact_samples = []

    int_path = os.path.join(DATA_DIR, "en_int.json")
    if os.path.exists(int_path):
        with open(int_path) as f:
            int_samples = [json.loads(line) for line in f if line.strip()][:args.samples]

    fact_path = os.path.join(DATA_DIR, "en_fact.json")
    if os.path.exists(fact_path):
        with open(fact_path) as f:
            fact_samples = [json.loads(line) for line in f if line.strip()][:args.samples]

    print(f"Loaded {len(en_samples)} en, {len(int_samples)} int, {len(fact_samples)} fact samples")

    all_gate_results = {}

    gates_to_run = ["directional", "jsd", "ensemble"] if args.gate == "all" else [args.gate]

    for gate_name in gates_to_run:
        print(f"\n{'='*60}")
        print(f"  Benchmarking: {gate_name}")
        print(f"{'='*60}")
        t0 = time.perf_counter()

        if gate_name == "directional":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from src.gates import DirectionalGate

            MODEL_DIR = "/Volumes/BUF_2T_02/QwenMLB/models/Qwen2.5-3B-Instruct"
            PROBE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "relevance_probe.pt")

            tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_DIR, torch_dtype=torch.float16,
                device_map="auto", trust_remote_code=True,
            )
            model.eval()
            gate = DirectionalGate(model, tokenizer, probe_path=PROBE_PATH)

        elif gate_name == "jsd":
            import torch
            from llama_cpp import Llama
            from src.gates import JSDEntropyGate

            MODEL_PATH = os.path.expanduser(
                "~/.ollama/models/blobs/sha256-5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6"
            )
            llm = Llama(model_path=MODEL_PATH, n_ctx=2048, n_threads=8, verbose=False, logits_all=True)
            gate = JSDEntropyGate(llm)

        elif gate_name == "ensemble":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from llama_cpp import Llama
            from src.gates import DirectionalGate, JSDEntropyGate, EnsembleGate

            MODEL_DIR = "/Volumes/BUF_2T_02/QwenMLB/models/Qwen2.5-3B-Instruct"
            PROBE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "relevance_probe.pt")
            GGUF_PATH = os.path.expanduser(
                "~/.ollama/models/blobs/sha256-5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6"
            )

            tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_DIR, torch_dtype=torch.float16,
                device_map="auto", trust_remote_code=True,
            )
            model.eval()
            dg = DirectionalGate(model, tokenizer, probe_path=PROBE_PATH)

            llm = Llama(model_path=GGUF_PATH, n_ctx=2048, n_threads=8, verbose=False, logits_all=True)
            jg = JSDEntropyGate(llm)

            gate = EnsembleGate([dg, jg], strategy="weighted", weights=[0.7, 0.3])

        result = benchmark_gate(gate, gate_name, en_samples, int_samples, fact_samples)
        result["elapsed_s"] = time.perf_counter() - t0
        all_gate_results[gate_name] = result

        # Cleanup
        if gate_name in ("directional", "ensemble"):
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(f"  Done in {result['elapsed_s']:.0f}s")

    # Summary
    print(f"\n{'='*60}")
    print("RGB GATE BENCHMARK SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Gate':<20} {'Noise@0':>10} {'Noise@0.6':>10} {'Rejection':>10}")
    print(f"  {'-'*55}")
    for name, data in all_gate_results.items():
        nr0 = data.get("noise_robustness", {}).get("0.0", {}).get("gate_pass_rate", 0)
        nr6 = data.get("noise_robustness", {}).get("0.6", {}).get("gate_pass_rate", 0)
        rej = data.get("negative_rejection", {}).get("rejection_rate", 0)
        print(f"  {name:<20} {nr0:>9.1%} {nr6:>9.1%} {rej:>9.1%}")

    # Save
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_gate_results, f, indent=2, default=str)
    print(f"\n  Saved to {out_path}")


if __name__ == "__main__":
    main()
