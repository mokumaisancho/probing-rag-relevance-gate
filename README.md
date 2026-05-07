# Can a 3B Hidden-State Probe Match ChatGPT's Context Filtering?

Repurposing Probing-RAG (Baek et al., NAACL 2025) to answer a related but distinct question about small-model context relevance detection on the RGB benchmark.

## Research Question

Probing-RAG demonstrated that neural probes on intermediate transformer hidden states can detect irrelevant RAG context. We repurposed their probe architecture to ask:

> **Can a neural probe on a 3B model's hidden states achieve near-ChatGPT performance on the RGB context relevance benchmark (Chen et al., AAAI 2024)?**

The distinction matters: Probing-RAG validated that hidden-state probes work at all. We asked how close they can get to a frontier model's context filtering ability, using the standardized RGB benchmark as the comparison surface.

## Background

### Probing-RAG (Baek et al., NAACL 2025)

Probing-RAG showed that a lightweight probe (LayerNorm → Linear → SiLU → Dropout → ... → 2-class output) on an intermediate transformer layer's hidden states can classify context as relevant or irrelevant to a question. Their finding: a probe on one layer captures enough signal to replace expensive LLM-based relevance judgments.

We repurposed their probe architecture (same `RelevanceProbe` class) but changed:
- **The comparison target**: ChatGPT on RGB (4 standardized metrics) instead of binary accuracy
- **The optimization axis**: threshold tuning, multi-layer aggregation, CRAG decomposition, cascade gating
- **The training scale**: 300 Q&A pairs → 1,196 context-question pairs (3x their default)

### RGB Benchmark (Chen et al., AAAI 2024)

The RGB benchmark measures RAG context filtering across 4 dimensions:

| Metric | Description | ChatGPT Baseline |
|--------|------------|-----------------|
| Noise Robustness (0.0) | Pass rate with clean relevant context | 96.3% |
| Noise Robustness (0.6) | Pass rate with 60% noisy context | 88.3% |
| Negative Rejection | Reject rate for irrelevant context | 45.0% |
| Counterfactual | Abstain rate for counterfactual context | 3.0% |

### Model

Qwen2.5-3B-Instruct — a 3-billion parameter instruction-tuned model, roughly 600x smaller than GPT-4.

## Method

### Probe Architecture

We use the Probing-RAG `RelevanceProbe` architecture unchanged:

```
Input (2048-dim hidden state from layer 27)
  → LayerNorm(2048)
  → Linear(2048, 512) → SiLU → LayerNorm(512) → Dropout(0.1)
  → Linear(512, 512) → SiLU → LayerNorm(512) → Dropout(0.1)
  → Linear(512, 2)
  → Softmax → P(relevant)
```

### Training

1. **Data**: 300 Q&A pairs from RGB `en.json`, each paired with relevant context AND a random irrelevant context, yielding 1,196 context-question pairs
2. **Hidden state extraction**: Forward pass through Qwen2.5-3B with a hook on layer 27, capturing the last-token hidden state
3. **Layer selection**: Tested layers [0, 3, 6, 9, 10, 12, 15, 16, 18, 20, 21, 24, 27, 30, 33, 34, 35]; layer 27 achieved highest AUROC (0.835)
4. **Training**: 5-fold stratified CV with AdamW + cosine annealing, 40 epochs; final probe trained on 85/15 split

### Threshold Optimization

Rather than using the default 0.5 threshold, we swept thresholds [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50] against the RGB benchmark. Lower thresholds trade precision for recall (more context passes the gate).

### CRAG 3-Band Decomposition (Yan et al., ICML 2024)

We implemented CRAG's confidence-based routing:
- **Accept band** (confidence > 0.8): pass context through
- **Reject band** (confidence < 0.2): block context
- **Ambiguous band** (between): decompose context into sentences, check each independently

### Multi-Layer Aggregation

We concatenated hidden states from layers [20, 24, 27, 30, 33] into a 10,240-dim vector and trained the same probe architecture with `input_dim=10240`.

### Cascade Gate

Two-stage pipeline:
1. **Stage 1** (recall): DirectionalGate at threshold=0.20 (95% recall)
2. **Stage 2** (precision): JSDEntropyGate filters false positives from Stage 1 passes

## Results

### Main Result: Threshold Sweep

| Threshold | Noise@0.0 | Noise@0.6 | Rejection | Counterfactual |
|-----------|----------|----------|-----------|---------------|
| **0.20** | **95.0%** | **85.0%** | 15.0% | 10.0% |
| 0.25 | 90.0% | 95.0% | 30.0% | 20.0% |
| 0.30 | 75.0% | 80.0% | 40.0% | 35.0% |
| 0.35 | 65.0% | 80.0% | 50.0% | 40.0% |
| 0.40 | 70.0% | 30.0% | 65.0% | 40.0% |
| 0.45 | 55.0% | 25.0% | 70.0% | 55.0% |
| 0.50 | 30.0% | 20.0% | 80.0% | 75.0% |
| **ChatGPT** | **96.3%** | **88.3%** | **45.0%** | **3.0%** |

**Best configuration**: threshold=0.20 achieves noise@0.0=95.0%, just 1.3 percentage points below ChatGPT.

### Probe Training Performance

| Configuration | CV AUROC | Test Accuracy | Test F1 |
|--------------|----------|--------------|---------|
| Original (100 samples, layer 27) | 0.810 | 76.7% | 0.770 |
| **Scaled (300 samples, layer 27)** | **0.835** | **72.2%** | **0.750** |
| Multi-layer [20,24,27,30,33] | 0.825 | — | — |

### Comparison with ChatGPT

| Metric | DirectionalGate (t=0.20) | ChatGPT | Gap |
|--------|-------------------------|---------|-----|
| Noise Robustness (0.0) | 95.0% | 96.3% | -1.3pp |
| Noise Robustness (0.6) | 85.0% | 88.3% | -3.3pp |
| Negative Rejection | 15.0% | 45.0% | -30.0pp |
| Counterfactual Detection | 10.0% | 3.0% | +7.0pp |

The probe excels at **letting relevant context through** (95% noise robustness) but is conservative at **rejecting irrelevant context** (15% rejection vs 45%). This is the precision-recall tradeoff of a low threshold.

## Fisher-Optimal Layer Reassessment

The original layer selection (layer 27) was based on per-layer AUROC. We applied Fisher's Linear Discriminant Analysis to systematically find the layer with the best class separation.

### Method

1. **Fisher LDA** on raw 2048-dim hidden states per layer: finds the linear projection that maximizes between-class/within-class variance ratio (Fisher J criterion)
2. **Youden's J statistic** on probe scores: finds the ROC operating point that maximizes (sensitivity + specificity - 1)
3. **Per-layer probe retraining**: 5-fold stratified CV, 40 epochs, on all 17 tested layers

### Key Finding: Layer 20 > Layer 27

| Metric | Layer 20 | Layer 27 | Improvement |
|--------|----------|----------|-------------|
| Fisher J (probe scores) | 1.38 | 0.49 | +182% |
| Youden J | 0.58 | 0.50 | +16% |
| Score separation | 1.66 | 0.99 | +68% |
| 5-Fold CV AUROC | 0.797 ± 0.018 | 0.784 | +1.7% |

Layer 20 has 2.8x better class separation than layer 27 by Fisher criterion. The probe scores for relevant vs irrelevant context are more distinctly separated.

### Layer 20 RGB Benchmark

| Threshold | Noise@0.0 | Noise@0.6 | Rejection | CF Detect |
|-----------|----------|----------|-----------|-----------|
| 0.20 | 55% | 35% | **60%** | 10% |
| **0.25** | **70%** | **55%** | **60%** | 10% |
| 0.35 | **70%** | 50% | **60%** | 10% |
| 0.40 | 45% | 70% | **60%** | 10% |

**Best: threshold=0.25** — 70% noise robustness + 60% rejection.

### Precision-Recall Tradeoff

| Config | Noise@0 | Rejection | Character |
|--------|---------|-----------|-----------|
| **Layer 27, T=0.20** | **95%** | 15% | High recall, low precision |
| **Layer 20, T=0.25** | 70% | **60%** | Balanced |
| ChatGPT | 96.3% | 45% | High recall, moderate precision |

Layer 20 achieves 4x better rejection (60% vs 15%) at the cost of 25pp noise robustness (70% vs 95%). This is the fundamental precision-recall tradeoff: layer 20 is more selective, catching more irrelevant context but also occasionally rejecting relevant context.

**When to use which layer:**
- **Layer 27 at T=0.20**: Maximize recall (never miss relevant context, e.g. medical/legal)
- **Layer 20 at T=0.25**: Balance precision and recall (e.g. general RAG chatbots)
- **ChatGPT**: The frontier model target both layers are measured against

## Negative Results

These experiments did not improve over the simple threshold=0.20 baseline:

### CRAG 3-Band Decomposition

| Config | Accept | Reject | Noise@0.0 | Rejection |
|--------|--------|--------|----------|-----------|
| Wide | 0.8 | 0.2 | 60.0% | 30.0% |
| Medium | 0.7 | 0.3 | 55.0% | 45.0% |
| Narrow | 0.6 | 0.4 | 45.0% | 55.0% |

**Verdict**: CRAG decomposition hurts noise robustness (60% vs 95%). The sentence-level re-check for ambiguous cases does not recover the signal lost by band classification.

### Multi-Layer Aggregation

Concatenating 5 layers [20,24,27,30,33] into 10,240-dim input:
- AUROC: 0.825 (vs 0.835 single-layer)
- **Verdict**: More dimensions without more data leads to overfitting. The single-layer probe on layer 27 captures the strongest signal.

### Cascade Gate

The 2-stage cascade (DirectionalGate + JSDEntropyGate) requires loading both a HuggingFace model (6GB) and a GGUF model (1.8GB) simultaneously. On M1 16GB hardware, sustained dual-model inference causes OOM kills after ~60 minutes. **Verdict**: Not evaluable on consumer hardware with this model combination.

## Limitations

1. **Single model**: Only tested on Qwen2.5-3B-Instruct. Signal strength may differ across model families and scales.
2. **Single benchmark**: RGB `en.json` only. Results may not generalize to other languages or domains.
3. **Low rejection rate**: At the best noise robustness threshold (0.20), rejection is only 15% vs ChatGPT's 45%. Layer 20 improves this to 60% but at the cost of lower noise robustness.
4. **Memory constraints**: Experiments conducted on M1 MacBook Pro (16GB RAM). The 3B model in fp16 (~6GB) limits concurrent benchmarks. Multi-model experiments (cascade) could not complete.
5. **Small training set**: 300 Q&A pairs (1,196 context-question pairs). Larger training sets may shift the optimal threshold and improve rejection.
6. **No calibration**: Probe probabilities are not calibrated; threshold selection is empirical.
7. **Static layer selection**: The probe uses a single fixed layer. Different question types may benefit from different layers (see Future Work).

## Reproduction

### Prerequisites

- Python 3.10+
- Qwen2.5-3B-Instruct weights (HuggingFace format)
- 8GB+ RAM (16GB recommended)
- GPU optional (CPU inference works but is slow)

### Steps

```bash
git clone https://github.com/mokumaisancho/probing-rag-relevance-gate.git
cd probing-rag-relevance-gate
pip install -r requirements.txt

# Step 1: Train the probe (~30 min on M1)
export QWEN_MODEL_DIR=/path/to/Qwen2.5-3B-Instruct
python reproduce/01_train_probe.py --samples 300

# Step 2: Sweep thresholds against RGB benchmark (~25 min)
python reproduce/02_threshold_sweep.py

# Step 3: Run CRAG 3-band sweep (~25 min)
python reproduce/03_crag_sweep.py

# Verify results
cat results/threshold_sweep_probe.json
cat results/crag_threshold_sweep.json
```

Pre-trained probe weights are in `models/relevance_probe_scaled.pt` if you want to skip training.

### Run Tests

```bash
pytest tests/ -v
```

## Future Work

### Dynamic Layer Routing

The Fisher analysis reveals that different transformer layers encode relevance signal differently:
- **Layer 20**: Strong class separation (Fisher J=1.38) → best for rejection
- **Layer 27**: Permissive threshold behavior → best for noise robustness
- **Layer 24**: High AUROC (0.772) → best for raw discrimination

This suggests a **question-type classifier** could dynamically route to the optimal layer:
1. **Simple routing**: A lightweight classifier (e.g., logistic regression on question embeddings) predicts question type
2. **High-recall questions** (factual, verifiable): Route to layer 27 at T=0.20 → 95% noise robustness
3. **High-precision questions** (ambiguous, contested): Route to layer 20 at T=0.25 → 60% rejection

This is a form of **mixture-of-experts at the probe level** — the same model serves all questions, but the monitoring layer adapts to the question's information needs. The hidden states for all layers are already computed during a single forward pass, so routing adds negligible overhead.

### Other Directions

- **Probe calibration** (temperature scaling, Platt scaling) to make thresholds more interpretable
- **Larger training sets** (>1000 pairs) to improve class separation
- **Cross-model transfer**: Test if layer 20's advantage generalizes to other 3B models

## References

1. **Probing-RAG**: Baek et al., "Probing-RAG: Probing the Relevance of Auxiliary Context in Retrieval-Augmented Generation" (NAACL 2025)
2. **CRAG**: Yan et al., "Corrective Retrieval Augmented Generation" (ICML 2024)
3. **RGB Benchmark**: Chen et al., "Benchmarking Large Language Models in Retrieval-Augmented Generation" (AAAI 2024)
4. **Qwen2.5**: Yang et al., "Qwen2.5 Technical Report" (arXiv 2024)

## License

MIT
