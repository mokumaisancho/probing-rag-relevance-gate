"""DirectionalGate — neural probe on intermediate transformer hidden states.

Uses a trained RelevanceProbe (Probing-RAG architecture, NAACL 2025) on layer 27
hidden states from Qwen2.5-3B to classify context relevance. Achieves 81.7% test
accuracy (AUROC 0.872) vs 49.1% for Fisher LDA.

Implements CRAG 3-band threshold (Yan 2024, ICML):
- confidence > accept_threshold -> ACCEPT (relevant)
- confidence < reject_threshold -> REJECT (irrelevant)
- between (AMBIGUOUS) -> decompose into sentences, check each independently

Pipeline: text → forward hook on layer 27 → hidden_state[−1] → RelevanceProbe → relevance
"""
from __future__ import annotations

import re

import torch
import torch.nn as nn

from .base import GateBase, GateResult


class RelevanceProbe(nn.Module):
    """ImprovedProbe from Probing-RAG (Baek et al., NAACL 2025)."""

    def __init__(self, input_dim: int = 2048, hidden_dim: int = 512):
        super().__init__()
        self.ln_input = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 2)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(0.1)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        x = self.ln_input(x)
        x = self.act(self.fc1(x))
        x = self.ln1(x)
        x = self.drop(x)
        x = self.act(self.fc2(x))
        x = self.ln2(x)
        x = self.drop(x)
        return self.fc3(x)


class DirectionalGate(GateBase):
    """Relevance gate using a trained neural probe on hidden states.

    Supports single-layer (layer 27) and multi-layer (layers [20,24,27,30,33])
    probes. Multi-layer is auto-detected from checkpoint input_dim.

    Args:
        model: HuggingFace AutoModelForCausalLM instance.
        tokenizer: HuggingFace AutoTokenizer instance.
        probe_path: Path to saved probe checkpoint.
        layer_idx: Transformer layer to hook (single-layer mode). Default 27.
        threshold: Probability threshold for relevance. Default 0.35.
        accept_threshold: CRAG accept band boundary. Default 0.7.
        reject_threshold: CRAG reject band boundary. Default 0.3.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        probe_path: str = "models/relevance_probe.pt",
        layer_idx: int = 27,
        threshold: float = 0.35,
        accept_threshold: float = 0.7,
        reject_threshold: float = 0.3,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.layer_idx = layer_idx
        self.threshold = threshold
        self.accept_threshold = accept_threshold
        self.reject_threshold = reject_threshold
        self.device = next(model.parameters()).device

        checkpoint = torch.load(probe_path, map_location="cpu", weights_only=False)
        self.probe = RelevanceProbe(input_dim=checkpoint["input_dim"])
        self.probe.load_state_dict(checkpoint["model_state"])
        self.probe.eval()

        # Detect multi-layer mode from checkpoint
        self._target_layers = checkpoint.get("target_layers", None)
        self._multilayer = bool(self._target_layers)

        self._training_metrics = {
            "auroc": checkpoint.get("auroc"),
            "accuracy": checkpoint.get("accuracy"),
            "f1": checkpoint.get("f1"),
            "layer": checkpoint.get("layer"),
        }

        self._hook_handles: list = []
        self._captured_hidden: dict[int, torch.Tensor] = {}
        self._register_hooks()

    def _register_hooks(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

        layers_to_hook = self._target_layers if self._multilayer else [self.layer_idx]

        for lidx in layers_to_hook:
            target_layer = self.model.model.layers[lidx]

            def make_hook(layer_idx):
                def hook_fn(module, input, output):
                    tensor = output[0]
                    if tensor.dim() == 3:
                        self._captured_hidden[layer_idx] = tensor[0, -1, :].detach().cpu().float()
                    else:
                        self._captured_hidden[layer_idx] = tensor[-1, :].detach().cpu().float()
                return hook_fn

            self._hook_handles.append(target_layer.register_forward_hook(make_hook(lidx)))

    def _extract_hidden(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.inference_mode():
            self._captured_hidden.clear()
            self.model(**tokens)

        if self._multilayer:
            # Concatenate target layers in order
            states = [self._captured_hidden[lidx] for lidx in self._target_layers]
            if len(states) == len(self._target_layers):
                return torch.cat(states, dim=0)
            # Fallback: reconstruct from output_hidden_states
            with torch.inference_mode():
                out = self.model(**tokens, output_hidden_states=True)
            states = [out.hidden_states[lidx + 1][0, -1, :].cpu().float() for lidx in self._target_layers]
            return torch.cat(states, dim=0)
        else:
            if self.layer_idx in self._captured_hidden:
                return self._captured_hidden[self.layer_idx]
            # Fallback
            with torch.inference_mode():
                out = self.model(**tokens, output_hidden_states=True)
            return out.hidden_states[self.layer_idx + 1][0, -1, :].cpu().float()

    def _score(self, hidden: torch.Tensor) -> tuple[bool, float, float]:
        """Run probe on hidden state, return (passed, probability, raw_logit)."""
        with torch.no_grad():
            logits = self.probe(hidden.unsqueeze(0))
            probs = torch.softmax(logits, dim=1)
            rel_prob = float(probs[0, 1])
            raw_logit = float(logits[0, 1] - logits[0, 0])
        return rel_prob > self.threshold, rel_prob, raw_logit

    def check(self, question: str, context: str) -> GateResult:
        """Check context relevance using CRAG 3-band threshold.

        Band classification:
            - confidence > accept_threshold -> accept (relevant)
            - confidence < reject_threshold -> reject (irrelevant)
            - between -> ambiguous: decompose into sentences, check each
        """
        text = f"{context}\n\n{question}"
        hidden = self._extract_hidden(text)
        _, prob, raw_logit = self._score(hidden)

        if prob > self.accept_threshold:
            band = "accept"
            passed = True
        elif prob < self.reject_threshold:
            band = "reject"
            passed = False
        else:
            # AMBIGUOUS — decompose and check each sentence independently
            passed, prob, band = self._decompose_and_check(question, context)

        return GateResult(
            passed=passed,
            confidence=prob,
            method="directional_probe",
            raw_scores={
                "probability": prob,
                "logit": raw_logit,
                "layer": self.layer_idx,
                "band": band,
            },
        )

    def _decompose_and_check(
        self, question: str, context: str
    ) -> tuple[bool, float, str]:
        """Split context into sentences, check each independently.

        CRAG decomposition: if ANY sentence passes reject_threshold,
        the entire context is accepted.

        Returns:
            (passed, best_probability, band_name)
        """
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", context)
            if s.strip()
        ]
        if not sentences:
            return False, 0.0, "reject"

        best_prob = 0.0
        for sent in sentences:
            text = f"{sent}\n\n{question}"
            hidden = self._extract_hidden(text)
            _, prob, _ = self._score(hidden)
            best_prob = max(best_prob, prob)
            if prob > self.reject_threshold:
                return True, best_prob, "ambiguous_accept"
        return False, best_prob, "ambiguous_reject"

    def check_batch(self, question: str, contexts: list[str]) -> list[tuple[int, GateResult]]:
        results = []
        for i, ctx in enumerate(contexts):
            result = self.check(question, ctx)
            results.append((i, result))
        results.sort(key=lambda x: x[1].confidence, reverse=True)
        return results

    @property
    def training_metrics(self) -> dict:
        return dict(self._training_metrics)

    def __del__(self):
        for h in getattr(self, "_hook_handles", []):
            h.remove()
