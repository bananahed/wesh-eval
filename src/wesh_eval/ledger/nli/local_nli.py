"""Local NLI/grounding classifier — extra: [grounding] (spec 03 §2.4).

A small discriminative entailment model run locally and greedily (deterministic).
Its output is a SUGGESTION only; it can never gate a run. Requires transformers +
torch (the [grounding] extra). Importing without the extra raises ImportError,
which base.get_classifier() swallows so the layer no-ops.
"""

from __future__ import annotations

# Default: a compact MNLI model. User-overridable via config.grounding.nli_model.
_DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

# NLI label -> our vocabulary.
_LABEL_MAP = {
    "entailment": "supported",
    "neutral": "unsupported",
    "contradiction": "contradicted",
}


class LocalNLI:
    def __init__(self, model: str | None = None) -> None:
        from transformers import (  # noqa: F401  (import-time dep check)
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )
        import torch  # noqa: F401

        name = model or _DEFAULT_MODEL
        self._tok = AutoTokenizer.from_pretrained(name)
        self._model = AutoModelForSequenceClassification.from_pretrained(name)
        self._model.eval()
        self._torch = torch

    def classify(self, evidence: str, claim: str) -> tuple[str, float]:
        torch = self._torch
        inputs = self._tok(
            evidence, claim, return_tensors="pt", truncation=True, max_length=512
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1)
        idx = int(torch.argmax(probs).item())
        raw_label = self._model.config.id2label[idx].lower()
        label = _LABEL_MAP.get(raw_label, "unsupported")
        return label, float(probs[idx].item())
