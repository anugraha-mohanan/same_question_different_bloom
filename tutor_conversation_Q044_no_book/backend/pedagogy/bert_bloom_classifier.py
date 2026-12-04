"""
Fine-tuned BERT Bloom's Taxonomy Classifier

Runtime wrapper around the BERT-base models trained in the cognitive-level
studies:

- Study 1 (notebooks/study1_bert_4levels/): 4 levels
  (Remember, Understand, Apply, Analyze). Saved as a raw PyTorch
  state_dict (``best_model.pt``).
- Study 2 (notebooks/study2_bert_6levels/):
  all 6 levels, BT1-BT6. Saved as a Hugging Face model directory
  (``save_pretrained`` output or a Trainer ``checkpoint-*`` folder).

Both formats are accepted. Label names are normalised from whatever the
checkpoint stores (``BT1``, ``Analyse``, ``LABEL_0``, ...) onto
``CognitiveLevel``.

"""

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from backend.pedagogy.bloom_taxonomy_classifier import CognitiveLevel

logger = logging.getLogger(__name__)


# Label order used in both studies (index == class id)
STUDY1_LEVELS = [
    CognitiveLevel.REMEMBER,
    CognitiveLevel.UNDERSTAND,
    CognitiveLevel.APPLY,
    CognitiveLevel.ANALYZE,
]
STUDY2_LEVELS = list(CognitiveLevel)  # Remember -> Create, BT1 -> BT6

_LABEL_ALIASES = {
    "bt1": CognitiveLevel.REMEMBER, "remember": CognitiveLevel.REMEMBER,
    "remembering": CognitiveLevel.REMEMBER,
    "bt2": CognitiveLevel.UNDERSTAND, "understand": CognitiveLevel.UNDERSTAND,
    "understanding": CognitiveLevel.UNDERSTAND,
    "bt3": CognitiveLevel.APPLY, "apply": CognitiveLevel.APPLY,
    "applying": CognitiveLevel.APPLY,
    "bt4": CognitiveLevel.ANALYZE, "analyze": CognitiveLevel.ANALYZE,
    "analyse": CognitiveLevel.ANALYZE, "analyzing": CognitiveLevel.ANALYZE,
    "analysing": CognitiveLevel.ANALYZE,
    "bt5": CognitiveLevel.EVALUATE, "evaluate": CognitiveLevel.EVALUATE,
    "evaluating": CognitiveLevel.EVALUATE,
    "bt6": CognitiveLevel.CREATE, "create": CognitiveLevel.CREATE,
    "creating": CognitiveLevel.CREATE,
}


def parse_level_label(label: str) -> Optional[CognitiveLevel]:
    """
    Map a stored label ('BT2', 'BT2: Understand', 'Analyse', ...) to a level.

    Returns None for generic labels such as 'LABEL_0'.
    """
    key = str(label).strip().lower()
    if key in _LABEL_ALIASES:
        return _LABEL_ALIASES[key]
    # Forms like "BT2: Understand" or "BT4 - Analyse"
    for token in key.replace(":", " ").replace("-", " ").split():
        if token in _LABEL_ALIASES:
            return _LABEL_ALIASES[token]
    return None


@dataclass
class BloomPrediction:
    """
    Prediction from the fine-tuned classifier.

    Attributes:
        level: Predicted cognitive level
        confidence: Softmax probability of the predicted level
        probabilities: Probability per level (only levels the model knows)
        model_name: Which model produced the prediction
        is_confident: Whether confidence >= the configured threshold
    """
    level: CognitiveLevel
    confidence: float
    probabilities: Dict[CognitiveLevel, float] = field(default_factory=dict)
    model_name: str = ""
    is_confident: bool = True

    @property
    def bt_code(self) -> str:
        """Return the BT code (BT1-BT6)."""
        return f"BT{self.level.order}"

    def top_k(self, k: int = 3) -> List[tuple]:
        """Return the k most probable levels as (level, probability)."""
        return sorted(self.probabilities.items(), key=lambda x: -x[1])[:k]

    def to_dict(self) -> Dict:
        """Convert to a JSON-serialisable dictionary."""
        return {
            "level": self.level.value,
            "bt_code": self.bt_code,
            "order": self.level.order,
            "description": self.level.description,
            "confidence": round(self.confidence, 4),
            "is_confident": self.is_confident,
            "model_name": self.model_name,
            "probabilities": {
                lvl.value: round(p, 4) for lvl, p in self.probabilities.items()
            },
        }


class BertBloomClassifier:
    """
    Inference wrapper for the fine-tuned BERT Bloom classifiers.

    The model is loaded lazily on first use so that importing the module
    (and starting the app) stays fast.

    Usage:
        clf = BertBloomClassifier("models/bloom_bert_study2")
        pred = clf.predict("Compare quicksort and mergesort time complexity.")
        pred.level, pred.confidence
    """

    def __init__(
        self,
        model_path: str,
        base_model: str = "bert-base-uncased",
        max_length: int = 128,
        device: str = "auto",
        min_confidence: float = 0.5,
        levels: Optional[Sequence[CognitiveLevel]] = None,
        model_name: Optional[str] = None,
    ):
        """
        Initialize the classifier.

        Args:
            model_path: Hugging Face model directory, or a ``.pt`` state_dict
                file (Study 1 format)
            base_model: Base checkpoint for the tokenizer/config when the
                model path does not contain them
            max_length: Max token length (Study 2: 128, Study 1: 256)
            device: 'auto', 'cpu' or 'cuda'
            min_confidence: Threshold below which a prediction is flagged
                as not confident
            levels: Class-id -> level order, used only when the checkpoint
                stores generic labels (LABEL_0, ...). Inferred from the
                number of classes if omitted.
            model_name: Display name (defaults to the folder/file name)
        """
        self.model_path = Path(model_path)
        self.base_model = base_model
        self.max_length = max_length
        self.device_pref = device
        self.min_confidence = min_confidence
        self._levels_override = list(levels) if levels else None
        self.model_name = model_name or self.model_path.stem

        self._model = None
        self._tokenizer = None
        self._device = None
        self._id2level: Dict[int, CognitiveLevel] = {}
        self._lock = threading.Lock()

    # ============ Loading ============

    def is_available(self) -> bool:
        """Check that the weights exist and torch/transformers import."""
        if not self.model_path.exists():
            return False
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False
        return True

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def levels(self) -> List[CognitiveLevel]:
        """Levels this model can predict, in class-id order."""
        self.load()
        return [self._id2level[i] for i in sorted(self._id2level)]

    def load(self):
        """Load tokenizer and model (idempotent, thread-safe)."""
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Bloom classifier weights not found at '{self.model_path}'"
                )

            import torch
            from transformers import (
                AutoConfig,
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
            from transformers.utils import logging as hf_logging

            hf_logging.disable_progress_bar()

            if self.device_pref == "auto":
                self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self._device = torch.device(self.device_pref)

            if self.model_path.is_dir():
                model = AutoModelForSequenceClassification.from_pretrained(
                    str(self.model_path)
                )
                tok_source = (
                    str(self.model_path)
                    if (self.model_path / "tokenizer_config.json").exists()
                    or (self.model_path / "vocab.txt").exists()
                    else self.base_model  # Trainer checkpoints have no tokenizer
                )
            else:
                model = self._load_state_dict_model(
                    torch, AutoConfig, AutoModelForSequenceClassification
                )
                tok_source = self.base_model

            self._tokenizer = AutoTokenizer.from_pretrained(tok_source)
            self._id2level = self._resolve_labels(model.config)

            model.to(self._device)
            model.eval()
            self._model = model

            logger.info(
                "Loaded Bloom classifier '%s' (%d levels) on %s",
                self.model_name, len(self._id2level), self._device,
            )

    def _load_state_dict_model(self, torch, AutoConfig, AutoModelForSequenceClassification):
        """Rebuild a Study 1 style model from a raw ``best_model.pt``."""
        state = torch.load(str(self.model_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]

        num_labels = state["classifier.weight"].shape[0]
        levels = self._levels_override or self._default_levels(num_labels)
        config = AutoConfig.from_pretrained(
            self.base_model,
            num_labels=num_labels,
            id2label={i: lvl.value.capitalize() for i, lvl in enumerate(levels)},
            label2id={lvl.value.capitalize(): i for i, lvl in enumerate(levels)},
        )
        model = AutoModelForSequenceClassification.from_config(config)
        missing, unexpected = model.load_state_dict(state, strict=False)
        # position_ids buffers differ between transformers versions; anything
        # else missing means the checkpoint does not match the architecture.
        real_missing = [k for k in missing if not k.endswith("position_ids")]
        if real_missing:
            raise RuntimeError(
                f"Checkpoint '{self.model_path}' is missing weights: {real_missing[:5]}"
            )
        return model

    def _default_levels(self, num_labels: int) -> List[CognitiveLevel]:
        if num_labels == 4:
            return STUDY1_LEVELS
        if num_labels == 6:
            return STUDY2_LEVELS
        raise ValueError(f"Unsupported number of Bloom classes: {num_labels}")

    def _resolve_labels(self, config) -> Dict[int, CognitiveLevel]:
        """Build class-id -> level mapping from the model config."""
        id2label = {int(k): v for k, v in (config.id2label or {}).items()}
        parsed = {i: parse_level_label(lbl) for i, lbl in id2label.items()}
        if id2label and all(parsed.values()):
            return parsed

        # Generic LABEL_n names: fall back to the training order
        levels = self._levels_override or self._default_levels(config.num_labels)
        return {i: lvl for i, lvl in enumerate(levels)}

    # ============ Inference ============

    def predict(self, text: str) -> BloomPrediction:
        """Classify a single question."""
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: List[str], batch_size: int = 32) -> List[BloomPrediction]:
        """Classify several questions."""
        self.load()
        import torch

        predictions: List[BloomPrediction] = []
        for start in range(0, len(texts), batch_size):
            batch = [str(t) for t in texts[start:start + batch_size]]
            enc = self._tokenizer(
                batch,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits, dim=-1).cpu().tolist()

            for row in probs:
                best = max(range(len(row)), key=row.__getitem__)
                confidence = float(row[best])
                predictions.append(BloomPrediction(
                    level=self._id2level[best],
                    confidence=confidence,
                    probabilities={self._id2level[i]: float(p) for i, p in enumerate(row)},
                    model_name=self.model_name,
                    is_confident=confidence >= self.min_confidence,
                ))
        return predictions

    def describe(self) -> Dict:
        """Summary for the UI / health check (does not force loading)."""
        info = {
            "model_name": self.model_name,
            "model_path": str(self.model_path),
            "available": self.is_available(),
            "loaded": self.is_loaded,
        }
        if self.is_loaded:
            info["levels"] = [lvl.value for lvl in self.levels]
            info["device"] = str(self._device)
        meta = self.model_path / "training_info.json"
        if self.model_path.is_dir() and meta.exists():
            try:
                info["training_info"] = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return info


class RuleBasedBloomAdapter:
    """
    Rule-based fallback with the same interface as BertBloomClassifier.

    Used when the fine-tuned weights are missing or torch is not installed.
    """

    def __init__(self, min_confidence: float = 0.5):
        from backend.pedagogy.bloom_taxonomy_classifier import BloomTaxonomyClassifier

        self._clf = BloomTaxonomyClassifier(use_llm=False)
        self.min_confidence = min_confidence
        self.model_name = "rule-based (keywords)"

    def is_available(self) -> bool:
        return True

    @property
    def is_loaded(self) -> bool:
        return True

    @property
    def levels(self) -> List[CognitiveLevel]:
        return STUDY2_LEVELS

    def load(self):
        pass

    def predict(self, text: str) -> BloomPrediction:
        result = self._clf.classify_rule_based(text)
        probabilities = {result.cognitive_level: result.cognitive_confidence}
        probabilities.update({lvl: conf for lvl, conf in result.alternative_levels})
        return BloomPrediction(
            level=result.cognitive_level,
            confidence=result.cognitive_confidence,
            probabilities=probabilities,
            model_name=self.model_name,
            is_confident=result.cognitive_confidence >= self.min_confidence,
        )

    def predict_batch(self, texts: List[str], batch_size: int = 32) -> List[BloomPrediction]:
        return [self.predict(t) for t in texts]

    def describe(self) -> Dict:
        return {"model_name": self.model_name, "available": True, "loaded": True,
                "levels": [lvl.value for lvl in STUDY2_LEVELS]}
