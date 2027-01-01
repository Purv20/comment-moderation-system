import logging
import os
import threading
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

from app.config import (
    CLASSIFIER_MAX_LENGTH,
    CLASSIFIER_MODEL_ID,
    CLASSIFIER_ONNX_FILENAMES,
)

EXPECTED_LABELS = {"safe", "toxic", "spam"}
logger = logging.getLogger(__name__)


class ClassifierError(RuntimeError):
    """Raised when MiniLM model loading or inference fails."""


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities for a 1D logit vector."""
    shifted = logits - np.max(logits)
    exp_values = np.exp(shifted)
    total = np.sum(exp_values)
    if not np.isfinite(total) or total <= 0:
        raise ClassifierError("Softmax normalization produced an invalid sum.")
    return exp_values / total


def _resolve_id2label(model_id: str) -> dict[int, str]:
    """Load and validate the class index-to-label mapping from model config."""
    try:
        config = AutoConfig.from_pretrained(model_id)
    except Exception as exc:
        raise ClassifierError(
            f"Failed to load model config for '{model_id}': {exc}"
        ) from exc

    raw_id2label = getattr(config, "id2label", None)
    if not isinstance(raw_id2label, dict) or not raw_id2label:
        raise ClassifierError(f"Model '{model_id}' config is missing id2label mapping.")

    id2label: dict[int, str] = {}
    for raw_idx, raw_label in raw_id2label.items():
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise ClassifierError(
                f"Invalid class index '{raw_idx}' in id2label for '{model_id}'."
            ) from exc
        id2label[idx] = str(raw_label).strip().lower()

    if set(id2label.values()) != EXPECTED_LABELS or set(id2label.keys()) != {0, 1, 2}:
        raise ClassifierError(
            f"Unexpected id2label mapping for '{model_id}': {id2label}. "
            f"Expected indices {{0, 1, 2}} mapping to {sorted(EXPECTED_LABELS)}."
        )
    return id2label


def _download_onnx_model(model_id: str, candidate_filenames: tuple[str, ...]) -> str:
    """Download or resolve the ONNX model file from Hugging Face Hub."""
    env_filename = os.getenv("CLASSIFIER_ONNX_FILENAME", "").strip()
    filenames = (
        (env_filename, *[name for name in candidate_filenames if name != env_filename])
        if env_filename
        else candidate_filenames
    )

    errors: list[str] = []
    for filename in filenames:
        try:
            path = hf_hub_download(repo_id=model_id, filename=filename)
            logger.info("Resolved ONNX model '%s' file '%s' at %s", model_id, filename, path)
            return path
        except Exception as exc:
            errors.append(f"{filename}: {exc}")

    raise ClassifierError(
        f"Failed to download ONNX model '{model_id}' (tried {', '.join(filenames)}): "
        + "; ".join(errors)
    )


class _MiniLMClassifier:
    """Singleton wrapper around the MiniLM tokenizer and ONNX Runtime session."""

    def __init__(
        self,
        model_id: str = CLASSIFIER_MODEL_ID,
        onnx_filenames: tuple[str, ...] = CLASSIFIER_ONNX_FILENAMES,
    ) -> None:
        init_start = time.perf_counter()
        self.model_id = model_id
        self.id2label = _resolve_id2label(model_id)

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        except Exception as exc:
            raise ClassifierError(
                f"Failed to load tokenizer for '{model_id}': {exc}"
            ) from exc

        model_path = _download_onnx_model(model_id, onnx_filenames)

        try:
            self.session = ort.InferenceSession(
                model_path, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise ClassifierError(
                f"Failed to initialize ONNX Runtime session for '{model_id}': {exc}"
            ) from exc

        self.input_names = [inp.name for inp in self.session.get_inputs()]
        if not self.input_names:
            raise ClassifierError(f"ONNX model '{model_id}' reports no input tensors.")

        init_ms = round((time.perf_counter() - init_start) * 1000, 2)
        logger.info(
            "Initialized MiniLM classifier '%s' (inputs=%s) in %.2f ms",
            self.model_id,
            self.input_names,
            init_ms,
        )

    def predict(self, comment: str) -> dict[str, Any]:
        """Classify a single comment string and return prediction, confidence, and model."""
        if not isinstance(comment, str) or not comment.strip():
            raise ClassifierError("Comment text must be a non-empty string.")

        infer_start = time.perf_counter()
        try:
            encoded = self.tokenizer(
                comment,
                padding=True,
                truncation=True,
                max_length=CLASSIFIER_MAX_LENGTH,
                return_tensors="np",
            )
        except Exception as exc:
            raise ClassifierError(f"Tokenization failed: {exc}") from exc

        ort_inputs: dict[str, np.ndarray] = {}
        for name in self.input_names:
            if name not in encoded:
                raise ClassifierError(
                    f"Tokenizer output missing required ONNX input '{name}'."
                )
            arr = encoded[name]
            if np.issubdtype(arr.dtype, np.integer) and arr.dtype != np.int64:
                arr = arr.astype(np.int64)
            ort_inputs[name] = arr

        try:
            outputs = self.session.run(None, ort_inputs)
        except Exception as exc:
            raise ClassifierError(f"ONNX inference failed: {exc}") from exc

        if not outputs:
            raise ClassifierError("ONNX model returned no outputs.")

        logits = np.asarray(outputs[0], dtype=np.float64)
        if logits.ndim == 2 and logits.shape[0] == 1:
            logits = logits[0]
        elif logits.ndim != 1:
            raise ClassifierError(f"Unexpected ONNX output shape: {logits.shape}")

        if logits.shape[0] != len(self.id2label):
            raise ClassifierError(
                f"Expected {len(self.id2label)} class logits, got {logits.shape[0]}."
            )
        if not np.all(np.isfinite(logits)):
            raise ClassifierError("ONNX model returned non-finite logits.")

        probs = _stable_softmax(logits)
        pred_idx = int(np.argmax(probs))
        if pred_idx not in self.id2label:
            raise ClassifierError(
                f"Predicted class index {pred_idx} is missing from id2label."
            )

        infer_ms = round((time.perf_counter() - infer_start) * 1000, 2)
        prediction = self.id2label[pred_idx]
        confidence = float(probs[pred_idx])
        logger.info(
            "MiniLM inference completed in %.2f ms (prediction=%s, confidence=%.4f)",
            infer_ms,
            prediction,
            confidence,
        )

        return {
            "prediction": prediction,
            "confidence": confidence,
            "model": self.model_id,
        }


_classifier_lock = threading.Lock()
_classifier_instance: _MiniLMClassifier | None = None


def get_classifier() -> _MiniLMClassifier:
    """Return the lazily initialized singleton MiniLM classifier."""
    global _classifier_instance
    if _classifier_instance is None:
        with _classifier_lock:
            if _classifier_instance is None:
                _classifier_instance = _MiniLMClassifier()
    return _classifier_instance


def preload_classifier() -> bool:
    """Attempt to initialize the singleton classifier at startup without crashing on failure."""
    try:
        get_classifier()
        return True
    except Exception:
        logger.exception(
            "MiniLM classifier preload failed during startup; backend will start and fall back to Gemini if unavailable."
        )
        return False


def reset_classifier() -> None:
    """Reset the cached classifier instance (primarily for testing)."""
    global _classifier_instance
    with _classifier_lock:
        _classifier_instance = None


def classify_comment(comment: str) -> dict[str, Any]:
    """Classify a single comment string using the loaded MiniLM ONNX model."""
    classifier = get_classifier()
    return classifier.predict(comment)
