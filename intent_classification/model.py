"""Trained Keras character n-gram intent classifier loader and inference wrapper."""

from __future__ import annotations

import json
import logging
import os
import threading
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from .context import DEFAULT_LABELS

logger = logging.getLogger("cortex.intent.model")


class ModelLoadError(RuntimeError):
    """Raised when the intent classification model or labels cannot be loaded."""


class InferenceError(RuntimeError):
    """Raised when model inference fails at runtime."""


def inspect_keras_bundle(model_path: Path) -> dict[str, Any]:
    """Read metadata from a `.keras` archive without requiring TensorFlow."""
    if not model_path.is_file():
        raise ModelLoadError(f"Intent model file not found at '{model_path}'.")
    if not zipfile.is_zipfile(model_path):
        raise ModelLoadError(f"Intent model file '{model_path}' is not a valid Keras 3 archive.")
    try:
        with zipfile.ZipFile(model_path) as zf:
            names = set(zf.namelist())
            meta = json.loads(zf.read("metadata.json").decode("utf-8")) if "metadata.json" in names else {}
            return {
                "keras_version": meta.get("keras_version"),
                "date_saved": meta.get("date_saved"),
                "has_weights": "model.weights.h5" in names,
                "has_vocabulary": any(n.endswith("vocabulary.txt") for n in names),
            }
    except Exception as exc:
        raise ModelLoadError(f"Failed to inspect Keras archive '{model_path}': {exc}") from exc


def load_labels(labels_path: Path | None) -> list[str]:
    """Load exact trained label ordering from intent_labels.json."""
    if labels_path is None or not labels_path.is_file():
        return list(DEFAULT_LABELS)
    try:
        data = json.loads(labels_path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not all(isinstance(x, str) and x for x in data):
            raise ValueError("intent_labels.json must contain a non-empty list of strings.")
        return list(data)
    except Exception as exc:
        raise ModelLoadError(f"Failed to load intent labels from '{labels_path}': {exc}") from exc


class KerasIntentModel:
    """Thread-safe wrapper around the trained `.keras` multilingual character n-gram bundle."""

    def __init__(
        self,
        model_path: Path,
        labels_path: Path | None = None,
        *,
        device: str = "cpu",
    ) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path) if labels_path else None
        self.device = (device or "cpu").lower()
        self.labels: list[str] = list(DEFAULT_LABELS)
        self.bundle_metadata: dict[str, Any] = {}

        self._tf: Any = None
        self._bundle: Any = None
        self._vectorizer: Any = None
        self._classifier: Any = None
        self._penultimate_extractor: Any = None
        self._loaded: bool = False
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Load the trained Keras bundle once (idempotent)."""
        with self._lock:
            if self._loaded:
                return

            self.bundle_metadata = inspect_keras_bundle(self.model_path)
            self.labels = load_labels(self.labels_path)

            if self.device == "cpu":
                # Keep CPU execution deterministic in Docker/Linux and avoid probing GPU/Metal
                os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

            try:
                import tensorflow as tf
            except ImportError as exc:
                raise ModelLoadError(
                    "TensorFlow is not installed in the active Python environment; "
                    f"cannot load '{self.model_path}'."
                ) from exc

            try:
                if self.device == "cpu":
                    try:
                        tf.config.set_visible_devices([], "GPU")
                    except Exception:
                        pass
                elif self.device == "gpu":
                    for gpu in tf.config.list_physical_devices("GPU"):
                        try:
                            tf.config.experimental.set_memory_growth(gpu, True)
                        except Exception:
                            pass

                bundle = tf.keras.models.load_model(str(self.model_path))
                vec_layer = next(
                    (layer for layer in bundle.layers if isinstance(layer, tf.keras.layers.TextVectorization)),
                    None,
                )
                clf_model = next(
                    (layer for layer in bundle.layers if isinstance(layer, tf.keras.Model)),
                    None,
                )
                if vec_layer is None or clf_model is None:
                    raise ModelLoadError(
                        f"Loaded model '{self.model_path}' does not contain expected "
                        "TextVectorization + Sequential classifier layers."
                    )

                self._tf = tf
                self._bundle = bundle
                self._vectorizer = vec_layer
                self._classifier = clf_model
                self._penultimate_extractor = None
                self._loaded = True
                logger.info(
                    "Loaded intent model '%s' (device=%s, labels=%s, keras=%s)",
                    self.model_path.name,
                    self.device,
                    self.labels,
                    self.bundle_metadata.get("keras_version"),
                )
            except ModelLoadError:
                raise
            except Exception as exc:
                raise ModelLoadError(f"Failed to load Keras model '{self.model_path}': {exc}") from exc

    def predict_probs(self, text: str) -> tuple[np.ndarray, float]:
        """Return character n-gram probabilities calibrated by known-vocabulary coverage."""
        if not self._loaded or self._tf is None or self._vectorizer is None or self._classifier is None:
            raise InferenceError("Intent classification model is not loaded.")

        try:
            with self._lock:
                ids = self._vectorizer(self._tf.constant([text], dtype=self._tf.string))
                raw_probs = self._classifier(ids, training=False).numpy()[0].astype(np.float32)
                token_row = ids[0].numpy()
        except Exception as exc:
            raise InferenceError(f"TensorFlow inference failed: {exc}") from exc

        non_pad = token_row[token_row != 0]
        known_ratio = float(np.mean(non_pad != 1)) if len(non_pad) > 0 else 0.0

        if known_ratio < 0.50:
            alpha = max(0.0, known_ratio / 0.50)
            uniform = np.full(len(self.labels), 1.0 / len(self.labels), dtype=np.float32)
            raw_probs = alpha * raw_probs + (1.0 - alpha) * uniform

        return raw_probs, known_ratio

    def extract_penultimate(self, texts: list[str]) -> np.ndarray:
        """Compute L2-normalized penultimate dense embeddings (fallback when Voyage AI is unavailable)."""
        if not self._loaded or self._tf is None or self._vectorizer is None or self._classifier is None:
            raise InferenceError("Intent classification model is not loaded.")

        try:
            with self._lock:
                if self._penultimate_extractor is None:
                    self._penultimate_extractor = self._tf.keras.Sequential(self._classifier.layers[:-1])
                ids = self._vectorizer(self._tf.constant(list(texts), dtype=self._tf.string))
                feats = self._penultimate_extractor(ids, training=False).numpy()
        except Exception as exc:
            raise InferenceError(f"Local penultimate embedding extraction failed: {exc}") from exc

        arr = np.asarray(feats, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)

    def unload(self) -> None:
        """Release TensorFlow model references on shutdown."""
        with self._lock:
            self._bundle = None
            self._vectorizer = None
            self._classifier = None
            self._penultimate_extractor = None
            self._loaded = False
