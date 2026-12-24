"""Optional cross-encoder reranker fine-tuning pipeline using sentence-transformers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from web_crawl.recommendation.embeddings.encoder import resolve_device
from web_crawl.recommendation.training.dataset_builder import CrossEncoderExample

logger = logging.getLogger("recommendation.training.reranker")


@dataclass(slots=True)
class RerankerTrainConfig:
    base_model: str = "BAAI/bge-reranker-v2-m3"
    output_dir: Path = Path("models/reranker-finetuned")
    epochs: int = 2
    batch_size: int = 16
    learning_rate: float = 1e-5
    max_length: int = 512
    warmup_ratio: float = 0.1
    device: str = "auto"


def train_reranker(
    train_examples: Sequence[CrossEncoderExample],
    config: RerankerTrainConfig | None = None,
) -> Path:
    """Fine-tune a shared multilingual cross-encoder on universal query-item relevance pairs."""
    cfg = config or RerankerTrainConfig()
    if not train_examples:
        raise ValueError("Cannot train cross-encoder reranker with zero training examples.")

    from sentence_transformers import CrossEncoder, InputExample
    from torch.utils.data import DataLoader

    device = resolve_device(cfg.device)
    logger.info(
        "Starting cross-encoder fine-tuning (%s) on %d pairs on device=%s",
        cfg.base_model,
        len(train_examples),
        device,
    )
    model = CrossEncoder(cfg.base_model, num_labels=1, max_length=cfg.max_length, device=device)

    st_examples = [
        InputExample(texts=[ex.query, ex.item], label=float(ex.label))
        for ex in train_examples
    ]
    train_dataloader = DataLoader(st_examples, shuffle=True, batch_size=cfg.batch_size)
    warmup_steps = max(1, int(len(train_dataloader) * cfg.epochs * cfg.warmup_ratio))

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model.fit(
        train_dataloader=train_dataloader,
        epochs=cfg.epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": cfg.learning_rate},
        output_path=str(cfg.output_dir),
        show_progress_bar=False,
    )
    return cfg.output_dir.resolve()
