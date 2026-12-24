"""Optional bi-encoder fine-tuning pipeline using sentence-transformers (MNRL / TripletLoss)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from web_crawl.recommendation.embeddings.encoder import resolve_device
from web_crawl.recommendation.training.dataset_builder import BiEncoderExample

logger = logging.getLogger("recommendation.training.biencoder")


@dataclass(slots=True)
class BiEncoderTrainConfig:
    base_model: str = "BAAI/bge-m3"
    output_dir: Path = Path("models/biencoder-finetuned")
    loss_type: str = "mnrl"  # mnrl | triplet
    epochs: int = 2
    batch_size: int = 16
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    device: str = "auto"


def train_biencoder(
    train_examples: Sequence[BiEncoderExample],
    config: BiEncoderTrainConfig | None = None,
) -> Path:
    """Fine-tune a shared multilingual bi-encoder across domains using universal text triplets.

    After deploying a newly fine-tuned model, bump `EmbeddingConfig.model_version`
    and call `pipeline.reindex()` so entity vectors are regenerated and versioned cleanly.
    """
    cfg = config or BiEncoderTrainConfig()
    if not train_examples:
        raise ValueError("Cannot train bi-encoder with zero training examples.")

    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    device = resolve_device(cfg.device)
    logger.info(
        "Starting bi-encoder fine-tuning (%s) on %d triplets using loss=%s on device=%s",
        cfg.base_model,
        len(train_examples),
        cfg.loss_type,
        device,
    )
    model = SentenceTransformer(cfg.base_model, device=device)

    st_examples = [
        InputExample(texts=[ex.query, ex.positive, ex.negative])
        for ex in train_examples
    ]
    train_dataloader = DataLoader(st_examples, shuffle=True, batch_size=cfg.batch_size)

    if cfg.loss_type == "triplet":
        train_loss = losses.TripletLoss(model=model)
    else:
        train_loss = losses.MultipleNegativesRankingLoss(model=model)

    warmup_steps = max(1, int(len(train_dataloader) * cfg.epochs * cfg.warmup_ratio))
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=cfg.epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": cfg.learning_rate},
        output_path=str(cfg.output_dir),
        show_progress_bar=False,
    )
    return cfg.output_dir.resolve()
