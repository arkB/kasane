from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING, Literal
import logging

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

MODEL_NAME = "cl-nagoya/ruri-v3-310m"
_model: SentenceTransformer | None = None
_encode_lock = threading.Lock()
_worker = None


def configure_watcher() -> None:
    """待機時間がゼロなら常駐、それ以外は必要時だけモデルを起動する。"""
    global _worker
    raw = os.environ.get("KASANE_MODEL_IDLE_SECONDS", "120")
    try:
        idle_seconds = int(raw)
        if idle_seconds < 0:
            raise ValueError
    except ValueError:
        logger.warning(
            "KASANE_MODEL_IDLE_SECONDS must be a non-negative integer, got %r; "
            "using 120",
            raw,
        )
        idle_seconds = 120
    if idle_seconds == 0:
        get_model()
        return

    from .inference import IdleWorker

    _worker = IdleWorker(idle_seconds)


def _load_model(allow_download: bool) -> SentenceTransformer:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from sentence_transformers import SentenceTransformer

    if allow_download:
        return SentenceTransformer(MODEL_NAME)
    original_hf_offline = os.environ.get("HF_HUB_OFFLINE")
    original_transformers_offline = os.environ.get("TRANSFORMERS_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        return SentenceTransformer(MODEL_NAME, local_files_only=True)
    finally:
        if original_hf_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = original_hf_offline
        if original_transformers_offline is None:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        else:
            os.environ["TRANSFORMERS_OFFLINE"] = original_transformers_offline


def get_model(allow_download: bool = False) -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info(f"Loading model {MODEL_NAME}...")
        try:
            _model = _load_model(allow_download=allow_download)
            logger.info("Loaded model from local cache")
        except Exception as e:
            if not allow_download:
                raise RuntimeError(
                    "Embedding model is not available in local cache. "
                    "Run `uv run python -m kasane.main warmup` once before offline use."
                ) from e
            _model = _load_model(allow_download=True)
        logger.info("Model loaded")
    return _model


def _encode_batch(batch: list[str]) -> list[list[float]]:
    return (
        get_model()
        .encode(
            batch,
            batch_size=len(batch),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        .tolist()
    )


def encode(
    texts: str | list[str],
    prefix: Literal["query"] | Literal["passage"] = "passage",
) -> list[list[float]] | list[float]:
    """テキストをベクトル化する。並行呼び出しを直列化するためロックを保持する。"""
    single = isinstance(texts, str)
    items = [texts] if single else texts
    batch_size = max(1, int(os.environ.get("KASANE_BATCH_SIZE", "2")))
    embeddings = []
    start = 0
    while start < len(items):
        end = min(start + batch_size, len(items))
        # Avoid padding a whole batch to the length of a large transcript chunk.
        for index in range(start, end):
            if len(items[index]) > 1024:
                end = max(start + 1, index)
                break
        batch = [f"{prefix}: {t}" for t in items[start:end]]
        start = end
        if _worker is not None:
            embeddings.extend(_worker.run(batch, query=prefix == "query"))
            continue
        if not _encode_lock.acquire(blocking=prefix != "query"):
            raise RuntimeError("Embedding worker busy")
        try:
            embeddings.extend(_encode_batch(batch))
        finally:
            _encode_lock.release()
    return embeddings[0] if single else embeddings


def warmup() -> None:
    logger.info(f"Warming up model {MODEL_NAME}...")
    global _model
    _model = None
    model = get_model(allow_download=True)
    _ = model.encode("warmup", normalize_embeddings=True)
    logger.info("Warmup complete")
