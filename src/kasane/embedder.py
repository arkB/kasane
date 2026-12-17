from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING, Literal
import logging

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# モデルと prefix は DB に記録された方式（storage.SCHEMES）に従う
_models: dict[str, SentenceTransformer] = {}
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


def _model_name(scheme: str | None = None) -> str:
    from . import storage

    return storage.SCHEMES[scheme or storage.embedding_scheme()]["model"]


def _load_model(name: str, allow_download: bool) -> SentenceTransformer:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from sentence_transformers import SentenceTransformer

    if allow_download:
        return SentenceTransformer(name)
    original_hf_offline = os.environ.get("HF_HUB_OFFLINE")
    original_transformers_offline = os.environ.get("TRANSFORMERS_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        return SentenceTransformer(name, local_files_only=True)
    finally:
        if original_hf_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = original_hf_offline
        if original_transformers_offline is None:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        else:
            os.environ["TRANSFORMERS_OFFLINE"] = original_transformers_offline


def get_model(
    allow_download: bool = False, name: str | None = None
) -> SentenceTransformer:
    """モデルを読み込んで返す。別のモデルに替わったら前のモデルは手放す。"""
    name = name or _model_name()
    if name not in _models:
        _models.clear()
        logger.info(f"Loading model {name}...")
        try:
            _models[name] = _load_model(name, allow_download=False)
            logger.info("Loaded model from local cache")
        except Exception as e:
            if not allow_download:
                raise RuntimeError(
                    "Embedding model is not available in local cache. "
                    "Run `uv run python -m kasane.main warmup` once before offline use."
                ) from e
            _models[name] = _load_model(name, allow_download=True)
        logger.info("Model loaded")
    return _models[name]


def _encode_batch(batch: list[str], model_name: str | None = None) -> list[list[float]]:
    return (
        get_model(name=model_name)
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
    *,
    scheme: str | None = None,
) -> list[list[float]] | list[float]:
    """テキストをベクトル化する。並行呼び出しを直列化するためロックを保持する。

    モデルと prefix は scheme（省略時は DB に記録された方式）に従う。
    """
    from . import storage

    spec = storage.SCHEMES[scheme or storage.embedding_scheme()]
    head, model_name = spec[prefix], spec["model"]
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
        batch = [head + t for t in items[start:end]]
        start = end
        if _worker is not None:
            embeddings.extend(_worker.run(batch, query=prefix == "query", model=model_name))
            continue
        if not _encode_lock.acquire(blocking=prefix != "query"):
            raise RuntimeError("Embedding worker busy")
        try:
            embeddings.extend(_encode_batch(batch, model_name))
        finally:
            _encode_lock.release()
    return embeddings[0] if single else embeddings


def warmup() -> None:
    name = _model_name()
    logger.info(f"Warming up model {name}...")
    _models.clear()
    model = get_model(allow_download=True, name=name)
    _ = model.encode("warmup", normalize_embeddings=True)
    logger.info("Warmup complete")
