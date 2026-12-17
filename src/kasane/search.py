import math
import logging
from datetime import datetime, timedelta, timezone

from . import search_server, storage
from .embedder import encode
from .storage import MemoryResult, fts_search, get_memories_by_ids, vec_search

RRF_K = 60
TIME_DECAY_HALF_LIFE = 30.0
logger = logging.getLogger(__name__)


def rrf_score(rank: int, k: int = RRF_K) -> float:
    return 1.0 / (k + rank)


def time_decay(days_old: float, half_life: float = TIME_DECAY_HALF_LIFE) -> float:
    return math.pow(0.5, days_old / half_life)


def hybrid_search(
    query: str,
    top_k: int = 5,
    use_vector: bool = True,
    *,
    vector_query: str | None = None,
    **filters,
) -> list[MemoryResult]:
    """全文検索とベクトル検索を RRF で統合する。

    vector_query を渡すと、ベクトル検索だけその文で行う（全文検索にはキーワード、
    ベクトル検索には元の文章を使いたい hook 向け）。
    """
    limit = max(50, top_k * 3)
    fts_results = fts_search(query, limit=limit, **filters)
    vec_results: list[tuple[int, float]] = []
    if use_vector:
        try:
            query_embedding = encode(vector_query or query, prefix="query")
            if isinstance(query_embedding[0], list):
                query_embedding = query_embedding[0]
            vec_results = vec_search(query_embedding, limit=limit, **filters)
        except Exception as e:
            logger.warning(
                f"Vector search unavailable, falling back to FTS-only search: {e}"
            )
    id_scores: dict[int, float] = {}
    for id_, rank in fts_results:
        id_scores[id_] = id_scores.get(id_, 0.0) + rrf_score(rank)
    for rank, (id_, _) in enumerate(vec_results, 1):
        id_scores[id_] = id_scores.get(id_, 0.0) + rrf_score(rank)
    if not id_scores:
        return []
    memories = get_memories_by_ids(list(id_scores.keys()))
    pinned = (
        storage.pinned_sessions() if storage._resolve_db_path().is_file() else set()
    )
    terms = set(query.casefold().split())
    scored_results = []
    for id_, base_score in id_scores.items():
        if id_ not in memories:
            continue
        memory = memories[id_]
        now = (
            datetime.now(memory.created_at.tzinfo)
            if memory.created_at.tzinfo is not None
            else datetime.now()
        )
        days_old = (now - memory.created_at).total_seconds() / 86400.0
        freshness = 0.8 + 0.2 * time_decay(max(0, days_old))
        text = memory.chunk_text.casefold()
        coverage = sum(term in text for term in terms) / max(1, len(terms))
        priority = 1.5 if memory.session_id in pinned else 1.0
        memory.score = base_score * freshness * (1 + coverage) * priority
        scored_results.append(memory)
    scored_results.sort(key=lambda x: x.score, reverse=True)
    unique = {}
    for result in scored_results:
        unique.setdefault(result.chunk_text, result)
        if len(unique) >= top_k:
            break
    return list(unique.values())


def parse_since(value: str) -> str:
    if value.endswith("d") and value[:-1].isdigit():
        return (
            datetime.now(timezone.utc) - timedelta(days=int(value[:-1]))
        ).isoformat()
    return datetime.fromisoformat(value).isoformat()


def lookup(
    query: str,
    top_k: int = 5,
    *,
    use_vector: bool = False,
    vector_query: str | None = None,
    timeout: float | None = None,
    **filters,
) -> list[MemoryResult]:
    """Keep CLI and MCP requests independent of model startup and ingestion."""
    if not 1 <= top_k <= 100 or not query.strip():
        raise ValueError("Provide a query and top-k between 1 and 100")
    filters = {k: v for k, v in filters.items() if v}
    if "since" in filters:
        filters["since"] = parse_since(filters["since"])
    if use_vector:
        rows = search_server.request_search(
            query, top_k=top_k, filters=filters, vector_query=vector_query, timeout=timeout
        )
        if rows is not None:
            try:
                return [
                    MemoryResult(
                        **dict(
                            row, created_at=datetime.fromisoformat(row["created_at"])
                        )
                    )
                    for row in rows
                ]
            except (KeyError, TypeError, ValueError):
                logger.warning("Invalid search response")
        logger.warning("Warm search unavailable, using full-text search")
    storage.ensure_readable()
    return hybrid_search(query, top_k=top_k, use_vector=False, **filters)


def format_results(query: str, results: list[MemoryResult]) -> str:
    if not results:
        return f"No memories found for: {query}"
    lines = []
    for index, result in enumerate(results, 1):
        source = (getattr(result, "metadata", None) or {}).get("source") or "?"
        identifier = f" | id={result.id}" if hasattr(result, "id") else ""
        lines.extend(
            [
                f"[{index}/{len(results)}] score={result.score:.4f} | "
                f"{result.created_at.strftime('%Y-%m-%d')} | source={source} | session={result.session_id}{identifier}",
                result.chunk_text,
            ]
        )
        if index < len(results):
            lines.append("---")
    return "\n".join(lines)
