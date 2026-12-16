from collections import defaultdict, deque
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json
import logging
import os
import sqlite3


logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent.parent / "data" / "memory.db"
DB_CONFIG = Path.home() / ".config/kasane/db-path"
DB_PATH_ENV_VAR = "KASANE_DB_PATH"


@dataclass
class MemoryChunk:
    session_id: str
    chunk_text: str
    created_at: datetime
    metadata: dict


@dataclass
class MemoryResult:
    id: int
    chunk_text: str
    score: float
    created_at: datetime
    session_id: str
    metadata: dict = field(default_factory=dict)


@dataclass
class SessionImportInfo:
    chunk_count: int
    transcript_mtime: float | None


def _resolve_db_path() -> Path:
    override = os.environ.get(DB_PATH_ENV_VAR)
    if override:
        return Path(override).expanduser()
    if DB_CONFIG.is_file():
        path = Path(DB_CONFIG.read_text().strip()).expanduser()
        if not path.is_absolute():
            raise ValueError(f"Expected absolute database path in {DB_CONFIG}")
        return path
    return DB_PATH


def _get_connection(*, vector: bool = True) -> sqlite3.Connection:
    conn = sqlite3.connect(str(_resolve_db_path()))
    if vector:
        import sqlite_vec

        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


@contextmanager
def watcher_database():
    """Keep WAL sidecars available for clients without directory write access."""
    init_db()
    with closing(_get_connection(vector=False)) as conn:
        conn.execute("SELECT count(*) FROM import_state").fetchone()
        yield


def ensure_readable() -> None:
    """Skip schema creation and extension loading for an existing database."""
    path = _resolve_db_path()
    if not path.exists() or not path.stat().st_size:
        init_db()


def init_db() -> None:
    db_path = _resolve_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if not db_path.exists():
        db_path.touch(mode=0o600)
    with closing(_get_connection()) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        cursor = conn.cursor()
        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                chunk_text TEXT NOT NULL,
                created_at DATETIME NOT NULL,
                metadata JSON
            );

            CREATE TABLE IF NOT EXISTS import_state (
                state_key TEXT PRIMARY KEY,
                state_value TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_memories_session_id ON memories(session_id);
            CREATE INDEX IF NOT EXISTS idx_memories_source
                ON memories(json_extract(metadata, '$.source'));
            CREATE INDEX IF NOT EXISTS idx_memories_project
                ON memories(json_extract(metadata, '$.project'));
            CREATE INDEX IF NOT EXISTS idx_memories_cwd
                ON memories(json_extract(metadata, '$.cwd'));
            CREATE INDEX IF NOT EXISTS idx_memories_created_at
                ON memories(created_at);

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                chunk_text,
                content='memories',
                content_rowid='id',
                tokenize='trigram'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
                id INTEGER PRIMARY KEY,
                embedding FLOAT[768]
            );
        """)
        cursor.executescript("""
                CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memories_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
                END;
                CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, chunk_text)
                    VALUES('delete', old.id, old.chunk_text);
                END;
                CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, chunk_text)
                    VALUES('delete', old.id, old.chunk_text);
                    INSERT INTO memories_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
                END;
            """)
        conn.commit()
    logger.info(f"Database initialized at {db_path}")


def get_session_import_info(session_id: str) -> SessionImportInfo | None:
    with closing(_get_connection(vector=False)) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT metadata FROM memories WHERE session_id = ? ORDER BY id LIMIT 1",
            (session_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        cursor.execute(
            "SELECT COUNT(*) FROM memories WHERE session_id = ?", (session_id,)
        )
        chunk_count = cursor.fetchone()[0]
        transcript_mtime = None
        metadata_raw = row[0]
        if metadata_raw:
            metadata = json.loads(metadata_raw)
            transcript_mtime_raw = metadata.get("transcript_mtime")
            if transcript_mtime_raw is not None:
                transcript_mtime = float(transcript_mtime_raw)
    return SessionImportInfo(
        chunk_count=chunk_count,
        transcript_mtime=transcript_mtime,
    )


def delete_session(session_id: str, *, forget: bool = False) -> None:
    conn = _get_connection()
    cursor = conn.cursor()
    try:
        conn.execute("BEGIN IMMEDIATE")
        cursor.execute("SELECT id FROM memories WHERE session_id = ?", (session_id,))
        memory_ids = [row[0] for row in cursor.fetchall()]
        if forget and memory_ids:
            conn.execute(
                "INSERT OR REPLACE INTO import_state VALUES (?, '1')",
                ("forgotten:" + session_id,),
            )
            conn.execute(
                "DELETE FROM import_state WHERE state_key = ?", ("pin:" + session_id,)
            )
        if memory_ids:
            cursor.executemany(
                "DELETE FROM memories_vec WHERE id = ?",
                [(memory_id,) for memory_id in memory_ids],
            )
        cursor.execute("DELETE FROM memories WHERE session_id = ?", (session_id,))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_import_state(state_key: str) -> str | None:
    with closing(_get_connection(vector=False)) as conn:
        row = conn.execute(
            "SELECT state_value FROM import_state WHERE state_key = ?",
            (state_key,),
        ).fetchone()
    if row is None:
        return None
    return row[0]


def set_import_state(state_key: str, state_value: str) -> None:
    conn = _get_connection(vector=False)
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            INSERT INTO import_state (state_key, state_value)
            VALUES (?, ?)
            ON CONFLICT(state_key) DO UPDATE SET state_value = excluded.state_value
            """,
            (state_key, state_value),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _insert_chunks(conn, chunks, embeddings):
    for chunk, embedding in zip(chunks, embeddings, strict=True):
        row = conn.execute(
            "INSERT INTO memories (session_id, chunk_text, created_at, metadata) VALUES (?, ?, ?, ?)",
            (
                chunk.session_id,
                chunk.chunk_text,
                chunk.created_at.isoformat(),
                json.dumps(chunk.metadata),
            ),
        )
        conn.execute(
            "INSERT INTO memories_vec (id, embedding) VALUES (?, ?)",
            (row.lastrowid, _embedding_to_bytes(embedding)),
        )


def insert_chunks(chunks: list[MemoryChunk], embeddings: list[list[float]]) -> None:
    with closing(_get_connection()) as conn, conn:
        _insert_chunks(conn, chunks, embeddings)


def sync_session(chunks: list[MemoryChunk], encode, *, rebuild=False) -> bool:
    """Reuse matching rows, then publish the complete session in a single commit."""
    session_id = chunks[0].session_id
    if any(chunk.session_id != session_id for chunk in chunks):
        raise ValueError("Mixed sessions")
    query = (
        "SELECT id, chunk_text, metadata FROM memories WHERE session_id = ? ORDER BY id"
    )
    with closing(_get_connection()) as conn, conn:
        if conn.execute(
            "SELECT 1 FROM import_state WHERE state_key=?", ("forgotten:" + session_id,)
        ).fetchone():
            return False
        before = conn.execute(query, (session_id,)).fetchall()
        if before:
            previous = json.loads(before[0][2] or "{}").get("transcript_mtime")
            incoming = chunks[0].metadata.get("transcript_mtime")
            if incoming is None:
                if previous is not None or len(chunks) <= len(before):
                    return False
            elif previous is not None and (
                float(incoming) < float(previous)
                or (not rebuild and float(incoming) == float(previous))
            ):
                return False
        available = defaultdict(deque)
        for row_id, text, _ in before:
            available[text].append(row_id)
        updates = []
        new = []
        for chunk in chunks:
            ids = available[chunk.chunk_text]
            if ids:
                updates.append(
                    (
                        chunk.created_at.isoformat(),
                        json.dumps(chunk.metadata),
                        ids.popleft(),
                    )
                )
            else:
                new.append(chunk)
        # No write lock during inference. Retry on the next cycle if another
        # importer published a different version in the meantime.
        embeddings = (
            encode([c.chunk_text for c in new], prefix="passage") if new else []
        )
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute(
            "SELECT 1 FROM import_state WHERE state_key=?", ("forgotten:" + session_id,)
        ).fetchone():
            return False
        if conn.execute(query, (session_id,)).fetchall() != before:
            raise RuntimeError("Session changed during embedding")
        obsolete = [(row_id,) for ids in available.values() for row_id in ids]
        conn.executemany("DELETE FROM memories_vec WHERE id = ?", obsolete)
        conn.executemany("DELETE FROM memories WHERE id = ?", obsolete)
        conn.executemany(
            "UPDATE memories SET created_at = ?, metadata = ? WHERE id = ?", updates
        )
        _insert_chunks(conn, new, embeddings)
    return True


def _embedding_to_bytes(embedding: list[float]) -> bytes:
    import struct

    return struct.pack(f"<{len(embedding)}f", *embedding)


def _escape_fts_term(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def normalize_fts_query(query: str) -> str:
    terms = [part.strip() for part in query.split() if part.strip()]
    if not terms:
        return ""
    return " OR ".join(_escape_fts_term(term) for term in terms)


def _scope(source=None, project=None, since=None) -> tuple[str, list]:
    clauses = ["1"]
    params = []
    if source:
        clauses.append("json_extract(m.metadata,'$.source') = ?")
        params.append(source)
    if project:
        clauses.append(
            "(json_extract(m.metadata,'$.project') = ? OR json_extract(m.metadata,'$.cwd') = ?)"
        )
        params.extend([project, project])
    if since:
        clauses.append("julianday(m.created_at) >= julianday(?)")
        params.append(since)
    return " AND ".join(clauses), params


def fts_search(query: str, limit: int = 50, **filters) -> list[tuple[int, int]]:
    terms = list(dict.fromkeys(query.split()))
    if not terms:
        return []
    if len(terms) > 64:
        raise ValueError("Too many search terms (max 64)")
    long = [t for t in terms if len(t) >= 3]
    short = [t for t in terms if len(t) < 3]
    scope, params = _scope(**filters)
    candidates = []
    args = []
    if long:
        candidates.append(
            "SELECT rowid AS id, rank AS relevance FROM memories_fts WHERE memories_fts MATCH ?"
        )
        args.append(normalize_fts_query(" ".join(long)))
    if short:
        matches = " OR ".join("instr(lower(chunk_text),lower(?))" for _ in short)
        candidates.append(f"SELECT id, 0 AS relevance FROM memories WHERE {matches}")
        args.extend(short)
    coverage = " + ".join("(instr(lower(m.chunk_text),lower(?)) > 0)" for _ in terms)
    sql = f"""
        WITH hits AS ({" UNION ALL ".join(candidates)})
        SELECT m.id FROM hits JOIN memories m ON m.id=hits.id
        WHERE {scope} GROUP BY m.id
        ORDER BY ({coverage}) DESC, min(hits.relevance), m.created_at DESC, m.id ASC
        LIMIT ?
    """
    with closing(_get_connection(vector=False)) as conn:
        rows = conn.execute(sql, (*args, *params, *terms, limit))
        return [(row[0], rank) for rank, row in enumerate(rows, 1)]


def vec_search(
    embedding: list[float], limit: int = 50, **filters
) -> list[tuple[int, float]]:
    vector = _embedding_to_bytes(embedding)
    with closing(_get_connection()) as conn:
        if filters:
            scope, params = _scope(**filters)
            rows = conn.execute(
                f"""
                SELECT v.id, vec_distance_L2(v.embedding, ?) AS distance
                FROM memories m JOIN memories_vec v ON m.id=v.id
                WHERE {scope} ORDER BY distance LIMIT ?
            """,
                (vector, *params, limit),
            )
        else:
            rows = conn.execute(
                "SELECT id, distance FROM memories_vec WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                (vector, limit),
            )
        return rows.fetchall()


def pinned_sessions() -> set[str]:
    with closing(_get_connection(vector=False)) as conn:
        return {
            row[0][4:]
            for row in conn.execute(
                "SELECT state_key FROM import_state WHERE state_key LIKE 'pin:%' AND state_value='1'"
            )
        }


def get_memories_by_ids(ids: list[int]) -> dict[int, MemoryResult]:
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    with closing(_get_connection(vector=False)) as conn:
        rows = conn.execute(
            f"SELECT id, session_id, chunk_text, created_at, metadata FROM memories WHERE id IN ({placeholders})",
            ids,
        ).fetchall()
    results = {}
    for row in rows:
        metadata: dict = {}
        if row[4]:
            try:
                metadata = json.loads(row[4])
            except (json.JSONDecodeError, TypeError):
                pass
        results[row[0]] = MemoryResult(
            id=row[0],
            session_id=row[1],
            chunk_text=row[2],
            created_at=datetime.fromisoformat(row[3]),
            score=0.0,
            metadata=metadata,
        )
    return results


def get_stats() -> dict:
    db_path = _resolve_db_path()
    with closing(_get_connection(vector=False)) as conn:
        total_memories = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        total_sessions = conn.execute(
            "SELECT COUNT(DISTINCT session_id) FROM memories"
        ).fetchone()[0]
    db_size = db_path.stat().st_size if db_path.exists() else 0
    return {
        "total_memories": total_memories,
        "total_sessions": total_sessions,
        "db_size_bytes": db_size,
    }


def format_stats(stats: dict) -> str:
    return "\n".join(
        [
            f"Total memories: {stats['total_memories']}",
            f"Total sessions: {stats['total_sessions']}",
            f"Database size: {stats['db_size_bytes'] / (1024 * 1024):.2f} MB",
        ]
    )


def optimize_db() -> None:
    with closing(_get_connection()) as conn:
        conn.execute("VACUUM")
        conn.execute("ANALYZE")
        conn.commit()
    logger.info("Database optimized")
