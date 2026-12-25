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


BIGRAM_TABLE = "memories_bigram"
EMBEDDING_SCHEME_KEY = "embedding_scheme"
NEXT_VEC_TABLE = "memories_vec_next"

# ベクトルの作り方。DB ごとにどれで作ったかを import_state に記録し、検索と保存はそれに合わせる。
# 初期の kasane は Ruri v3-310M に E5 流の "query: " / "passage: " を付けていた（legacy）。
# 今は Ruri v3-130M にモデルカードどおりの prefix を付ける。28 問の測定で 310M と同等だった
SCHEMES = {
    "legacy": {
        "model": "cl-nagoya/ruri-v3-310m",
        "dim": 768,
        "query": "query: ",
        "passage": "passage: ",
    },
    "ruri-v3-130m": {
        "model": "cl-nagoya/ruri-v3-130m",
        "dim": 512,
        "query": "検索クエリ: ",
        "passage": "検索文書: ",
    },
}
DEFAULT_SCHEME = "ruri-v3-130m"


def embedding_scheme() -> str:
    """DB のベクトルがどの方式（SCHEMES のキー）で作られたかを返す。

    記録のない既存 DB は旧方式（legacy）、まだ DB がなければ既定の方式とみなす。
    """
    path = _resolve_db_path()
    if not path.is_file() or not path.stat().st_size:
        return DEFAULT_SCHEME
    try:
        return get_import_state(EMBEDDING_SCHEME_KEY) or "legacy"
    except sqlite3.Error:
        return "legacy"


def _current_scheme(conn: sqlite3.Connection) -> str:
    row = conn.execute(
        "SELECT state_value FROM import_state WHERE state_key = ?",
        (EMBEDDING_SCHEME_KEY,),
    ).fetchone()
    return row[0] if row else "legacy"


def _create_vec_table(conn: sqlite3.Connection, name: str, dim: int) -> None:
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS {name} USING vec0("
        f"id INTEGER PRIMARY KEY, embedding FLOAT[{dim}])"
    )


def _missing_from_next(conn: sqlite3.Connection, limit: int | None = None) -> list:
    sql = (
        f"SELECT id, chunk_text FROM memories WHERE id NOT IN "
        f"(SELECT id FROM {NEXT_VEC_TABLE}) ORDER BY id"
    )
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    return conn.execute(sql).fetchall()


def _store_next(conn: sqlite3.Connection, pairs) -> int:
    count = 0
    for row_id, embedding in pairs:
        if conn.execute("SELECT 1 FROM memories WHERE id = ?", (row_id,)).fetchone():
            conn.execute(f"DELETE FROM {NEXT_VEC_TABLE} WHERE id = ?", (row_id,))
            conn.execute(
                f"INSERT INTO {NEXT_VEC_TABLE} (id, embedding) VALUES (?, ?)",
                (row_id, _embedding_to_bytes(embedding)),
            )
            count += 1
    return count


def start_reembed(scheme: str) -> None:
    """作り直し先の表を用意する。前回の途中の表があれば続きから使う。"""
    with closing(_get_connection()) as conn, conn:
        _create_vec_table(conn, NEXT_VEC_TABLE, SCHEMES[scheme]["dim"])


def pending_reembed(limit: int) -> list[tuple[int, str]]:
    """作り直し先にまだベクトルがない記憶を、id 順に最大 limit 件返す。"""
    with closing(_get_connection()) as conn:
        return _missing_from_next(conn, limit)


def store_reembed(pairs) -> int:
    """(id, ベクトル) の組を作り直し先に書く。途中で消えた記憶は飛ばす。"""
    with closing(_get_connection()) as conn, conn:
        return _store_next(conn, pairs)


def finish_reembed(scheme: str, encode) -> int:
    """書き込みロックの中で残りを埋め、ベクトルの表を差し替えて方式を切り替える。

    作り直している間に watcher が旧方式で追加した記憶もここで拾う。
    """
    with closing(_get_connection()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        rows = _missing_from_next(conn)
        if rows:
            vectors = encode([text for _, text in rows])
            _store_next(conn, zip([row_id for row_id, _ in rows], vectors))
        conn.execute(
            f"DELETE FROM {NEXT_VEC_TABLE} WHERE id NOT IN (SELECT id FROM memories)"
        )
        conn.execute("DROP TABLE memories_vec")
        _create_vec_table(conn, "memories_vec", SCHEMES[scheme]["dim"])
        conn.execute(
            f"INSERT INTO memories_vec (id, embedding) "
            f"SELECT id, embedding FROM {NEXT_VEC_TABLE}"
        )
        conn.execute(f"DROP TABLE {NEXT_VEC_TABLE}")
        conn.execute(
            "INSERT OR REPLACE INTO import_state VALUES (?, ?)",
            (EMBEDDING_SCHEME_KEY, scheme),
        )
    return len(rows)


def _bigrams(text: str) -> str:
    """本文を重なりのある2文字ずつに区切り、空白でつないで返す（2文字の語の索引用）。"""
    grams = []
    for word in text.split():
        grams.extend(word[i : i + 2] for i in range(len(word) - 1))
    return " ".join(grams)


def _has_bigrams(conn: sqlite3.Connection) -> bool:
    """2文字の語の索引がある DB かを返す（古い DB や未移行の DB では False）。"""
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (BIGRAM_TABLE,),
        ).fetchone()
        is not None
    )


def _index_bigrams(conn: sqlite3.Connection, rows) -> None:
    """(id, 本文) の組を2文字の語の索引に入れる。"""
    conn.executemany(
        f"INSERT INTO {BIGRAM_TABLE}(rowid, grams) VALUES (?, ?)",
        ((row_id, _bigrams(text)) for row_id, text in rows),
    )


def _unindex_bigrams(conn: sqlite3.Connection, ids) -> None:
    """削除した記憶を2文字の語の索引から外す。"""
    if _has_bigrams(conn):
        conn.executemany(f"DELETE FROM {BIGRAM_TABLE} WHERE rowid = ?", ids)


def _backfill_bigrams(conn: sqlite3.Connection) -> int:
    """索引の取りこぼしを埋め、消えた記憶の分を外す。追加した件数を返す。

    旧バージョンの watcher などが索引を更新せずに書き込んだ分もここで追いつく。
    """
    missing = conn.execute(
        f"SELECT id, chunk_text FROM memories "
        f"WHERE id NOT IN (SELECT rowid FROM {BIGRAM_TABLE})"
    ).fetchall()
    _index_bigrams(conn, missing)
    stale = conn.execute(
        f"SELECT rowid FROM {BIGRAM_TABLE} WHERE rowid NOT IN (SELECT id FROM memories)"
    ).fetchall()
    conn.executemany(f"DELETE FROM {BIGRAM_TABLE} WHERE rowid = ?", stale)
    return len(missing)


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

            -- 2文字の語の索引。trigram では引けない「設定」「承認」などを BM25 で並べる
            -- contentless_delete は SQLite 3.43 以上が必要なので使わない（Debian 12 は 3.40）
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_bigram USING fts5(
                grams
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
        # ベクトルの表がまだない新しい DB は、既定の方式で作る
        conn.execute(
            "INSERT OR IGNORE INTO import_state SELECT ?, ? WHERE NOT EXISTS "
            "(SELECT 1 FROM sqlite_master WHERE name = 'memories_vec')",
            (EMBEDDING_SCHEME_KEY, DEFAULT_SCHEME),
        )
        _create_vec_table(conn, "memories_vec", SCHEMES[_current_scheme(conn)]["dim"])
        added = _backfill_bigrams(conn)
        conn.commit()
    if added:
        logger.info(f"Indexed {added} memories for two-character search")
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
            _unindex_bigrams(conn, [(memory_id,) for memory_id in memory_ids])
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
    bigrams = _has_bigrams(conn)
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
        if bigrams:
            _index_bigrams(conn, [(row.lastrowid, chunk.chunk_text)])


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
        scheme = _current_scheme(conn)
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
        if _current_scheme(conn) != scheme:
            raise RuntimeError("Embedding scheme changed during embedding")
        obsolete = [(row_id,) for ids in available.values() for row_id in ids]
        conn.executemany("DELETE FROM memories_vec WHERE id = ?", obsolete)
        conn.executemany("DELETE FROM memories WHERE id = ?", obsolete)
        _unindex_bigrams(conn, obsolete)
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
    with closing(_get_connection(vector=False)) as conn:
        use_bigrams = _has_bigrams(conn)
    if use_bigrams:
        # 2文字の英数字・かな・漢字は2文字の語の索引で BM25 順に引く。
        # 1文字の語や記号を含む語は索引に載らないので下の全件走査に回す
        pairs = [t for t in short if len(t) == 2 and t.isalnum()]
        short = [t for t in short if t not in pairs]
        if pairs:
            candidates.append(
                "SELECT rowid AS id, rank AS relevance "
                f"FROM {BIGRAM_TABLE} WHERE {BIGRAM_TABLE} MATCH ?"
            )
            args.append(normalize_fts_query(" ".join(pairs)))
    if long:
        candidates.append(
            "SELECT rowid AS id, rank AS relevance FROM memories_fts WHERE memories_fts MATCH ?"
        )
        args.append(normalize_fts_query(" ".join(long)))
    if short:
        # 短い語は trigram 索引に載らないので全件走査する。関連度は出現回数で付ける
        # （多いほど小さい値＝上位。FTS5 の rank と同じ向き）
        occurrences = " + ".join(
            "(length(lower(chunk_text)) - length(replace(lower(chunk_text), lower(?), '')))"
            " / length(?)"
            for _ in short
        )
        matches = " OR ".join("instr(lower(chunk_text),lower(?))" for _ in short)
        candidates.append(
            f"SELECT id, -({occurrences}) AS relevance FROM memories WHERE {matches}"
        )
        for term in short:
            args.extend((term, term))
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


def recent_sessions(
    project: str, *, limit: int = 2, exclude: set[str] = frozenset()
) -> list[dict]:
    """同じプロジェクトの直近のセッションを新しい順に返す。各セッションの本文は話した順。"""
    scope, params = _scope(project=project)
    out = []
    with closing(_get_connection(vector=False)) as conn:
        rows = conn.execute(
            f"""
            SELECT m.session_id, max(julianday(m.created_at)) AS last
            FROM memories m WHERE {scope}
            GROUP BY m.session_id ORDER BY last DESC LIMIT ?
            """,
            (*params, limit + len(exclude)),
        ).fetchall()
        for session_id, _ in rows:
            if session_id in exclude:
                continue
            chunks = conn.execute(
                """
                SELECT chunk_text, created_at, metadata FROM memories WHERE session_id = ?
                ORDER BY json_extract(metadata, '$.chunk_index'), id
                """,
                (session_id,),
            ).fetchall()
            meta = json.loads(chunks[-1][2] or "{}")
            out.append(
                {
                    "session_id": session_id,
                    "last": max(c[1] for c in chunks),
                    "source": meta.get("source"),
                    "texts": [c[0] for c in chunks],
                }
            )
            if len(out) >= limit:
                break
    return out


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
