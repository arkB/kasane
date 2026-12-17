import os
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from kasane import storage
from kasane.storage import (
    get_stats,
    get_import_state,
    MemoryChunk,
    delete_session,
    get_session_import_info,
    init_db,
    insert_chunks,
    normalize_fts_query,
    set_import_state,
)

DEFAULT_DB_PATH = storage.DB_PATH


@pytest.fixture(autouse=True)
def temp_db(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        monkeypatch.setattr(storage, "DB_PATH", db_path)
        init_db()
        yield db_path


def _get_connection_with_vec(db_path):
    import sqlite3

    conn = sqlite3.connect(str(db_path))
    conn.enable_load_extension(True)
    import sqlite_vec

    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def test_init_db_creates_tables(temp_db):
    import sqlite3

    conn = sqlite3.connect(str(temp_db))
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = {row[0] for row in cursor.fetchall()}
    assert "memories" in tables
    assert "memories_fts" in tables
    assert "memories_vec" in tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='trigger'")
    triggers = {row[0] for row in cursor.fetchall()}
    assert "memories_ai" in triggers
    assert "memories_ad" in triggers
    assert "memories_au" in triggers
    cursor.execute("SELECT name FROM sqlite_master WHERE type='index'")
    indexes = {row[0] for row in cursor.fetchall()}
    assert "idx_memories_source" in indexes
    assert "idx_memories_project" in indexes
    assert "idx_memories_cwd" in indexes
    assert "idx_memories_created_at" in indexes
    conn.close()


def test_resolve_db_path_uses_default_when_env_unset(monkeypatch):
    monkeypatch.delenv("KASANE_DB_PATH", raising=False)
    monkeypatch.setattr(storage, "DB_PATH", DEFAULT_DB_PATH)

    expected_current_default = Path(__file__).resolve().parents[1] / "data" / "memory.db"

    assert storage._resolve_db_path() == DEFAULT_DB_PATH
    assert storage._resolve_db_path() == expected_current_default


def test_resolve_db_path_uses_env_when_set(monkeypatch, tmp_path):
    custom_db_path = tmp_path / "custom-memory.db"
    monkeypatch.setenv("KASANE_DB_PATH", str(custom_db_path))

    assert storage._resolve_db_path() == custom_db_path


def test_env_db_path_supports_init_insert_and_stats(monkeypatch, tmp_path):
    custom_db_path = tmp_path / "custom-memory.db"
    monkeypatch.setenv("KASANE_DB_PATH", str(custom_db_path))

    init_db()
    chunks = [
        MemoryChunk(
            session_id="env123",
            chunk_text="Q: Env?\nA: Works.",
            created_at=datetime(2025, 1, 1, 12, 0, 0),
            metadata={"transcript_path": "/tmp/env.jsonl", "chunk_index": 0},
        )
    ]
    insert_chunks(chunks, [[0.2] * 768])

    stats = get_stats()
    assert custom_db_path.exists()
    assert stats["total_memories"] == 1
    assert stats["total_sessions"] == 1
    assert stats["db_size_bytes"] == custom_db_path.stat().st_size


def test_insert_chunks_and_sync_ids(temp_db):
    chunks = [
        MemoryChunk(
            session_id="test123",
            chunk_text="Q: Test?\nA: Answer.",
            created_at=datetime(2025, 1, 1, 12, 0, 0),
            metadata={"transcript_path": "/tmp/test.jsonl", "chunk_index": 0},
        )
    ]
    embeddings = [[0.1] * 768]
    insert_chunks(chunks, embeddings)
    conn = _get_connection_with_vec(temp_db)
    cursor = conn.cursor()
    cursor.execute("SELECT id, session_id, chunk_text, created_at FROM memories")
    row = cursor.fetchone()
    assert row is not None
    memory_id = row[0]
    assert row[1] == "test123"
    assert row[2] == "Q: Test?\nA: Answer."
    cursor.execute("SELECT id FROM memories_vec WHERE id = ?", (memory_id,))
    vec_row = cursor.fetchone()
    assert vec_row is not None
    conn.close()


def test_created_at_is_explicit(temp_db):
    explicit_time = datetime(2025, 3, 15, 10, 30, 45)
    chunks = [
        MemoryChunk(
            session_id="timecheck",
            chunk_text="Test",
            created_at=explicit_time,
            metadata={},
        )
    ]
    insert_chunks(chunks, [[0.0] * 768])
    import sqlite3

    conn = sqlite3.connect(str(temp_db))
    cursor = conn.cursor()
    cursor.execute("SELECT created_at FROM memories WHERE session_id = 'timecheck'")
    result = cursor.fetchone()[0]
    assert "2025-03-15" in result
    conn.close()


def test_get_session_import_info(temp_db):
    chunks = [
        MemoryChunk(
            session_id="meta123",
            chunk_text="Q: Q?\nA: A.",
            created_at=datetime(2025, 1, 1),
            metadata={
                "transcript_path": "/tmp/t.jsonl",
                "chunk_index": 0,
                "transcript_mtime": 123.4,
            },
        )
    ]
    insert_chunks(chunks, [[0.1] * 768])
    info = get_session_import_info("meta123")
    assert info is not None
    assert info.chunk_count == 1
    assert info.transcript_mtime == 123.4


def test_delete_session(temp_db):
    chunks = [
        MemoryChunk(
            session_id="delete123",
            chunk_text="Q: Q?\nA: A.",
            created_at=datetime(2025, 1, 1),
            metadata={"transcript_path": "/tmp/t.jsonl", "chunk_index": 0},
        )
    ]
    insert_chunks(chunks, [[0.1] * 768])
    delete_session("delete123")
    assert get_session_import_info("delete123") is None


def test_import_state_round_trip(temp_db):
    assert get_import_state("watch-codex:test") is None
    set_import_state("watch-codex:test", "123.4")
    assert get_import_state("watch-codex:test") == "123.4"

    set_import_state("watch-codex:test", "456.7")
    assert get_import_state("watch-codex:test") == "456.7"


def test_normalize_fts_query_quotes_terms():
    assert normalize_fts_query("watch-all watcher") == '"watch-all" OR "watcher"'
    assert normalize_fts_query('foo "bar"') == '"foo" OR """bar"""'
    assert normalize_fts_query("   ") == ""


def test_journal_mode_is_wal_after_init_db(temp_db):
    """init_db() 後に journal_mode が WAL になっていることを確認する。"""
    import sqlite3

    conn = sqlite3.connect(str(temp_db))
    cursor = conn.cursor()
    cursor.execute("PRAGMA journal_mode")
    result = cursor.fetchone()[0]
    conn.close()
    assert result == "wal"


def test_short_terms_rank_by_occurrence_count(temp_db):
    """2文字の語は新しさではなく出現回数で並ぶ。"""
    texts = [
        (datetime(2025, 1, 1), "Q: 承認の流れ\nA: 承認して、もう一度承認する"),
        (datetime(2025, 6, 1), "Q: 最近の話\nA: 承認は一回だけ"),
    ]
    chunks = [
        MemoryChunk(session_id=f"s{i}", chunk_text=text, created_at=created,
                    metadata={"transcript_path": f"/tmp/{i}.jsonl", "chunk_index": 0})
        for i, (created, text) in enumerate(texts)
    ]
    insert_chunks(chunks, [[0.1] * 768] * len(chunks))
    ids = [row_id for row_id, _ in storage.fts_search("承認")]
    assert ids == [1, 2]


def _chunk(session_id: str, text: str, created: datetime = datetime(2025, 1, 1)) -> MemoryChunk:
    return MemoryChunk(session_id=session_id, chunk_text=text, created_at=created,
                       metadata={"transcript_path": f"/tmp/{session_id}.jsonl", "chunk_index": 0})


def _bigram_ids(db_path) -> set[int]:
    import sqlite3

    with sqlite3.connect(db_path) as conn:
        return {row[0] for row in conn.execute("SELECT rowid FROM memories_bigram")}


def test_two_character_index_follows_insert_and_delete(temp_db):
    """2文字の語の索引は保存・削除に追従する。"""
    insert_chunks([_chunk("a", "Q: 設定\nA: 設定した"), _chunk("b", "Q: 別件\nA: 設定")], [[0.1] * 768] * 2)
    assert _bigram_ids(temp_db) == {1, 2}
    delete_session("a")
    assert _bigram_ids(temp_db) == {2}
    assert [row_id for row_id, _ in storage.fts_search("設定")] == [2]


def test_two_character_index_is_backfilled_for_rows_written_by_old_versions(temp_db):
    """索引を知らない旧バージョンが書いた記憶も、次の init_db で引けるようになる。"""
    import sqlite3

    with sqlite3.connect(temp_db) as conn:
        conn.execute(
            "INSERT INTO memories (session_id, chunk_text, created_at, metadata) VALUES (?,?,?,?)",
            ("old", "Q: 認証の話\nA: 認証を直す", "2025-01-01T00:00:00", "{}"),
        )
    assert _bigram_ids(temp_db) == set()
    init_db()
    assert _bigram_ids(temp_db) == {1}
    assert [row_id for row_id, _ in storage.fts_search("認証")] == [1]


def test_search_falls_back_when_two_character_index_is_missing(temp_db):
    """索引のない古い DB でも、2文字の語は全件走査で引ける。"""
    import sqlite3

    insert_chunks([_chunk("a", "Q: 端末\nA: 端末をつないだ")], [[0.1] * 768])
    with sqlite3.connect(temp_db) as conn:
        conn.execute("DROP TABLE memories_bigram")
    assert [row_id for row_id, _ in storage.fts_search("端末")] == [1]


def test_symbols_and_single_characters_use_full_scan(temp_db):
    """記号を含む語や1文字の語は索引に載らないので全件走査で引く。"""
    insert_chunks([_chunk("a", "Q: C#の話\nA: 型の話")], [[0.1] * 768])
    assert [row_id for row_id, _ in storage.fts_search("C#")] == [1]
    assert [row_id for row_id, _ in storage.fts_search("型")] == [1]


def test_new_database_uses_default_scheme_and_old_one_stays_legacy(tmp_path, monkeypatch):
    """新しい DB は既定の方式（512 次元）、記録のない既存 DB は旧方式のまま。"""
    import sqlite3

    monkeypatch.setattr(storage, "DEFAULT_SCHEME", "ruri-v3-130m")
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "new.db")
    assert storage.embedding_scheme() == "ruri-v3-130m"
    init_db()
    insert_chunks([_chunk("a", "Q: x\nA: y")], [[0.1] * 512])
    assert storage.vec_search([0.1] * 512)[0][0] == 1
    with sqlite3.connect(tmp_path / "new.db") as conn:
        conn.execute("DELETE FROM import_state WHERE state_key = 'embedding_scheme'")
    init_db()
    assert storage.embedding_scheme() == "legacy"


def test_reembed_swaps_to_new_model_after_replacing_every_vector(temp_db, monkeypatch):
    """reembed は全件を新しい方式で別の表に作り、最後に差し替える。途中で増えた記憶も拾う。"""
    import struct

    from kasane import embedder, maintenance

    insert_chunks([_chunk(s, f"Q: {s}\nA: {s}") for s in "abc"], [[0.1] * 768] * 3)
    monkeypatch.setattr(storage, "DEFAULT_SCHEME", "ruri-v3-130m")
    calls = []

    def fake_encode(texts, prefix="passage", scheme=None):
        calls.append((len(texts), scheme))
        if len(calls) == 1:  # 作り直しの途中で watcher が旧方式の記憶を足した想定
            insert_chunks([_chunk("d", "Q: d\nA: d")], [[0.1] * 768])
            # 途中の検索は旧方式のまま動く
            assert len(storage.vec_search([0.1] * 768)) == 4
        return [[0.9] * 512 for _ in texts]

    monkeypatch.setattr(embedder, "encode", fake_encode)
    monkeypatch.setattr(maintenance, "backup", lambda: temp_db.with_suffix(".bak"))
    assert maintenance.reembed() == {
        "scheme": "legacy", "target": "ruri-v3-130m", "memories": 3, "eligible": 3
    }
    result = maintenance.reembed(apply=True, batch=2)
    assert result == {"scheme": "ruri-v3-130m", "memories": 3, "reembedded": 4}
    assert {scheme for _, scheme in calls} == {"ruri-v3-130m"}
    assert storage.embedding_scheme() == "ruri-v3-130m"
    conn = _get_connection_with_vec(temp_db)
    blobs = [blob for (blob,) in conn.execute("SELECT embedding FROM memories_vec")]
    assert len(blobs) == 4
    assert {round(v, 1) for blob in blobs for v in struct.unpack("512f", blob)} == {0.9}
    assert not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'memories_vec_next'"
    ).fetchone()
    assert len(storage.vec_search([0.9] * 512)) == 4
    assert maintenance.reembed(apply=True)["reembedded"] == 0


def test_reembed_resumes_after_interruption(temp_db, monkeypatch):
    """途中で止まっても旧方式のまま検索でき、再実行すると残りだけ作る。"""
    from kasane import embedder, maintenance

    insert_chunks([_chunk(s, f"Q: {s}\nA: {s}") for s in "abc"], [[0.1] * 768] * 3)
    monkeypatch.setattr(storage, "DEFAULT_SCHEME", "ruri-v3-130m")
    monkeypatch.setattr(maintenance, "backup", lambda: temp_db.with_suffix(".bak"))
    seen = []

    def failing(texts, prefix="passage", scheme=None):
        if seen:
            raise KeyboardInterrupt
        seen.extend(texts)
        return [[0.9] * 512 for _ in texts]

    monkeypatch.setattr(embedder, "encode", failing)
    with pytest.raises(KeyboardInterrupt):
        maintenance.reembed(apply=True, batch=2)
    assert storage.embedding_scheme() == "legacy"
    assert len(storage.vec_search([0.1] * 768)) == 3

    rest = []
    monkeypatch.setattr(
        embedder, "encode",
        lambda texts, prefix="passage", scheme=None: rest.extend(texts) or [[0.9] * 512 for _ in texts],
    )
    assert maintenance.reembed(apply=True, batch=2)["reembedded"] == 1
    assert len(seen) == 2 and len(rest) == 1
    assert storage.embedding_scheme() == "ruri-v3-130m"


def test_save_retries_when_scheme_changes_during_embedding(temp_db):
    """ベクトル化の途中で方式が切り替わったら、その保存は捨てて次の周期にやり直す。"""
    import sqlite3

    with sqlite3.connect(temp_db) as conn:
        conn.execute("UPDATE import_state SET state_value='legacy' WHERE state_key='embedding_scheme'")

    def encode(texts, prefix="passage"):
        with sqlite3.connect(temp_db) as conn:
            conn.execute("UPDATE import_state SET state_value='ruri-v3-130m' WHERE state_key='embedding_scheme'")
        return [[0.1] * 768 for _ in texts]

    with pytest.raises(RuntimeError, match="scheme changed"):
        storage.sync_session([_chunk("a", "Q: x\nA: y")], encode)
    assert storage.get_session_import_info("a") is None
