import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta

import pytest

from kasane import chunker, embedder, main, maintenance, search, storage


@pytest.fixture
def db(monkeypatch):
    storage.init_db()
    monkeypatch.setattr(
        embedder, "encode", lambda texts, **kw: [[0.2] * 768 for t in texts]
    )
    return storage.DB_PATH


def insert(sid, text, *, project="a", days=0, source="codex"):
    row = storage.MemoryChunk(
        sid,
        text,
        datetime.now() - timedelta(days=days),
        {"source": source, "project": project, "transcript_mtime": 10},
    )
    storage.insert_chunks([row], [[0.2] * 768])


def test_consecutive_assistants():
    rows = [
        {"role": role, "content": text}
        for role, text in [
            ("user", "question"),
            ("assistant", "progress"),
            ("assistant", "answer"),
            ("user", "next"),
            ("assistant", "second answer"),
        ]
    ]
    assert chunker._create_qa_pairs(rows) == [
        {"human": "question", "assistant": "progress\n\nanswer"},
        {"human": "next", "assistant": "second answer"},
    ]


def test_rebuild_recovers_final_and_preserves_missing(db, tmp_path):
    path = tmp_path / "session.jsonl"
    messages = [
        {
            "type": "session_meta",
            "payload": {"id": "s", "timestamp": "2025-01-01", "cwd": "/tmp/repo"},
        },
        {
            "payload": {
                "type": "message",
                "role": "user",
                "content": "<environment_context>meta</environment_context>質問",
            }
        },
        {
            "payload": {
                "type": "message",
                "role": "assistant",
                "phase": "commentary",
                "content": "調査中",
            }
        },
        {
            "payload": {
                "type": "message",
                "role": "assistant",
                "phase": "final_answer",
                "content": "回答です",
            }
        },
    ]
    path.write_text("".join(json.dumps(m) + "\n" for m in messages))
    for sid, file in [("s", path), ("lost", tmp_path / "missing")]:
        old = storage.MemoryChunk(
            sid,
            "old",
            datetime.now(),
            {
                "source": "codex",
                "transcript_path": str(file),
                "transcript_mtime": path.stat().st_mtime,
            },
        )
        storage.insert_chunks([old], [[0.1] * 768])
    assert maintenance.rebuild()["eligible"] == 1
    assert len(search.lookup("old")) == 1
    report = maintenance.rebuild(apply=True)
    assert report["missing_preserved"] == report["updated"] == 1
    assert search.lookup("回答", project="repo")[0].chunk_text == "Q: 質問\nA: 回答です"
    assert search.lookup("old")[0].session_id == "lost"
    assert maintenance.doctor()["memories"] == 2


def test_jsonrpc_stdio_roundtrip(db):
    insert("s", "設定方法")
    requests = [
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "search_memories",
                "arguments": {"query": "設定", "project": "a"},
            },
        },
    ]
    data = "".join(json.dumps(dict(r, jsonrpc="2.0")) + "\n" for r in requests)
    result = subprocess.run(
        [sys.executable, "-m", "kasane.mcp_server"],
        input=data,
        text=True,
        capture_output=True,
        timeout=5,
        check=True,
        env=dict(os.environ, KASANE_DB_PATH=str(db)),
    )
    responses = [json.loads(line) for line in result.stdout.splitlines()]
    assert [r["id"] for r in responses] == [1, 2, 3]
    assert responses[0]["result"]["protocolVersion"] == "2025-03-26"
    assert responses[1]["result"]["tools"][0]["name"] == "search_memories"
    assert "設定方法" in responses[2]["result"]["content"][0]["text"]


def test_backup_restore_forget_and_pin(db):
    insert("a", "remember this")
    storage.set_import_state("pin:a", "1")
    copy = maintenance.backup()
    assert copy.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        maintenance.backup(copy)
    storage.delete_session("a", forget=True)
    assert main._is_session_current("a", 15)
    assert not search.lookup("remember")
    assert maintenance.doctor()["vectors"] == 0
    assert not storage.pinned_sessions()
    maintenance.restore(copy)
    assert storage.pinned_sessions() == {"a"}
    assert maintenance.doctor()["vectors"] == 1
    assert search.lookup("remember")[0].session_id == "a"


def test_corrupt_restore_does_not_touch_original(db, tmp_path):
    insert("a", "preserved")
    bad = tmp_path / "invalid"
    bad.write_bytes(b"invalid database")
    with pytest.raises(sqlite3.DatabaseError):
        maintenance.restore(bad)
    assert search.lookup("preserved")


def test_daily_backup_idempotent(db):
    insert("a", "kept")
    snapshot = maintenance.daily_backup()
    assert maintenance.daily_backup() == snapshot
    assert maintenance.doctor(snapshot)["memories"] == 1


def test_context_and_scoped_vector(db):
    insert("other", "different", project="b", source="claude")
    insert("a", "first")
    insert("a", "second")
    insert("a", "third")
    assert [r.chunk_text for r in maintenance.context(3, 1, 1)] == [
        "first",
        "second",
        "third",
    ]
    assert [i for i, _ in storage.vec_search([0.2] * 768, project="b")] == [1]
    assert not search.lookup("different", source="codex")


def test_bad_session_isolated_and_retried(db, tmp_path):
    for name, timestamp in [("bad", "not-a-date"), ("good", "2025-01-01")]:
        path = tmp_path / (name + ".jsonl")
        path.write_text(
            json.dumps({"timestamp": timestamp, "role": "human", "content": "test"})
        )
        os.utime(path, (100, 100))
    assert main._import_claude_sessions(tmp_path, min_mtime=0) == (1, 1, None)
    assert storage.get_stats()["total_sessions"] == 1


def test_retrieval_benchmark(db):
    # Exact short Japanese terms, multi-term coverage, duplicate suppression,
    # long-lived decisions and scoping before candidate truncation.
    insert("old", "kasane 認証 設定手順", days=365)
    insert("other", "認証だけ", source="opencode")
    insert("other", "認証だけ", source="opencode")
    for i in range(60):
        insert(str(i), f"kasane unrelated {i}", project="b")
    assert search.lookup("kasane 設定", top_k=1)[0].session_id == "old"
    assert len(search.lookup("認証", source="opencode")) == 1
    assert search.lookup("kasane", project="a", top_k=1)[0].session_id == "old"
    assert not search.lookup("手順", since="90d")
    assert search.lookup("手順", since="400d")
    assert search.lookup("missing 設定")[0].session_id == "old"


def test_resumed_session_keeps_answer_before_first_question():
    pairs = chunker._create_qa_pairs(
        [
            {"role": "assistant", "content": "previous answer"},
            {"role": "user", "content": "new question"},
        ]
    )
    assert pairs[0] == {"human": "", "assistant": "previous answer"}
    assert pairs[1]["human"] == "new question"


def test_long_answer_does_not_split_after_a_short_heading():
    answer = "Header\n\n" + "a" * 2500
    parts = chunker._split_by_boundaries(answer)
    assert len(parts) == 2
    assert "".join(parts) == answer


def test_coverage_compares_whole_answers_across_chunks(db, tmp_path):
    path = tmp_path / "codex.jsonl"
    answer = "heading\n\n" + "回答" * 1300
    path.write_text(
        json.dumps(
            {
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "phase": "final_answer",
                    "content": answer,
                }
            }
        )
        + "\n"
    )
    chunks, _ = chunker.parse_codex_transcript(path)
    main._save_chunks(chunks)
    assert maintenance.codex_coverage() == {
        "checked_sessions": 1,
        "answers": 1,
        "missing_answers": 0,
    }
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE memories SET chunk_text='changed' WHERE id=2")
    assert maintenance.codex_coverage()["missing_answers"] == 1


def test_pin_prioritizes_matching_session(db):
    insert("recent", "recent match")
    insert("important", "pinned match", days=365)
    assert search.lookup("match")[0].session_id == "recent"
    storage.set_import_state("pin:important", "1")
    assert search.lookup("match")[0].session_id == "important"


def test_daily_retention_leaves_manual_backups_alone(db):
    manual = maintenance.backup()
    daily = maintenance.daily_backup()
    for i in range(1, 10):
        (daily.parent / f"2000-01-{i:02d}.bak").touch()
    maintenance.daily_backup()
    assert len(list(daily.parent.glob("*.bak"))) == 7
    assert daily.is_file() and manual.is_file()
