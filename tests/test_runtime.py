from datetime import datetime
import os
import socket
import sqlite3
import subprocess
import sys

import pytest

from kasane import embedder, main, mcp_server, search, search_server, storage


def chunks(mtime, *texts):
    return [
        storage.MemoryChunk(
            "session",
            text,
            datetime(2026, 1, 1),
            {"transcript_mtime": mtime, "chunk_index": index},
        )
        for index, text in enumerate(texts)
    ]


@pytest.fixture
def encoded(monkeypatch):
    storage.init_db()
    calls = []

    def encode(texts, prefix):
        calls.append(texts)
        return [[0.1] * 768 for _ in texts]

    monkeypatch.setattr(embedder, "encode", encode)
    return calls


def test_delta_reuses_vectors_handles_duplicates_and_removes_old_rows(encoded):
    main._save_chunks(chunks(1, "same", "same", "obsolete"))
    old = storage.fts_search("same")
    main._save_chunks(chunks(2, "same", "added", "same"))
    main._save_chunks(chunks(3, "same", "added"))
    assert encoded == [["same", "same", "obsolete"], ["added"]]
    assert storage.fts_search("same") == old[:1]
    assert not storage.fts_search("obsolete")
    assert len(storage.vec_search([0.1] * 768)) == 2
    assert storage.get_session_import_info("session").transcript_mtime == 3
    assert not main._save_chunks(chunks(2, "old", "old", "old"))


@pytest.mark.parametrize("stage", ["encode", "write", "incomplete"])
def test_failure_preserves_old_session_and_indexes(encoded, monkeypatch, stage):
    main._save_chunks(chunks(1, "original"))

    def fail(texts, prefix):
        if stage == "encode":
            raise RuntimeError("embedding failed")
        return [[0.1]] if stage == "write" else []

    monkeypatch.setattr(embedder, "encode", fail)
    with pytest.raises((RuntimeError, sqlite3.Error, ValueError)):
        main._save_chunks(chunks(2, "changed"))
    assert storage.get_session_import_info("session").transcript_mtime == 1
    assert storage.fts_search("original") == [(1, 1)]
    assert not storage.fts_search("changed")
    assert storage.vec_search([0.1] * 768)[0][0] == 1


def test_config_and_environment_precedence(tmp_path, monkeypatch):
    storage.DB_CONFIG.write_text(str(tmp_path / "configured.db"))
    assert storage._resolve_db_path() == tmp_path / "configured.db"
    monkeypatch.setenv("KASANE_DB_PATH", str(tmp_path / "override.db"))
    assert storage._resolve_db_path() == tmp_path / "override.db"


def test_cli_and_mcp_use_fts_without_cold_start(encoded, monkeypatch):
    main._save_chunks(chunks(1, "kasane CLI"))
    calls = []
    monkeypatch.setattr(
        search_server, "request_search", lambda *a, **kw: calls.append(a)
    )
    monkeypatch.setattr(search, "encode", lambda *a, **kw: pytest.fail("cold start"))
    assert search.lookup("kasane")
    assert not calls
    assert "kasane CLI" in mcp_server._format_search_results("kasane", 5, True)
    assert len(calls) == 1
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from kasane import search; assert search.lookup('kasane'); "
            "assert not {'numpy', 'torch', 'sqlite_vec'} & sys.modules.keys()",
        ],
        env=dict(os.environ, KASANE_DB_PATH=str(storage.DB_PATH)),
        check=True,
    )


def test_busy_model_does_not_block_query(monkeypatch):
    monkeypatch.setattr(embedder, "_model", object())
    with embedder._encode_lock, pytest.raises(RuntimeError, match="busy"):
        embedder.encode("query", prefix="query")


@pytest.mark.parametrize("source", ["codex", "claude", "opencode"])
def test_watcher_limit_drains_oldest_settled_first(
    source, encoded, tmp_path, monkeypatch
):
    now = 2000
    monkeypatch.setattr(main.time, "time", lambda: now)
    times = [100, 800, 1950]
    path = tmp_path
    if source == "opencode":
        path = tmp_path / "sessions.db"
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE session(id, time_updated, time_archived)")
            conn.executemany(
                "INSERT INTO session VALUES (?, ?, NULL)",
                [(str(t), t * 1000) for t in times],
            )
        monkeypatch.setattr(
            main.chunker,
            "parse_opencode_session",
            lambda db, sid: (chunks(int(sid), sid), None),
        )
    else:
        for t in times:
            file = tmp_path / f"{t}.jsonl"
            file.touch()
            os.utime(file, (t, t))
        monkeypatch.setattr(
            main.chunker,
            f"_extract_{source}_session_info",
            lambda file: ("session", None),
        )
        parser = "parse_transcript" if source == "claude" else "parse_codex_transcript"
        monkeypatch.setattr(
            main.chunker, parser, lambda file: (chunks(int(file.stem), file.stem), None)
        )
    importer = getattr(main, f"_import_{source}_sessions")

    def cycle():
        main._run_watch_cycle(
            path, 1, "state", importer, source, 1000 if source == "opencode" else 1
        )
        return float(storage.get_import_state("state"))

    assert cycle() == 100
    assert cycle() == 800
    assert cycle() == 800
    now += 121
    assert cycle() == 1950


def test_two_character_search(encoded):
    main._save_chunks(chunks(1, "以前の設定"))
    assert search.lookup("設定")[0].chunk_text == "以前の設定"


def test_long_paragraphs_are_bounded_without_truncation():
    question = "あ" * 3500
    answer = "xyz" * 2100
    result = main.chunker._split_into_chunks(
        [{"human": question, "assistant": answer}], "session", datetime.now(), "path"
    )
    assert max(len(c.chunk_text) for c in result) <= main.chunker.MAX_CHUNK_CHARS
    assert "".join(c.chunk_text[3:].split("\nA: ")[0] for c in result) == question
    assert "".join(c.chunk_text.split("\nA: ")[1] for c in result) == answer


def test_warm_search_is_shared_by_cli_and_mcp(encoded, monkeypatch, capsys):
    main._save_chunks(chunks(1, "warm result"))
    monkeypatch.setattr(search, "encode", lambda *a, **kw: [0.1] * 768)
    search_server.start_search_server()
    monkeypatch.setattr(
        sys, "argv", ["kasane", "search", "--vector", "--query", "unrelated"]
    )
    main.main()
    assert "warm result" in capsys.readouterr().out
    assert "warm result" in mcp_server._format_search_results("unrelated", 1, True)
    assert not search.lookup("unrelated")
    with pytest.raises(RuntimeError, match="already active"):
        search_server.start_search_server()


def test_concurrent_update_does_not_overwrite_newer_commit(encoded, monkeypatch):
    main._save_chunks(chunks(1, "first"))

    def interleaved(texts, prefix):
        storage.sync_session(chunks(3, "newest"), lambda *a, **kw: [[0.1] * 768])
        return [[0.2] * 768]

    monkeypatch.setattr(embedder, "encode", interleaved)
    with pytest.raises(RuntimeError, match="changed during embedding"):
        main._save_chunks(chunks(2, "middle"))
    assert storage.fts_search("newest")
    assert not storage.fts_search("middle")


def test_failing_file_holds_cursor_then_gives_up(encoded, tmp_path, monkeypatch):
    monkeypatch.setattr(main.time, "time", lambda: 2000)
    for t in (100, 500, 900):
        file = tmp_path / f"{t}.jsonl"
        file.touch()
        os.utime(file, (t, t))
    monkeypatch.setattr(
        main.chunker, "_extract_codex_session_info", lambda file: (file.stem, None)
    )
    attempts = []

    def parse(file):
        if file.stem == "500":
            attempts.append(file)
            raise TypeError("malformed")
        return chunks(int(file.stem), file.stem), None

    monkeypatch.setattr(main.chunker, "parse_codex_transcript", parse)
    # The newer file still imports, but the cursor waits before the failure.
    assert main._import_codex_sessions(tmp_path, None, 0)[2] == 100
    assert main._import_codex_sessions(tmp_path, None, 0)[2] == 100
    # After the last allowed attempt the cursor moves past the broken file.
    assert main._import_codex_sessions(tmp_path, None, 0)[2] == 900
    assert main._import_codex_sessions(tmp_path, None, 0)[2] == 900
    assert len(attempts) == main.MAX_IMPORT_ATTEMPTS
    # A changed file is tried again.
    os.utime(tmp_path / "500.jsonl", (600, 600))
    main._import_codex_sessions(tmp_path, None, 0)
    assert len(attempts) == main.MAX_IMPORT_ATTEMPTS + 1


def test_failing_opencode_session_holds_cursor(encoded, tmp_path, monkeypatch):
    monkeypatch.setattr(main.time, "time", lambda: 2000)
    db = tmp_path / "sessions.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE session(id, time_updated, time_archived)")
        conn.executemany(
            "INSERT INTO session VALUES (?, ?, NULL)",
            [(str(t), t * 1000) for t in (100, 500, 900)],
        )

    def parse(db_path, sid):
        if sid == "500":
            raise TypeError("malformed")
        return chunks(int(sid), sid), None

    monkeypatch.setattr(main.chunker, "parse_opencode_session", parse)
    results = [main._import_opencode_sessions(db, None, 0)[2] for _ in range(3)]
    assert results == [100_000, 100_000, 900_000]


def test_stale_socket_probe_errors_are_recovered(tmp_path, monkeypatch):
    path = tmp_path / "stale.sock"
    monkeypatch.setenv("KASANE_SEARCH_SOCKET", str(path))
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(path))
    stale.close()

    def timeout(self, address):
        raise socket.timeout("timed out")

    with monkeypatch.context() as patch:
        patch.setattr(socket.socket, "connect", timeout)
        search_server.start_search_server()
    assert path.is_socket()


def test_search_server_starts_when_worker_config_fails(monkeypatch):
    started = []

    def broken():
        raise ValueError("bad idle seconds")

    monkeypatch.setattr(embedder, "configure_watcher", broken)
    monkeypatch.setattr(search_server, "start_search_server", lambda: started.append(1))
    main._start_warm_search()
    assert started == [1]
