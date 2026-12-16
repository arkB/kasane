import os
import subprocess
import sys
import sqlite3
import time
from pathlib import Path

import pytest

from kasane import main
from kasane.storage import SessionImportInfo


def test_iter_codex_session_files_filters_by_mtime(tmp_path):
    older = tmp_path / "older.jsonl"
    newer = tmp_path / "nested" / "newer.jsonl"
    newer.parent.mkdir()
    older.write_text("{}\n", encoding="utf-8")
    newer.write_text("{}\n", encoding="utf-8")

    older_mtime = 100.0
    newer_mtime = 200.0
    older.touch()
    newer.touch()
    import os

    os.utime(older, (older_mtime, older_mtime))
    os.utime(newer, (newer_mtime, newer_mtime))

    all_files = main._iter_codex_session_files(tmp_path)
    assert all_files == [older, newer]

    filtered_files = main._iter_codex_session_files(tmp_path, min_mtime=150.0)
    assert filtered_files == [newer]


def test_iter_opencode_sessions_filters_by_update_time(tmp_path):
    db_path = tmp_path / "opencode.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.executescript(
        """
        CREATE TABLE session (
            id TEXT PRIMARY KEY,
            time_updated INTEGER NOT NULL,
            time_archived INTEGER
        );
        """
    )
    cursor.executemany(
        "INSERT INTO session (id, time_updated, time_archived) VALUES (?, ?, ?)",
        [
            ("old", 1000, None),
            ("archived", 2000, 3000),
            ("new", 4000, None),
        ],
    )
    conn.commit()
    conn.close()

    all_sessions = main._iter_opencode_sessions(db_path)
    assert all_sessions == [("old", 1000), ("new", 4000)]

    filtered_sessions = main._iter_opencode_sessions(db_path, min_updated_ms=2500)
    assert filtered_sessions == [("new", 4000)]


def test_load_watch_watermark_uses_lookback(monkeypatch):
    monkeypatch.setattr(main.storage, "get_import_state", lambda _key: "600")
    assert main._load_watch_watermark("watch-codex:test") == 300.0


def test_run_watch_cycle_scales_millisecond_timestamps(monkeypatch, tmp_path):
    saved = []
    monkeypatch.setattr(main.storage, "get_import_state", lambda _key: "600")
    monkeypatch.setattr(
        main.storage, "set_import_state", lambda key, value: saved.append((key, value))
    )

    def importer(path, limit, minimum):
        assert (path, limit, minimum) == (tmp_path, 10, 300_000.0)
        return 1, 2, 700_000

    assert main._run_watch_cycle(
        tmp_path, 10, "watch:test", importer, "Test", 1000
    ) == (1, 2)
    assert saved == [("watch:test", "700.0")]


def test_get_state_key_resolves_path(tmp_path):
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    expected = f"watch-codex:{sessions_dir.resolve()}"
    assert main._get_state_key("watch-codex", Path(str(sessions_dir))) == expected


def test_get_latest_codex_mtime(tmp_path):
    older = tmp_path / "older.jsonl"
    newer = tmp_path / "newer.jsonl"
    older.write_text("{}\n", encoding="utf-8")
    newer.write_text("{}\n", encoding="utf-8")

    import os

    os.utime(older, (100.0, 100.0))
    os.utime(newer, (200.0, 200.0))

    assert main._get_latest_codex_mtime(tmp_path) == 200.0


def test_get_latest_opencode_updated_ms(tmp_path):
    db_path = tmp_path / "opencode.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.executescript(
        """
        CREATE TABLE session (
            id TEXT PRIMARY KEY,
            time_updated INTEGER NOT NULL,
            time_archived INTEGER
        );
        """
    )
    cursor.executemany(
        "INSERT INTO session (id, time_updated, time_archived) VALUES (?, ?, ?)",
        [
            ("a", 1000, None),
            ("b", 4000, None),
            ("c", 2000, 3000),
        ],
    )
    conn.commit()
    conn.close()

    assert main._get_latest_opencode_updated_ms(db_path) == 4000


def test_is_settled_uses_settle_window():
    assert main._is_settled(100.0, now=221.0)
    assert not main._is_settled(102.0, now=221.0)


def test_is_session_current(monkeypatch):
    monkeypatch.setattr(
        main.storage,
        "get_session_import_info",
        lambda _session_id: type(
            "Info", (), {"transcript_mtime": 200.0, "chunk_count": 3}
        )(),
    )
    assert main._is_session_current("session-1", 200.0)
    assert main._is_session_current("session-1", 150.0)
    assert not main._is_session_current("session-1", 250.0)


def test_normalize_cli_argv_keeps_regular_query():
    argv = ["kasane.main", "search", "--query", "watch-all", "--top-k", "3"]
    assert main._normalize_cli_argv(argv) == argv


def test_normalize_cli_argv_handles_hyphen_only_query():
    argv = ["kasane.main", "search", "--query", "---", "--top-k", "2"]
    assert main._normalize_cli_argv(argv) == [
        "kasane.main",
        "search",
        "--query=---",
        "--top-k",
        "2",
    ]


def test_main_import_does_not_import_sentence_transformers():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import kasane.main, sys; "
                "assert 'sentence_transformers' not in sys.modules"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == ""


def test_main_save_failure_exits_zero(monkeypatch):
    def fail_save(_args):
        raise RuntimeError("save failed")

    monkeypatch.setattr(sys, "argv", ["kasane", "save", "--transcript", "missing.jsonl"])
    monkeypatch.setattr(main, "cmd_save", fail_save)

    with pytest.raises(SystemExit) as exc_info:
        main.main()

    assert exc_info.value.code == 0


def test_iter_claude_session_files_includes_normal_files(tmp_path):
    project_dir = tmp_path / "-home-user-myproject"
    project_dir.mkdir()
    f1 = project_dir / "session-a.jsonl"
    f2 = project_dir / "session-b.jsonl"
    f1.write_text("{}\n", encoding="utf-8")
    f2.write_text("{}\n", encoding="utf-8")
    os.utime(f1, (100.0, 100.0))
    os.utime(f2, (200.0, 200.0))

    files = main._iter_claude_session_files(tmp_path)
    assert files == [f1, f2]


def test_iter_claude_session_files_excludes_subagents(tmp_path):
    project_dir = tmp_path / "-home-user-myproject"
    session_uuid_dir = project_dir / "session-uuid-1"
    subagents_dir = session_uuid_dir / "subagents"
    subagents_dir.mkdir(parents=True)

    normal = project_dir / "session-top.jsonl"
    subagent = subagents_dir / "sub.jsonl"
    normal.write_text("{}\n", encoding="utf-8")
    subagent.write_text("{}\n", encoding="utf-8")
    os.utime(normal, (100.0, 100.0))
    os.utime(subagent, (200.0, 200.0))

    files = main._iter_claude_session_files(tmp_path)
    assert files == [normal]
    assert subagent not in files


def test_iter_claude_session_files_respects_min_mtime(tmp_path):
    f_old = tmp_path / "old.jsonl"
    f_new = tmp_path / "new.jsonl"
    f_old.write_text("{}\n", encoding="utf-8")
    f_new.write_text("{}\n", encoding="utf-8")
    os.utime(f_old, (100.0, 100.0))
    os.utime(f_new, (300.0, 300.0))

    filtered = main._iter_claude_session_files(tmp_path, min_mtime=200.0)
    assert filtered == [f_new]
    assert f_old not in filtered


def test_get_latest_claude_mtime(tmp_path):
    f1 = tmp_path / "a.jsonl"
    f2 = tmp_path / "b.jsonl"
    f1.write_text("{}\n", encoding="utf-8")
    f2.write_text("{}\n", encoding="utf-8")
    os.utime(f1, (100.0, 100.0))
    os.utime(f2, (500.0, 500.0))

    assert main._get_latest_claude_mtime(tmp_path) == 500.0


def test_get_latest_claude_mtime_empty(tmp_path):
    assert main._get_latest_claude_mtime(tmp_path) is None


def test_seed_claude_watch_state_seeds_when_no_state(tmp_path, monkeypatch):
    f = tmp_path / "session.jsonl"
    f.write_text("{}\n", encoding="utf-8")
    os.utime(f, (999.0, 999.0))

    monkeypatch.setattr(main.storage, "get_import_state", lambda _key: None)
    saved = {}
    monkeypatch.setattr(
        main.storage,
        "set_import_state",
        lambda key, value: saved.update({key: value}),
    )

    state_key = main._seed_claude_watch_state(tmp_path)
    expected_key = main._get_state_key("watch-claude", tmp_path)
    assert state_key == expected_key
    assert saved.get(expected_key) == "999.0"


def test_seed_claude_watch_state_skips_when_state_exists(tmp_path, monkeypatch):
    class FakeState:
        state_value = "123"

    monkeypatch.setattr(main.storage, "get_import_state", lambda _key: FakeState())
    saved = {}
    monkeypatch.setattr(
        main.storage,
        "set_import_state",
        lambda key, value: saved.update({key: value}),
    )

    main._seed_claude_watch_state(tmp_path)
    assert saved == {}


def test_import_claude_sessions_skips_unsettled_file(tmp_path, monkeypatch):
    f = tmp_path / "fresh.jsonl"
    f.write_text(
        '{"role": "human", "content": "q"}\n'
        '{"role": "assistant", "content": "a"}\n',
        encoding="utf-8",
    )
    # mtime = now → not settled
    os.utime(f, (time.time(), time.time()))

    monkeypatch.setattr(main.storage, "init_db", lambda: None)
    monkeypatch.setattr(main.storage, "get_session_import_info", lambda _sid: None)

    imported, skipped, max_mtime = main._import_claude_sessions(tmp_path)
    assert imported == 0
    assert skipped == 1
    assert max_mtime is None


def test_import_claude_sessions_skips_current_session(tmp_path, monkeypatch):
    f = tmp_path / "settled.jsonl"
    f.write_text(
        '{"role": "human", "content": "q"}\n'
        '{"role": "assistant", "content": "a"}\n',
        encoding="utf-8",
    )
    # mtime older than settle window
    old_mtime = time.time() - 300
    os.utime(f, (old_mtime, old_mtime))

    monkeypatch.setattr(main.storage, "init_db", lambda: None)
    monkeypatch.setattr(
        main.storage,
        "get_session_import_info",
        lambda _sid: SessionImportInfo(chunk_count=1, transcript_mtime=old_mtime),
    )

    imported, skipped, max_mtime = main._import_claude_sessions(tmp_path)
    assert imported == 0
    assert skipped == 1
    assert max_mtime == pytest.approx(old_mtime, rel=1e-3)


def test_main_non_save_failure_exits_nonzero(monkeypatch):
    def fail_stats(_args):
        raise RuntimeError("stats failed")

    monkeypatch.setattr(sys, "argv", ["kasane", "stats"])
    monkeypatch.setattr(main, "cmd_stats", fail_stats)

    with pytest.raises(SystemExit) as exc_info:
        main.main()

    assert exc_info.value.code != 0


def test_cmd_search_passes_no_vector_to_hybrid_search(monkeypatch, capsys):
    calls = []

    def fake_hybrid_search(query, top_k=5, use_vector=True):
        assert "sentence_transformers" not in sys.modules
        calls.append((query, top_k, use_vector))
        return [
            type(
                "Result",
                (),
                {
                    "score": 0.25,
                    "created_at": type(
                        "CreatedAt", (), {"strftime": lambda _self, _fmt: "2026-01-02"}
                    )(),
                    "session_id": "session-1",
                    "chunk_text": "Q: test\nA: result",
                    "metadata": {},
                },
            )()
        ]

    monkeypatch.setattr(main.storage, "init_db", lambda: None)
    monkeypatch.setattr(main.search, "hybrid_search", fake_hybrid_search)
    monkeypatch.setattr(
        sys,
        "argv",
        ["kasane", "search", "--query", "Tailscale 設定", "--top-k", "3", "--no-vector"],
    )

    main.main()

    assert calls == [("Tailscale 設定", 3, False)]
    output = capsys.readouterr().out
    assert "[1/1] score=0.2500 | 2026-01-02 | source=? | session=session-1" in output
    assert "Q: test\nA: result" in output


def test_iter_agy_session_files_prefers_full_transcript(tmp_path):
    conv1_logs = tmp_path / "conv-1" / ".system_generated" / "logs"
    conv2_logs = tmp_path / "conv-2" / ".system_generated" / "logs"
    conv1_logs.mkdir(parents=True)
    conv2_logs.mkdir(parents=True)

    c1_short = conv1_logs / "transcript.jsonl"
    c1_full = conv1_logs / "transcript_full.jsonl"
    c2_short = conv2_logs / "transcript.jsonl"
    c1_short.write_text("{}\n", encoding="utf-8")
    c1_full.write_text("{}\n", encoding="utf-8")
    c2_short.write_text("{}\n", encoding="utf-8")
    os.utime(c1_short, (100.0, 100.0))
    os.utime(c1_full, (150.0, 150.0))
    os.utime(c2_short, (200.0, 200.0))

    assert main._iter_agy_session_files(tmp_path) == [c1_full, c2_short]
    assert main._iter_agy_session_files(tmp_path, min_mtime=175.0) == [c2_short]
