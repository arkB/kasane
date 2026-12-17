import io
import json
import sys
from datetime import datetime, timezone

from kasane import hook, main, storage


def _insert(sid: str, text: str, *, project: str = "kasane", source: str = "codex"):
    chunk = storage.MemoryChunk(
        sid,
        text,
        datetime.now(timezone.utc),
        {"source": source, "project": project, "cwd": f"/tmp/{project}", "transcript_mtime": 10},
    )
    storage.insert_chunks([chunk], [[0.1] * 768])


def test_hook_context_emits_claude_hook_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    storage.init_db()
    _insert("s1", "Q: Tailscale 設定手順\nA: systemd で起動します")

    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(json.dumps({"prompt": "Tailscale 設定手順", "cwd": "/tmp/kasane"})),
    )
    monkeypatch.setattr(sys, "argv", ["kasane", "hook-context"])

    main.main()
    payload = json.loads(capsys.readouterr().out)
    out = payload["hookSpecificOutput"]
    assert out["hookEventName"] == "UserPromptSubmit"
    assert "<kasane_memories>" in out["additionalContext"]
    assert "Tailscale 設定手順" in out["additionalContext"]


def test_hook_context_skips_short_and_slash_prompts(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    storage.init_db()
    _insert("s1", "はい OK /help")

    assert hook.build_context("はい") == ""
    assert hook.build_context("OK") == ""
    assert hook.build_context("/help") == ""
    assert hook.build_context("<task-notification>\n<status>completed</status> はい OK") == ""


def test_hook_context_respects_min_score_and_max_chars(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    storage.init_db()
    _insert("s1", "Tailscale " + "設定" * 300)

    assert hook.build_context("Tailscale", min_score=0.9) == ""
    bounded = hook.build_context("Tailscale", min_score=0.01, max_chars=250)
    assert len(bounded) <= 260
    assert bounded.startswith("<kasane_memories>")
    assert bounded.endswith("</kasane_memories>")


def test_hook_context_silent_when_db_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "missing.db")
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"prompt": "Tailscale 設定"}))
    )
    monkeypatch.setattr(sys, "argv", ["kasane", "hook-context"])

    main.main()
    assert capsys.readouterr().out == ""
    assert not (tmp_path / "missing.db").exists()


def test_hook_context_match_cwd_filters_by_project(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    storage.init_db()
    _insert("s1", "deploy手順 alpha", project="alpha")
    _insert("s2", "deploy手順 beta", project="beta")

    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(json.dumps({"prompt": "deploy手順", "cwd": "/tmp/beta"})),
    )
    monkeypatch.setattr(
        sys, "argv", ["kasane", "hook-context", "--match-cwd", "--format", "text"]
    )

    main.main()
    out = capsys.readouterr().out
    assert "deploy手順 beta" in out
    assert "deploy手順 alpha" not in out


def test_hook_context_handles_long_prompt_over_64_terms(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    storage.init_db()
    _insert("s1", "Tailscale 設定手順の確認")

    long_prompt = "Tailscale 設定手順 " + " ".join(f"word{i}" for i in range(100))
    context = hook.build_context(long_prompt, min_score=0.01)
    assert "Tailscale 設定手順の確認" in context


def _run_hook(monkeypatch, capsys, payload, *args):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload, ensure_ascii=False)))
    monkeypatch.setattr(sys, "argv", ["kasane", "hook-context", *args])
    main.main()
    out = capsys.readouterr().out
    return json.loads(out)["hookSpecificOutput"] if out else None


def test_keywords_split_japanese_without_morphology():
    """ひらがなと句読点で区切り、2 文字以上の語だけを残す。"""
    assert hook.keywords("家のNASのディスク検査を再開した件") == ["nas", "ディスク検査", "再開"]
    assert hook.keywords("wrangler-account.json の扱いを確認して") == ["wrangler-account.json"]
    assert hook.keywords("C# の型") == ["c#"]


def test_natural_japanese_prompt_finds_memories(tmp_path, monkeypatch):
    """空白のない日本語の文でも、抜き出した語で記憶が見つかる。"""
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    storage.init_db()
    _insert("s1", "Q: TrueNAS のディスク検査\nA: スクラブを再開した")
    assert "スクラブを再開した" in hook.build_context("家のNASのディスク検査を再開した件")


def test_hook_skips_current_session_and_already_injected(tmp_path, monkeypatch, capsys):
    """いま話している会話は差し込まず、同じ会話で一度差し込んだ記憶は繰り返さない。"""
    from kasane.chunker import _generate_session_id

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    storage.init_db()
    current = _generate_session_id("abc.jsonl")
    _insert(current, "Q: Tailscale 設定手順\nA: いまの会話")
    _insert("old", "Q: Tailscale 設定手順\nA: 前の会話")
    payload = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "abc",
        "transcript_path": "/x/abc.jsonl",
        "prompt": "Tailscale 設定手順",
    }
    first = _run_hook(monkeypatch, capsys, payload)["additionalContext"]
    assert "前の会話" in first and "いまの会話" not in first
    assert _run_hook(monkeypatch, capsys, payload) is None
    assert _run_hook(monkeypatch, capsys, dict(payload, session_id="other")) is not None


def test_session_start_lists_recent_sessions_in_project(tmp_path, monkeypatch, capsys):
    """会話を始めたときは、同じプロジェクトの直近のセッションの最初と最後の依頼を出す。"""
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    storage.init_db()
    for i, q in enumerate(["<environment_context>", "索引を作って", "テストも足して"]):
        chunk = storage.MemoryChunk(
            "s1", f"Q: {q}\nA: はい", datetime(2026, 12, 1, 10, i, tzinfo=timezone.utc),
            {"source": "claude", "project": "kasane", "cwd": "/tmp/kasane", "chunk_index": i},
        )
        storage.insert_chunks([chunk], [[0.1] * 768])
    _insert("s2", "Q: 別プロジェクト\nA: x", project="other")
    _insert("s3", "Q: The following is the Codex agent history whose request\nA: ok")
    payload = {"hook_event_name": "SessionStart", "source": "startup", "cwd": "/tmp/kasane"}
    out = _run_hook(monkeypatch, capsys, payload)
    assert out["hookEventName"] == "SessionStart"
    text = out["additionalContext"]
    assert "2026-12-01" in text and "最初: 索引を作って" in text and "最後: テストも足して" in text
    assert "別プロジェクト" not in text and "environment_context" not in text
    assert "Codex agent history" not in text
    assert _run_hook(monkeypatch, capsys, dict(payload, source="resume")) is None
