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
