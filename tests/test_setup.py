import json
import sys
from pathlib import Path

from kasane import embedder, main, setup_cmd, storage


def test_render_systemd_units_uses_dynamic_paths(tmp_path):
    python_bin = tmp_path / ".venv" / "bin" / "python"
    kasane_bin = tmp_path / ".venv" / "bin" / "kasane"
    kasane_bin.parent.mkdir(parents=True)
    python_bin.touch()
    kasane_bin.touch()

    units = setup_cmd.render_systemd_units(
        python_bin,
        tmp_path,
        claude_dir=tmp_path / "claude",
        codex_dir=tmp_path / "codex",
        opencode_db=tmp_path / "opencode.db",
        agy_dir=tmp_path / "agy",
    )
    assert set(units) == {
        "kasane-watch.service",
        "kasane-backup.service",
        "kasane-backup.timer",
        "kasane-rebuild.service",
    }
    assert f"WorkingDirectory={tmp_path}" in units["kasane-watch.service"]
    assert f"ExecStart={python_bin} -m kasane.main watch-all" in units["kasane-watch.service"]
    assert f"--agy-dir {tmp_path / 'agy'}" in units["kasane-watch.service"]
    assert f"ExecStart={kasane_bin} backup --daily" in units["kasane-backup.service"]


def test_render_mcp_config_is_valid_json(tmp_path):
    python_bin = tmp_path / "python"
    parsed = json.loads(setup_cmd.render_mcp_config(python_bin))
    server = parsed["mcpServers"]["kasane"]
    assert server["command"] == str(python_bin)
    assert server["args"] == ["-m", "kasane.mcp_server"]


def test_setup_cli_writes_units_without_enable_and_prints_snippets(
    tmp_path, monkeypatch, capsys
):
    systemd_dir = tmp_path / "systemd-user"
    agy_dir = tmp_path / "agy"
    agy_dir.mkdir()
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setattr(embedder, "warmup", lambda: (_ for _ in ()).throw(AssertionError("should skip warmup")))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kasane",
            "setup",
            "--skip-warmup",
            "--no-enable",
            "--systemd-dir",
            str(systemd_dir),
            "--claude-dir",
            str(tmp_path / "missing-claude"),
            "--codex-dir",
            str(tmp_path / "missing-codex"),
            "--opencode-db",
            str(tmp_path / "missing-opencode.db"),
            "--agy-dir",
            str(agy_dir),
        ],
    )

    main.main()
    out = capsys.readouterr().out
    assert (systemd_dir / "kasane-watch.service").is_file()
    assert (systemd_dir / "kasane-backup.timer").is_file()
    assert (tmp_path / "memory.db").is_file()
    assert '"mcpServers"' in out
    assert "search_memories" in out
    assert "import-agy" in out


def test_setup_dry_run_makes_no_changes(tmp_path, monkeypatch, capsys):
    systemd_dir = tmp_path / "systemd-user"
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kasane",
            "setup",
            "--dry-run",
            "--systemd-dir",
            str(systemd_dir),
        ],
    )

    main.main()
    out = capsys.readouterr().out
    assert not systemd_dir.exists()
    assert not (tmp_path / "memory.db").exists()
    assert "[dry-run]" in out
    assert '"mcpServers"' in out


def test_setup_preserves_venv_python_symlink(tmp_path, monkeypatch, capsys):
    real_python = tmp_path / "system-python"
    real_python.touch()
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    venv_python = venv_bin / "python"
    venv_python.symlink_to(real_python)

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setattr(sys, "executable", str(venv_python))
    monkeypatch.setattr(sys, "argv", ["kasane", "setup", "--dry-run"])

    main.main()
    out = capsys.readouterr().out
    assert str(venv_python) in out
    assert str(real_python) not in out
    assert "UserPromptSubmit" in out
    assert "hook-context" in out


def test_setup_quotes_paths_with_spaces(tmp_path):
    spaced = tmp_path / "my projects" / "kasane"
    python_bin = spaced / ".venv" / "bin" / "python"
    kasane_bin = spaced / ".venv" / "bin" / "kasane"
    kasane_bin.parent.mkdir(parents=True)
    python_bin.touch()
    kasane_bin.touch()

    units = setup_cmd.render_systemd_units(
        python_bin,
        spaced,
        claude_dir=spaced / "claude dir",
        codex_dir=spaced / "codex",
        opencode_db=spaced / "opencode.db",
        agy_dir=spaced / "agy",
    )
    assert f'WorkingDirectory="{spaced}"' in units["kasane-watch.service"]
    assert f'ExecStart="{python_bin}" -m kasane.main watch-all' in units["kasane-watch.service"]
    assert f'--claude-dir "{spaced / "claude dir"}"' in units["kasane-watch.service"]

    hook_cfg = json.loads(setup_cmd.render_claude_hook_config(python_bin))
    cmd = hook_cfg["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
    assert f"'{kasane_bin}' hook-context" == cmd


def test_install_hooks_merges_and_is_idempotent(tmp_path):
    """既存の hooks を残して kasane の hooks を足す。2 回入れても重複しない。"""
    import json

    from kasane import setup_cmd

    path = tmp_path / "settings.json"
    other = {"matcher": "Bash", "hooks": [{"type": "command", "command": "rtk hook claude"}]}
    path.write_text(json.dumps({"model": "x", "hooks": {"PreToolUse": [other]}}))
    python_bin = tmp_path / "bin" / "python"
    assert setup_cmd.install_claude_hooks(path, python_bin).is_file()
    setup_cmd.install_claude_hooks(path, python_bin)
    data = json.loads(path.read_text())
    assert data["model"] == "x"
    assert data["hooks"]["PreToolUse"] == [other]
    assert len(data["hooks"]["UserPromptSubmit"]) == 1
    assert data["hooks"]["SessionStart"][0]["matcher"] == "startup|clear"
    assert data["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"].endswith(" hook-context")


def test_install_hooks_creates_missing_settings(tmp_path):
    from kasane import setup_cmd

    path = tmp_path / "new" / "settings.json"
    assert setup_cmd.install_claude_hooks(path, tmp_path / "python") is None
    assert "UserPromptSubmit" in path.read_text()
