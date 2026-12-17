"""初回セットアップ支援（モデル取得・systemd ユニット生成・MCP/ルール案内）。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import embedder, storage

logger = logging.getLogger(__name__)

SYSTEMD_USER_DIR = Path.home() / ".config" / "systemd" / "user"
CLAUDE_SETTINGS = Path.home() / ".claude" / "settings.json"


def _detect_workdir() -> Path:
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / "pyproject.toml").is_file():
        return package_root
    return Path.cwd()


def _quote_systemd(path: Path | str) -> str:
    text = str(path)
    if any(ch.isspace() or ch in '"\\' for ch in text):
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return text


def _detect_kasane_exec(python_bin: Path, *, shell: bool = False) -> str:
    quote = shlex.quote if shell else _quote_systemd
    kasane_bin = python_bin.parent / "kasane"
    if kasane_bin.is_file():
        return quote(str(kasane_bin))
    return f"{quote(str(python_bin))} -m kasane.main"


def render_systemd_units(
    python_bin: Path,
    workdir: Path,
    *,
    claude_dir: Path,
    codex_dir: Path,
    opencode_db: Path,
    agy_dir: Path,
) -> dict[str, str]:
    kasane_exec = _detect_kasane_exec(python_bin)
    py_q = _quote_systemd(python_bin)
    wd_q = _quote_systemd(workdir)
    watch_unit = (
        "[Unit]\n"
        "Description=kasane session watcher (Claude Code + Codex + OpenCode + agy)\n"
        "After=default.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={wd_q}\n"
        "Nice=15\n"
        "CPUQuota=180%\n"
        "IOSchedulingClass=idle\n"
        "UMask=0077\n"
        f"ExecStart={py_q} -m kasane.main watch-all "
        f"--claude-dir {_quote_systemd(claude_dir)} --claude-limit 100 "
        f"--codex-dir {_quote_systemd(codex_dir)} --codex-limit 100 "
        f"--opencode-db {_quote_systemd(opencode_db)} --opencode-limit 100 "
        f"--agy-dir {_quote_systemd(agy_dir)} --agy-limit 100 "
        "--interval 30\n"
        "Restart=always\n"
        "RestartSec=10\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )
    backup_service = (
        "[Unit]\n"
        "Description=Verify kasane storage and save a daily snapshot\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        f"WorkingDirectory={wd_q}\n"
        "Nice=15\n"
        "UMask=0077\n"
        f"ExecStart={kasane_exec} backup --daily\n"
    )
    backup_timer = (
        "[Unit]\n"
        "Description=Daily kasane database check and backup\n\n"
        "[Timer]\n"
        "OnCalendar=daily\n"
        "Persistent=true\n"
        "RandomizedDelaySec=15m\n\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )
    rebuild_service = (
        "[Unit]\n"
        "Description=Rebuild kasane history and verify restored Codex answers\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        f"WorkingDirectory={wd_q}\n"
        "Nice=15\n"
        "CPUQuota=180%\n"
        "UMask=0077\n"
        "Environment=HF_HUB_OFFLINE=1\n"
        "TimeoutStartSec=infinity\n"
        f"ExecStart={kasane_exec} rebuild --apply\n"
        f"ExecStartPost={kasane_exec} doctor --coverage\n"
    )
    return {
        "kasane-watch.service": watch_unit,
        "kasane-backup.service": backup_service,
        "kasane-backup.timer": backup_timer,
        "kasane-rebuild.service": rebuild_service,
    }


def render_mcp_config(python_bin: Path) -> str:
    config = {
        "mcpServers": {
            "kasane": {
                "command": str(python_bin),
                "args": ["-m", "kasane.mcp_server"],
            }
        }
    }
    return json.dumps(config, indent=2, ensure_ascii=False)


HOOK_EVENTS = {
    # 会話を始めたとき（startup / clear）だけ直近のセッションを差し込む
    "SessionStart": "startup|clear",
    "UserPromptSubmit": None,
}


def claude_hooks(python_bin: Path) -> dict:
    """Claude Code の settings.json に入れる kasane の hooks を返す。"""
    command = f"{_detect_kasane_exec(python_bin, shell=True)} hook-context"
    hooks = {}
    for event, matcher in HOOK_EVENTS.items():
        entry: dict = {"hooks": [{"type": "command", "command": command, "timeout": 5}]}
        if matcher:
            entry = {"matcher": matcher, **entry}
        hooks[event] = [entry]
    return hooks


def render_claude_hook_config(python_bin: Path) -> str:
    return json.dumps({"hooks": claude_hooks(python_bin)}, indent=2, ensure_ascii=False)


def _is_kasane_entry(entry: object) -> bool:
    return isinstance(entry, dict) and any(
        isinstance(h, dict) and " hook-context" in str(h.get("command", ""))
        for h in entry.get("hooks") or []
    )


def merge_claude_hooks(settings: dict, hooks: dict) -> dict:
    """既存の設定に kasane の hooks を入れる。前に入れた kasane の分は置き換え、ほかは残す。"""
    merged = dict(settings)
    current = dict(merged.get("hooks") or {})
    for event, entries in hooks.items():
        kept = [e for e in current.get(event) or [] if not _is_kasane_entry(e)]
        current[event] = kept + entries
    merged["hooks"] = current
    return merged


def install_claude_hooks(settings_path: Path, python_bin: Path) -> Path | None:
    """settings.json に kasane の hooks を書き込む。元のファイルがあれば写しを残し、そのパスを返す。"""
    settings = {}
    backup = None
    if settings_path.is_file():
        settings = json.loads(settings_path.read_text() or "{}")
        if not isinstance(settings, dict):
            raise ValueError(f"{settings_path} is not a JSON object")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = settings_path.with_name(f"{settings_path.name}.bak-kasane-{stamp}")
        shutil.copy2(settings_path, backup)
    merged = merge_claude_hooks(settings, claude_hooks(python_bin))
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = settings_path.with_name(settings_path.name + ".tmp")
    tmp.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(settings_path)
    return backup


def run_install_hooks(args: argparse.Namespace) -> None:
    python_bin = Path(os.path.abspath(sys.executable))
    path = Path(args.settings).expanduser()
    if args.dry_run:
        current = json.loads(path.read_text() or "{}") if path.is_file() else {}
        print(json.dumps(merge_claude_hooks(current, claude_hooks(python_bin)), indent=2, ensure_ascii=False))
        return
    backup = install_claude_hooks(path, python_bin)
    print(f"Installed kasane hooks into {path}")
    if backup:
        print(f"Backup: {backup}")


def render_instruction_snippet() -> str:
    return (
        "## 長期記憶 (kasane)\n"
        "- 継続タスク、以前決めた方針の確認、過去の設定作業の再開時は、"
        "作業開始時に MCP ツール `search_memories` で関連する過去の会話を参照する。\n"
        "- 単発の簡単な質問では無理に検索しない。"
    )


def _install_systemd_units(
    units: dict[str, str], target_dir: Path, *, enable: bool
) -> tuple[bool, str]:
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, content in units.items():
        (target_dir / name).write_text(content, encoding="utf-8")
    if not enable:
        return True, f"Wrote {len(units)} unit files to {target_dir}"
    if shutil.which("systemctl") is None:
        return (
            False,
            f"Wrote {len(units)} unit files to {target_dir} (systemctl not found; enable manually)",
        )
    try:
        subprocess.run(
            ["systemctl", "--user", "daemon-reload"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                "systemctl",
                "--user",
                "enable",
                "--now",
                "kasane-watch.service",
                "kasane-backup.timer",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        return (
            False,
            f"Wrote unit files to {target_dir}, but systemctl failed: {detail.strip()}",
        )
    return True, "Enabled and started kasane-watch.service and kasane-backup.timer"


def run_setup(args: argparse.Namespace) -> None:
    from . import main as main_mod

    python_bin = Path(os.path.abspath(sys.executable))
    workdir = _detect_workdir()
    claude_dir = Path(args.claude_dir).expanduser()
    codex_dir = Path(args.codex_dir).expanduser()
    opencode_db = Path(args.opencode_db).expanduser()
    agy_dir = Path(args.agy_dir).expanduser()

    detected = [
        (name, cmd, path)
        for name, cmd, path in [
            ("Claude Code", "import-claude", claude_dir),
            ("Codex", "import-codex", codex_dir),
            ("OpenCode", "import-opencode", opencode_db),
            ("agy", "import-agy", agy_dir),
        ]
        if path.exists()
    ]

    if not args.dry_run:
        if not args.skip_warmup:
            print("1. Warming up embedding model and initializing database...")
            embedder.warmup()
        storage.init_db()
        print(f"   Database ready: {storage._resolve_db_path()}")
    else:
        print(f"[dry-run] Would initialize DB at {storage._resolve_db_path()}")

    units = render_systemd_units(
        python_bin,
        workdir,
        claude_dir=claude_dir,
        codex_dir=codex_dir,
        opencode_db=opencode_db,
        agy_dir=agy_dir,
    )
    if args.no_systemd:
        print("2. Skipped systemd unit installation (--no-systemd).")
    elif args.dry_run:
        print(f"[dry-run] Would write {len(units)} systemd units to {args.systemd_dir}")
    else:
        ok, message = _install_systemd_units(
            units, Path(args.systemd_dir).expanduser(), enable=not args.no_enable
        )
        prefix = "2." if ok else "2. [warn]"
        print(f"{prefix} {message}")

    if args.import_history and not args.dry_run:
        print("3. Backfilling detected history...")
        importers = {
            "import-claude": (main_mod._import_claude_sessions, claude_dir),
            "import-codex": (main_mod._import_codex_sessions, codex_dir),
            "import-opencode": (main_mod._import_opencode_sessions, opencode_db),
            "import-agy": (main_mod._import_agy_sessions, agy_dir),
        }
        for name, cmd, _ in detected:
            fn, path = importers[cmd]
            imported, skipped, _ = fn(path, limit=None)
            print(f"   {name}: imported={imported} skipped={skipped}")

    print("\n--- MCP server config (paste into your agent's MCP settings) ---")
    print(render_mcp_config(python_bin))
    print(
        "\n--- Optional: Claude Code auto-injection hooks "
        "(or run `kasane install-hooks`) ---"
    )
    print(render_claude_hook_config(python_bin))
    print("\n--- Recommended rule snippet (CLAUDE.md / AGENTS.md / rules) ---")
    print(render_instruction_snippet())
    if detected and not args.import_history:
        kasane_exec = _detect_kasane_exec(python_bin, shell=True)
        print("\n--- Optional: backfill existing history ---")
        for name, cmd, _ in detected:
            print(f"  {kasane_exec} {cmd}   # {name}")


def register(subparsers: argparse._SubParsersAction) -> None:
    from . import main as main_mod

    parser = subparsers.add_parser(
        "setup",
        help="Initialize kasane, install systemd user units, and print MCP config",
    )
    parser.add_argument(
        "--skip-warmup",
        action="store_true",
        help="Skip downloading/warming up the embedding model",
    )
    parser.add_argument(
        "--no-systemd",
        action="store_true",
        help="Skip installing systemd user units",
    )
    parser.add_argument(
        "--no-enable",
        action="store_true",
        help="Write systemd units without running systemctl enable --now",
    )
    parser.add_argument(
        "--systemd-dir",
        default=str(SYSTEMD_USER_DIR),
        help=f"Directory for systemd user units (default: {SYSTEMD_USER_DIR})",
    )
    parser.add_argument(
        "--import-history",
        action="store_true",
        help="Also backfill existing sessions from detected sources",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview setup steps and print MCP/rule snippets without making changes",
    )
    parser.add_argument(
        "--claude-dir", default=str(main_mod.DEFAULT_CLAUDE_PROJECTS_DIR)
    )
    parser.add_argument(
        "--codex-dir", default=str(main_mod.DEFAULT_CODEX_SESSIONS_DIR)
    )
    parser.add_argument(
        "--opencode-db", default=str(main_mod.DEFAULT_OPENCODE_DB_PATH)
    )
    parser.add_argument("--agy-dir", default=str(main_mod.DEFAULT_AGY_BRAIN_DIR))
    parser.set_defaults(func=run_setup)

    hooks_parser = subparsers.add_parser(
        "install-hooks",
        help="Add kasane's auto-injection hooks to Claude Code settings.json",
    )
    hooks_parser.add_argument(
        "--settings",
        default=str(CLAUDE_SETTINGS),
        help=f"Claude Code settings file (default: {CLAUDE_SETTINGS})",
    )
    hooks_parser.add_argument(
        "--dry-run", action="store_true", help="Print the merged settings without writing"
    )
    hooks_parser.set_defaults(func=run_install_hooks)
