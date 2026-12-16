import argparse
import logging
import sys
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from . import chunker
from . import embedder
from . import hook
from . import search
from . import maintenance
from . import search_server
from . import setup_cmd
from . import storage

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
DEFAULT_CLAUDE_PROJECTS_DIR = Path.home() / ".claude" / "projects"
DEFAULT_CODEX_SESSIONS_DIR = Path.home() / ".codex" / "sessions"
DEFAULT_OPENCODE_DB_PATH = Path.home() / ".local" / "share" / "opencode" / "opencode.db"
DEFAULT_AGY_BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"
WATCH_LOOKBACK_SECONDS = 300
WATCH_SETTLE_SECONDS = 120


def _normalize_cli_argv(argv: list[str]) -> list[str]:
    if len(argv) < 4 or argv[1] != "search":
        return argv
    normalized = list(argv)
    for i in range(2, len(normalized) - 1):
        if normalized[i] != "--query":
            continue
        value = normalized[i + 1]
        if value.startswith("-"):
            normalized[i] = f"--query={value}"
            del normalized[i + 1]
        break
    return normalized


def cmd_warmup(args: argparse.Namespace) -> None:
    logger.info("Starting warmup...")
    embedder.warmup()
    storage.init_db()
    logger.info("Warmup complete.")


def _save_chunks(chunks: list[storage.MemoryChunk]) -> bool:
    if not chunks:
        logger.warning("No chunks to save.")
        return False
    session_id = chunks[0].session_id
    if not storage.sync_session(chunks, embedder.encode):
        return False
    logger.info(f"Saved {len(chunks)} chunks for session {session_id}.")
    return True


def _is_session_current(session_id: str, incoming_mtime: float | None) -> bool:
    if incoming_mtime is None:
        return False
    existing = storage.get_session_import_info(session_id)
    if existing is None:
        return storage.get_import_state("forgotten:" + session_id) == "1"
    if existing.transcript_mtime is None:
        return False
    return existing.transcript_mtime >= incoming_mtime


def cmd_save(args: argparse.Namespace) -> None:
    transcript_path = args.transcript
    logger.info(f"Saving transcript: {transcript_path}")
    storage.init_db()
    chunks, _ = chunker.parse_transcript(transcript_path)
    _save_chunks(chunks)


def cmd_search(args: argparse.Namespace) -> None:
    query = args.query
    top_k = args.top_k if hasattr(args, "top_k") else 5
    results = search.lookup(
        query,
        top_k,
        use_vector=args.vector,
        source=args.source,
        project=args.project,
        since=args.since,
    )
    print(search.format_results(query, results))


def cmd_stats(args: argparse.Namespace) -> None:
    storage.ensure_readable()
    print(storage.format_stats(storage.get_stats()))


def cmd_optimize(args: argparse.Namespace) -> None:
    storage.init_db()
    storage.optimize_db()
    logger.info("Database optimization complete.")


def _iter_codex_session_files(
    sessions_dir: Path, min_mtime: float | None = None
) -> list[Path]:
    files: list[tuple[float, str, Path]] = []
    for path in sessions_dir.rglob("*.jsonl"):
        try:
            if not path.is_file():
                continue
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if min_mtime is not None and mtime < min_mtime:
            continue
        files.append((mtime, str(path), path))
    files.sort()
    return [path for _, _, path in files]


def _iter_opencode_sessions(
    db_path: Path, min_updated_ms: int | None = None
) -> list[tuple[str, int]]:
    import sqlite3

    with closing(
        sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as conn:
        conn.execute("PRAGMA busy_timeout=5000")
        cursor = conn.cursor()
        query = """
            SELECT id, time_updated
            FROM session
            WHERE time_archived IS NULL
        """
        params: tuple[object, ...] = ()
        if min_updated_ms is not None:
            query += " AND time_updated >= ?"
            params = (min_updated_ms,)
        query += " ORDER BY time_updated ASC"
        cursor.execute(query, params)
        return [(str(row[0]), int(row[1])) for row in cursor.fetchall()]


def _get_state_key(prefix: str, source_path: Path) -> str:
    return f"{prefix}:{source_path.expanduser().resolve()}"


def _load_watch_watermark(state_key: str) -> float | None:
    state = storage.get_import_state(state_key)
    if state is None:
        return None
    return max(0.0, float(state) - WATCH_LOOKBACK_SECONDS)


def _get_latest_codex_mtime(sessions_dir: Path) -> float | None:
    files = _iter_codex_session_files(sessions_dir)
    if not files:
        return None
    return max(path.stat().st_mtime for path in files)


def _get_latest_opencode_updated_ms(db_path: Path) -> int | None:
    sessions = _iter_opencode_sessions(db_path)
    if not sessions:
        return None
    return max(updated_ms for _, updated_ms in sessions)


def _is_settled(timestamp_seconds: float, now: float | None = None) -> bool:
    if now is None:
        now = time.time()
    return timestamp_seconds <= now - WATCH_SETTLE_SECONDS


def _seed_watch_state(
    prefix: str, source_path: Path, latest: float | int | None, source_name: str
) -> str:
    state_key = _get_state_key(prefix, source_path)
    if storage.get_import_state(state_key) is None:
        if latest is not None:
            storage.set_import_state(state_key, str(latest))
            logger.info(
                f"Seeded {source_name} watcher at current session boundary. "
                f"Run import-{source_name.lower()} separately to backfill older history."
            )
    return state_key


def _iter_claude_session_files(
    projects_dir: Path, min_mtime: float | None = None
) -> list[Path]:
    files: list[tuple[float, str, Path]] = []
    for path in projects_dir.rglob("*.jsonl"):
        if "subagents" in path.parts:
            continue
        try:
            if not path.is_file():
                continue
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if min_mtime is not None and mtime < min_mtime:
            continue
        files.append((mtime, str(path), path))
    files.sort()
    return [path for _, _, path in files]


def _get_latest_claude_mtime(projects_dir: Path) -> float | None:
    files = _iter_claude_session_files(projects_dir)
    if not files:
        return None
    return max(path.stat().st_mtime for path in files)


def _seed_claude_watch_state(projects_dir: Path) -> str:
    state_key = _get_state_key("watch-claude", projects_dir)
    if storage.get_import_state(state_key) is None:
        latest_mtime = _get_latest_claude_mtime(projects_dir)
        if latest_mtime is not None:
            storage.set_import_state(state_key, str(latest_mtime))
            logger.info(
                "Seeded Claude Code watcher at current session boundary. "
                "Run import-claude separately to backfill older history."
            )
    return state_key


def _import_claude_sessions(
    projects_dir: Path,
    limit: int | None = None,
    min_mtime: float | None = None,
) -> tuple[int, int, float | None]:
    return _import_files(
        projects_dir,
        limit,
        min_mtime,
        _iter_claude_session_files,
        chunker._extract_claude_session_info,
        chunker.parse_transcript,
    )


def _run_claude_watch_cycle(
    projects_dir: Path, limit: int | None, state_key: str
) -> tuple[int, int]:
    return _run_watch_cycle(
        projects_dir, limit, state_key, _import_claude_sessions, "Claude"
    )


def cmd_import_claude(args: argparse.Namespace) -> None:
    projects_dir = Path(args.dir).expanduser()
    if not projects_dir.exists():
        raise FileNotFoundError(
            f"Claude Code projects directory not found: {projects_dir}"
        )
    imported, skipped, _ = _import_claude_sessions(projects_dir, limit=args.limit)
    print(f"Imported Claude Code sessions: {imported}")
    print(f"Skipped Claude Code sessions: {skipped}")


def _start_warm_search() -> None:
    try:
        embedder.configure_watcher()
    except Exception as e:
        logger.warning(f"Embedding worker configuration failed: {e}")
    try:
        search_server.start_search_server()
    except Exception as e:
        logger.warning(f"Search server warm start failed: {e}")


@storage.watcher_database()
def cmd_watch_claude(args: argparse.Namespace) -> None:
    projects_dir = Path(args.dir).expanduser()
    if not projects_dir.exists():
        raise FileNotFoundError(
            f"Claude Code projects directory not found: {projects_dir}"
        )
    _start_warm_search()
    state_key = _seed_claude_watch_state(projects_dir)
    logger.info(f"Watching Claude Code sessions under {projects_dir}")
    while True:
        _run_claude_watch_cycle(projects_dir, limit=args.limit, state_key=state_key)
        time.sleep(args.interval)


def _import_codex_sessions(
    sessions_dir: Path,
    limit: int | None = None,
    min_mtime: float | None = None,
) -> tuple[int, int, float | None]:
    return _import_files(
        sessions_dir,
        limit,
        min_mtime,
        _iter_codex_session_files,
        chunker._extract_codex_session_info,
        chunker.parse_codex_transcript,
    )


MAX_IMPORT_ATTEMPTS = 3


def _failure_state_key(kind: str, key: str) -> str:
    return f"failed:{kind}:{key}"


def _has_given_up(kind: str, key: str, stamp: float) -> bool:
    """同じ版の入力が上限回数まで失敗済みなら True を返す。"""
    state = storage.get_import_state(_failure_state_key(kind, key))
    if state is None:
        return False
    failed_stamp, _, count = state.rpartition(":")
    return failed_stamp == repr(stamp) and int(count) >= MAX_IMPORT_ATTEMPTS


def _record_failure(kind: str, key: str, stamp: float) -> bool:
    """失敗回数を記録し、再試行を諦めるべきなら True を返す。

    入力の更新時刻が変われば回数はリセットされ、再び取り込みを試みる。
    """
    state_key = _failure_state_key(kind, key)
    state = storage.get_import_state(state_key)
    count = 0
    if state is not None:
        failed_stamp, _, previous = state.rpartition(":")
        if failed_stamp == repr(stamp):
            count = int(previous)
    count += 1
    storage.set_import_state(state_key, f"{stamp!r}:{count}")
    return count >= MAX_IMPORT_ATTEMPTS


def _resolve_cursor(done: list[float], oldest_failed: float | None) -> float | None:
    """再試行が必要な最古の入力より手前までカーソルを進める。"""
    if oldest_failed is not None:
        done = [stamp for stamp in done if stamp < oldest_failed]
    return max(done, default=None)


def _import_files(directory, limit, min_mtime, list_files, extract, parse):
    if min_mtime is None:
        storage.init_db()
    files = list_files(directory, min_mtime=min_mtime)
    if min_mtime is None and limit is not None:
        files = files[-limit:]
    imported = skipped = 0
    done: list[float] = []
    oldest_failed: float | None = None
    now = time.time()
    for path in files:
        if limit is not None and imported >= limit:
            break
        mtime = None
        try:
            mtime = path.stat().st_mtime
            if not _is_settled(mtime, now=now):
                skipped += 1
                continue
            if min_mtime is not None and _has_given_up("file", str(path), mtime):
                skipped += 1
                done.append(mtime)
                continue
            session_id, _ = extract(path)
            if _is_session_current(session_id, mtime):
                skipped += 1
            else:
                chunks, _ = parse(path)
                if path.stat().st_mtime != mtime:
                    # A growing transcript will be revisited after it settles.
                    skipped += 1
                    continue
                if _save_chunks(chunks):
                    imported += 1
                else:
                    skipped += 1
            done.append(mtime)
        except Exception:
            if min_mtime is None:
                raise
            skipped += 1
            if mtime is None:
                logger.exception("Skipping unreadable session file: %s", path)
                continue
            if _record_failure("file", str(path), mtime):
                logger.exception(
                    "Giving up on session after %d attempts until it changes: %s",
                    MAX_IMPORT_ATTEMPTS,
                    path,
                )
                done.append(mtime)
            else:
                logger.exception("Retrying failed session on next cycle: %s", path)
                oldest_failed = (
                    mtime if oldest_failed is None else min(oldest_failed, mtime)
                )
    return imported, skipped, _resolve_cursor(done, oldest_failed)


def _import_opencode_sessions(
    db_path: Path,
    limit: int | None = None,
    min_updated_ms: int | None = None,
) -> tuple[int, int, int | None]:
    if min_updated_ms is None:
        storage.init_db()
    sessions = _iter_opencode_sessions(db_path, min_updated_ms=min_updated_ms)
    if min_updated_ms is None and limit is not None:
        sessions = sessions[-limit:]
    imported = 0
    skipped = 0
    done: list[float] = []
    oldest_failed: float | None = None
    now = time.time()
    for session_id, updated_ms in sessions:
        if limit is not None and imported >= limit:
            break
        try:
            if not _is_settled(updated_ms / 1000, now=now):
                skipped += 1
                continue
            if min_updated_ms is not None and _has_given_up(
                "opencode", session_id, updated_ms
            ):
                skipped += 1
                done.append(updated_ms)
                continue
            if _is_session_current(session_id, updated_ms / 1000):
                skipped += 1
            else:
                chunks, _ = chunker.parse_opencode_session(db_path, session_id)
                if _save_chunks(chunks):
                    imported += 1
                else:
                    skipped += 1
            done.append(updated_ms)
        except Exception:
            if min_updated_ms is None:
                raise
            skipped += 1
            if _record_failure("opencode", session_id, updated_ms):
                logger.exception(
                    "Giving up on session after %d attempts until it changes: %s",
                    MAX_IMPORT_ATTEMPTS,
                    session_id,
                )
                done.append(updated_ms)
            else:
                logger.exception(
                    "Retrying failed session on next cycle: %s", session_id
                )
                oldest_failed = (
                    updated_ms
                    if oldest_failed is None
                    else min(oldest_failed, updated_ms)
                )
    return imported, skipped, _resolve_cursor(done, oldest_failed)


def _run_watch_cycle(
    source_path: Path,
    limit: int | None,
    state_key: str,
    importer: Callable,
    source_name: str,
    timestamp_scale: int = 1,
) -> tuple[int, int]:
    watermark = _load_watch_watermark(state_key)
    minimum = (watermark or 0) * timestamp_scale
    try:
        imported, skipped, latest = importer(source_path, limit, minimum)
    except Exception:
        logger.exception("%s source unavailable, retrying next cycle", source_name)
        return 0, 0
    if latest is not None:
        previous = storage.get_import_state(state_key)
        if previous is None or latest / timestamp_scale > float(previous):
            storage.set_import_state(state_key, str(latest / timestamp_scale))
    logger.info(
        f"{source_name} import cycle complete. imported={imported} skipped={skipped}"
    )
    return imported, skipped


def cmd_import_codex(args: argparse.Namespace) -> None:
    sessions_dir = Path(args.dir).expanduser()
    if not sessions_dir.exists():
        raise FileNotFoundError(f"Codex sessions directory not found: {sessions_dir}")
    imported, skipped, _ = _import_codex_sessions(sessions_dir, limit=args.limit)
    print(f"Imported Codex sessions: {imported}")
    print(f"Skipped Codex sessions: {skipped}")


@storage.watcher_database()
def cmd_watch_codex(args: argparse.Namespace) -> None:
    sessions_dir = Path(args.dir).expanduser()
    if not sessions_dir.exists():
        raise FileNotFoundError(f"Codex sessions directory not found: {sessions_dir}")
    _start_warm_search()
    state_key = _seed_watch_state(
        "watch-codex", sessions_dir, _get_latest_codex_mtime(sessions_dir), "Codex"
    )
    logger.info(f"Watching Codex sessions under {sessions_dir}")
    while True:
        _run_watch_cycle(
            sessions_dir, args.limit, state_key, _import_codex_sessions, "Codex"
        )
        time.sleep(args.interval)


def cmd_import_opencode(args: argparse.Namespace) -> None:
    db_path = Path(args.db).expanduser()
    if not db_path.exists():
        raise FileNotFoundError(f"OpenCode database not found: {db_path}")
    imported, skipped, _ = _import_opencode_sessions(db_path, limit=args.limit)
    print(f"Imported OpenCode sessions: {imported}")
    print(f"Skipped OpenCode sessions: {skipped}")


@storage.watcher_database()
def cmd_watch_opencode(args: argparse.Namespace) -> None:
    db_path = Path(args.db).expanduser()
    if not db_path.exists():
        raise FileNotFoundError(f"OpenCode database not found: {db_path}")
    _start_warm_search()
    latest = _get_latest_opencode_updated_ms(db_path)
    state_key = _seed_watch_state(
        "watch-opencode", db_path, None if latest is None else latest / 1000, "OpenCode"
    )
    logger.info(f"Watching OpenCode database at {db_path}")
    while True:
        _run_watch_cycle(
            db_path, args.limit, state_key, _import_opencode_sessions, "OpenCode", 1000
        )
        time.sleep(args.interval)


def _iter_agy_session_files(
    brain_dir: Path, min_mtime: float | None = None
) -> list[Path]:
    files: list[tuple[float, str, Path]] = []
    try:
        entries = list(brain_dir.iterdir())
    except OSError:
        return []
    for conv_dir in entries:
        if not conv_dir.is_dir():
            continue
        logs_dir = conv_dir / ".system_generated" / "logs"
        candidate = logs_dir / "transcript_full.jsonl"
        if not candidate.is_file():
            candidate = logs_dir / "transcript.jsonl"
        try:
            if not candidate.is_file():
                continue
            mtime = candidate.stat().st_mtime
        except OSError:
            continue
        if min_mtime is not None and mtime < min_mtime:
            continue
        files.append((mtime, str(candidate), candidate))
    files.sort()
    return [path for _, _, path in files]


def _get_latest_agy_mtime(brain_dir: Path) -> float | None:
    files = _iter_agy_session_files(brain_dir)
    if not files:
        return None
    return max(path.stat().st_mtime for path in files)


def _import_agy_sessions(
    brain_dir: Path,
    limit: int | None = None,
    min_mtime: float | None = None,
) -> tuple[int, int, float | None]:
    return _import_files(
        brain_dir,
        limit,
        min_mtime,
        _iter_agy_session_files,
        chunker._extract_agy_session_info,
        chunker.parse_agy_transcript,
    )


def cmd_import_agy(args: argparse.Namespace) -> None:
    brain_dir = Path(args.dir).expanduser()
    if not brain_dir.exists():
        raise FileNotFoundError(f"agy brain directory not found: {brain_dir}")
    imported, skipped, _ = _import_agy_sessions(brain_dir, limit=args.limit)
    print(f"Imported agy sessions: {imported}")
    print(f"Skipped agy sessions: {skipped}")


@storage.watcher_database()
def cmd_watch_agy(args: argparse.Namespace) -> None:
    brain_dir = Path(args.dir).expanduser()
    if not brain_dir.exists():
        raise FileNotFoundError(f"agy brain directory not found: {brain_dir}")
    _start_warm_search()
    state_key = _seed_watch_state(
        "watch-agy", brain_dir, _get_latest_agy_mtime(brain_dir), "agy"
    )
    logger.info(f"Watching agy sessions under {brain_dir}")
    while True:
        _run_watch_cycle(
            brain_dir, args.limit, state_key, _import_agy_sessions, "agy"
        )
        time.sleep(args.interval)


@storage.watcher_database()
def cmd_watch_all(args: argparse.Namespace) -> None:
    sessions_dir = Path(args.codex_dir).expanduser()
    db_path = Path(args.opencode_db).expanduser()
    claude_dir = Path(args.claude_dir).expanduser()
    agy_dir = Path(args.agy_dir).expanduser()
    if not any(path.exists() for path in (sessions_dir, db_path, claude_dir, agy_dir)):
        raise FileNotFoundError("No watch sources are available")
    _start_warm_search()
    sources = [
        (
            "Claude",
            claude_dir,
            args.claude_limit,
            _import_claude_sessions,
            _get_latest_claude_mtime,
            1,
        ),
        (
            "Codex",
            sessions_dir,
            args.codex_limit,
            _import_codex_sessions,
            _get_latest_codex_mtime,
            1,
        ),
        (
            "OpenCode",
            db_path,
            args.opencode_limit,
            _import_opencode_sessions,
            _get_latest_opencode_updated_ms,
            1000,
        ),
        (
            "agy",
            agy_dir,
            args.agy_limit,
            _import_agy_sessions,
            _get_latest_agy_mtime,
            1,
        ),
    ]
    keys = {}
    while True:
        for name, path, limit, importer, latest_time, scale in sources:
            if not path.exists():
                continue
            try:
                if name not in keys:
                    latest = latest_time(path)
                    keys[name] = _seed_watch_state(
                        "watch-" + name.lower(),
                        path,
                        None if latest is None else latest / scale,
                        name,
                    )
                _run_watch_cycle(path, limit, keys[name], importer, name, scale)
            except Exception:
                logger.exception("Cannot watch %s, retrying next cycle", name)
        time.sleep(args.interval)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="kasane - Claude Code 長期記憶システム"
    )
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    maintenance.register(subparsers)
    setup_cmd.register(subparsers)
    hook.register(subparsers)
    warmup_parser = subparsers.add_parser(
        "warmup", help="Download and cache the embedding model"
    )
    warmup_parser.set_defaults(func=cmd_warmup)
    save_parser = subparsers.add_parser("save", help="Save a transcript to memory")
    save_parser.add_argument(
        "--transcript", required=True, help="Path to transcript JSONL file"
    )
    save_parser.set_defaults(func=cmd_save)
    search_parser = subparsers.add_parser("search", help="Search memories")
    search_parser.add_argument("--query", required=True, help="Search query")
    search_parser.add_argument(
        "--top-k", type=int, default=5, help="Number of results (default: 5)"
    )
    vector_options = search_parser.add_mutually_exclusive_group()
    vector_options.add_argument(
        "--vector", action="store_true", help="Try hybrid search via the watcher"
    )
    vector_options.add_argument(
        "--no-vector",
        action="store_false",
        dest="vector",
        default=False,
        help="Skip embedding model and vector search",
    )
    search_parser.add_argument(
        "--source", choices=["codex", "claude", "opencode", "agy"]
    )
    search_parser.add_argument(
        "--project", help="Project name or full working directory"
    )
    search_parser.add_argument("--since", help="ISO date or relative period, e.g. 90d")
    search_parser.set_defaults(func=cmd_search)
    stats_parser = subparsers.add_parser("stats", help="Show memory statistics")
    stats_parser.set_defaults(func=cmd_stats)
    optimize_parser = subparsers.add_parser("optimize", help="Optimize the database")
    optimize_parser.set_defaults(func=cmd_optimize)
    import_claude_parser = subparsers.add_parser(
        "import-claude", help="Import completed Claude Code sessions into memory"
    )
    import_claude_parser.add_argument(
        "--dir",
        default=str(DEFAULT_CLAUDE_PROJECTS_DIR),
        help=f"Claude Code projects directory (default: {DEFAULT_CLAUDE_PROJECTS_DIR})",
    )
    import_claude_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only inspect the most recent N session files",
    )
    import_claude_parser.set_defaults(func=cmd_import_claude)
    watch_claude_parser = subparsers.add_parser(
        "watch-claude", help="Continuously import new Claude Code sessions"
    )
    watch_claude_parser.add_argument(
        "--dir",
        default=str(DEFAULT_CLAUDE_PROJECTS_DIR),
        help=f"Claude Code projects directory (default: {DEFAULT_CLAUDE_PROJECTS_DIR})",
    )
    watch_claude_parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Polling interval in seconds (default: 30)",
    )
    watch_claude_parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Import up to N settled sessions per polling cycle, oldest first",
    )
    watch_claude_parser.set_defaults(func=cmd_watch_claude)
    import_codex_parser = subparsers.add_parser(
        "import-codex", help="Import completed Codex sessions into memory"
    )
    import_codex_parser.add_argument(
        "--dir",
        default=str(DEFAULT_CODEX_SESSIONS_DIR),
        help=f"Codex sessions directory (default: {DEFAULT_CODEX_SESSIONS_DIR})",
    )
    import_codex_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only inspect the most recent N session files",
    )
    import_codex_parser.set_defaults(func=cmd_import_codex)
    watch_codex_parser = subparsers.add_parser(
        "watch-codex", help="Continuously import new Codex sessions"
    )
    watch_codex_parser.add_argument(
        "--dir",
        default=str(DEFAULT_CODEX_SESSIONS_DIR),
        help=f"Codex sessions directory (default: {DEFAULT_CODEX_SESSIONS_DIR})",
    )
    watch_codex_parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Polling interval in seconds (default: 30)",
    )
    watch_codex_parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Import up to N settled sessions per polling cycle, oldest first",
    )
    watch_codex_parser.set_defaults(func=cmd_watch_codex)
    import_opencode_parser = subparsers.add_parser(
        "import-opencode", help="Import completed OpenCode sessions into memory"
    )
    import_opencode_parser.add_argument(
        "--db",
        default=str(DEFAULT_OPENCODE_DB_PATH),
        help=f"OpenCode database path (default: {DEFAULT_OPENCODE_DB_PATH})",
    )
    import_opencode_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only inspect the most recent N sessions",
    )
    import_opencode_parser.set_defaults(func=cmd_import_opencode)
    watch_opencode_parser = subparsers.add_parser(
        "watch-opencode", help="Continuously import new OpenCode sessions"
    )
    watch_opencode_parser.add_argument(
        "--db",
        default=str(DEFAULT_OPENCODE_DB_PATH),
        help=f"OpenCode database path (default: {DEFAULT_OPENCODE_DB_PATH})",
    )
    watch_opencode_parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Polling interval in seconds (default: 30)",
    )
    watch_opencode_parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Import up to N settled sessions per polling cycle, oldest first",
    )
    watch_opencode_parser.set_defaults(func=cmd_watch_opencode)
    import_agy_parser = subparsers.add_parser(
        "import-agy", help="Import completed agy sessions into memory"
    )
    import_agy_parser.add_argument(
        "--dir",
        default=str(DEFAULT_AGY_BRAIN_DIR),
        help=f"agy brain directory (default: {DEFAULT_AGY_BRAIN_DIR})",
    )
    import_agy_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only inspect the most recent N session files",
    )
    import_agy_parser.set_defaults(func=cmd_import_agy)
    watch_agy_parser = subparsers.add_parser(
        "watch-agy", help="Continuously import new agy sessions"
    )
    watch_agy_parser.add_argument(
        "--dir",
        default=str(DEFAULT_AGY_BRAIN_DIR),
        help=f"agy brain directory (default: {DEFAULT_AGY_BRAIN_DIR})",
    )
    watch_agy_parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Polling interval in seconds (default: 30)",
    )
    watch_agy_parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Import up to N settled sessions per polling cycle, oldest first",
    )
    watch_agy_parser.set_defaults(func=cmd_watch_agy)
    watch_all_parser = subparsers.add_parser(
        "watch-all",
        help="Continuously import new Claude Code, Codex, OpenCode and agy sessions",
    )
    watch_all_parser.add_argument(
        "--claude-dir",
        default=str(DEFAULT_CLAUDE_PROJECTS_DIR),
        help=f"Claude Code projects directory (default: {DEFAULT_CLAUDE_PROJECTS_DIR})",
    )
    watch_all_parser.add_argument(
        "--codex-dir",
        default=str(DEFAULT_CODEX_SESSIONS_DIR),
        help=f"Codex sessions directory (default: {DEFAULT_CODEX_SESSIONS_DIR})",
    )
    watch_all_parser.add_argument(
        "--opencode-db",
        default=str(DEFAULT_OPENCODE_DB_PATH),
        help=f"OpenCode database path (default: {DEFAULT_OPENCODE_DB_PATH})",
    )
    watch_all_parser.add_argument(
        "--agy-dir",
        default=str(DEFAULT_AGY_BRAIN_DIR),
        help=f"agy brain directory (default: {DEFAULT_AGY_BRAIN_DIR})",
    )
    watch_all_parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Polling interval in seconds (default: 30)",
    )
    watch_all_parser.add_argument(
        "--claude-limit",
        type=int,
        default=100,
        help="Import up to N settled sessions per polling cycle, oldest first",
    )
    watch_all_parser.add_argument(
        "--codex-limit",
        type=int,
        default=100,
        help="Import up to N settled sessions per polling cycle, oldest first",
    )
    watch_all_parser.add_argument(
        "--opencode-limit",
        type=int,
        default=100,
        help="Import up to N settled sessions per polling cycle, oldest first",
    )
    watch_all_parser.add_argument(
        "--agy-limit",
        type=int,
        default=100,
        help="Import up to N settled sessions per polling cycle, oldest first",
    )
    watch_all_parser.set_defaults(func=cmd_watch_all)
    args = parser.parse_args(_normalize_cli_argv(sys.argv)[1:])
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    try:
        args.func(args)
    except Exception as e:
        logger.warning(f"Error during {args.command}: {e}")
        sys.exit(0 if args.command == "save" else 1)


if __name__ == "__main__":
    main()
