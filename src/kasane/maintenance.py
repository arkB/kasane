"""記憶の検査、復旧、履歴の再取り込み。"""

import json
import logging
from itertools import groupby
import os
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path

from . import storage, chunker, embedder

logger = logging.getLogger(__name__)
BUSY_TIMEOUT_MS = 5000


def _connect_ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    return conn


def _connect_rw(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    return conn


def backup(destination: Path | None = None) -> Path:
    source = storage._resolve_db_path().resolve()
    if destination is None:
        folder = source.parent / "backups"
        folder.mkdir(mode=0o700, exist_ok=True)
        destination = folder / f"{source.name}-{datetime.now():%Y%m%d-%H%M%S-%f}.bak"
    os.close(os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    try:
        with (
            closing(_connect_ro(source)) as src,
            closing(_connect_rw(destination)) as out,
        ):
            src.backup(out)
            out.execute("PRAGMA journal_mode=DELETE")
            if out.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise RuntimeError("Backup failed integrity check")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination


def daily_backup() -> Path:
    db = storage._resolve_db_path().resolve()
    folder = db.parent / "backups" / (db.name + ".daily")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    output = folder / f"{datetime.now():%Y-%m-%d}.bak"
    if not output.exists():
        backup(output)
    doctor(output)
    for old in sorted(folder.glob("????-??-??.bak"))[:-7]:
        old.unlink()
    return output


def doctor(path: Path | None = None) -> dict:
    path = path or storage._resolve_db_path()
    if not path.is_file():
        raise FileNotFoundError(path)
    import sqlite_vec

    with closing(_connect_ro(path)) as conn:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("BEGIN")
        if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise RuntimeError("SQLite integrity check failed")
        # FTS integrity-check is a special INSERT. Copy to a private temp file
        # rather than :memory: so large DBs do not exhaust RAM or touch live DB.
        temp_parent = path.resolve().parent
        try:
            tmpdir_cm = tempfile.TemporaryDirectory(
                prefix="kasane-doctor-", dir=temp_parent
            )
        except OSError:
            tmpdir_cm = tempfile.TemporaryDirectory(prefix="kasane-doctor-")
        with tmpdir_cm as tmpdir:
            snapshot_path = Path(tmpdir) / "snapshot.db"
            with closing(_connect_rw(snapshot_path)) as snapshot:
                conn.backup(snapshot)
                snapshot.execute(
                    "INSERT INTO memories_fts(memories_fts, rank) VALUES ('integrity-check',1)"
                )
        memory_count = conn.execute("SELECT count(*) FROM memories").fetchone()[0]
        vector_count = conn.execute("SELECT count(*) FROM memories_vec").fetchone()[0]
        mismatch = conn.execute(
            """
            SELECT EXISTS(
                SELECT id FROM memories EXCEPT SELECT id FROM memories_vec
            ) OR EXISTS(
                SELECT id FROM memories_vec EXCEPT SELECT id FROM memories
            )
            """
        ).fetchone()[0]
        if mismatch:
            raise RuntimeError("Vector index mismatch")
        rebuilt, total, oversized = conn.execute(
            """
            SELECT count(DISTINCT CASE WHEN json_extract(metadata,'$.parser_version')=2
                                  THEN session_id END),
                   count(DISTINCT session_id),
                   count(CASE WHEN length(chunk_text)>? THEN 1 END)
            FROM memories
        """,
            (chunker.MAX_CHUNK_CHARS,),
        ).fetchone()
        return {
            "database": str(path),
            "memories": memory_count,
            "vectors": vector_count,
            "sessions": total,
            "parser_v2_sessions": rebuilt,
            "oversized": oversized,
            "integrity": "ok",
        }


def codex_coverage() -> dict:
    """保存済み本文と同じ更新時刻の Codex 履歴を照合し、件数だけ返す。"""
    counts = Counter()
    with closing(storage._get_connection(vector=False)) as conn:
        rows = conn.execute("""
            SELECT session_id, json_extract(metadata, '$.transcript_path'),
                   json_extract(metadata, '$.transcript_mtime'), chunk_text
            FROM memories WHERE json_extract(metadata, '$.source')='codex'
            ORDER BY session_id, CAST(json_extract(metadata,'$.chunk_index') AS INTEGER), id
        """)
        for _, group in groupby(rows, key=lambda row: row[0]):
            parts = list(group)
            _, filename, mtime, _ = parts[0]
            path = Path(filename)
            if not path.is_file() or path.stat().st_mtime != mtime:
                counts["unverified_sessions"] += 1
                continue
            stored = "".join(row[3].partition("\nA: ")[2] for row in parts)
            checked = missing = 0
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        record = json.loads(line)
                    except ValueError:
                        counts["malformed_lines"] += 1
                        continue
                    payload = (
                        record.get("payload") if isinstance(record, dict) else None
                    )
                    if (
                        not isinstance(payload, dict)
                        or payload.get("phase") != "final_answer"
                    ):
                        continue
                    if payload.get("role") != "assistant":
                        continue
                    answer = chunker._join_content_parts(
                        payload.get("content", [])
                    ).strip()
                    if answer:
                        checked += 1
                        missing += int(answer not in stored)
            if path.stat().st_mtime != mtime:
                counts["unverified_sessions"] += 1
                continue
            counts["checked_sessions"] += 1
            counts["answers"] += checked
            counts["missing_answers"] += missing
    return dict(counts)


def restore(path: Path) -> None:
    target = storage._resolve_db_path().resolve()
    if path.resolve() == target:
        raise ValueError("Backup and target must differ")
    doctor(path)
    with closing(_connect_ro(path)) as src:
        src.execute("SELECT session_id, chunk_text, metadata FROM memories LIMIT 1")
        if target.exists():
            print("Previous DB:", backup())
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch(mode=0o600, exist_ok=False)
        with closing(_connect_rw(target)) as out:
            src.backup(out)
            out.execute("PRAGMA journal_mode=WAL")


def _read_history(source: str, path: str, session_id: str):
    if source == "opencode":
        db = Path(path.removeprefix("opencode-db:").rsplit("#", 1)[0])
        if not db.is_file():
            raise FileNotFoundError(db)
        return chunker.parse_opencode_session(db, session_id)[0]
    parser = {
        "codex": chunker.parse_codex_transcript,
        "claude": chunker.parse_transcript,
        "agy": chunker.parse_agy_transcript,
    }[source]
    file = Path(path)
    before = file.stat().st_mtime_ns
    chunks, _ = parser(file)
    if before != file.stat().st_mtime_ns:
        raise RuntimeError("Transcript changed while reading")
    return chunks


def rebuild(source=None, *, apply=False) -> dict:
    if not storage._resolve_db_path().is_file():
        raise FileNotFoundError(storage._resolve_db_path())
    if apply:
        print("Backup:", backup(), flush=True)
        storage.init_db()
    with closing(storage._get_connection(vector=False)) as conn:
        sessions = conn.execute("""
            SELECT session_id, json_extract(metadata,'$.source'),
                   json_extract(metadata,'$.transcript_path')
            FROM memories GROUP BY session_id ORDER BY count(*), session_id
        """).fetchall()
    counts = Counter()
    for sid, kind, path in sessions:
        if source and source != kind:
            continue
        if kind not in ("claude", "codex", "opencode", "agy") or not path:
            counts["preserved"] += 1
            continue
        try:
            if kind == "codex" and chunker.is_codex_review_session(path):
                # 承認判定の会話は取り込み対象外になった。以前の版で入った分を消す
                if apply:
                    storage.delete_session(sid)
                counts["excluded"] += 1
                continue
            chunks = _read_history(kind, path, sid)
            if not chunks or any(c.session_id != sid for c in chunks):
                counts["preserved"] += 1
                continue
            if apply and not storage.sync_session(
                chunks, embedder.encode, rebuild=True
            ):
                counts["preserved"] += 1
                continue
            counts["updated" if apply else "eligible"] += 1
            counts["chunks"] += len(chunks)
        except FileNotFoundError:
            counts["missing_preserved"] += 1
        except Exception:
            logger.exception("Preserving session %s after rebuild error", sid)
            counts["errors"] += 1
    return dict(counts)


def reembed(*, apply: bool = False, batch: int = 32) -> dict:
    """保存済みの記憶を既定の方式（モデルと prefix）でベクトル化し直す。

    新しいベクトルは別の表に書き、全件そろってから差し替える。途中で止めても検索は
    旧方式のまま動き、もう一度実行すると続きから再開する。
    """
    if not storage._resolve_db_path().is_file():
        raise FileNotFoundError(storage._resolve_db_path())
    scheme = storage.embedding_scheme()
    target = storage.DEFAULT_SCHEME
    with closing(storage._get_connection(vector=False)) as conn:
        total = conn.execute("SELECT count(*) FROM memories").fetchone()[0]
    if scheme == target:
        return {"scheme": scheme, "memories": total, "reembedded": 0}
    if not apply:
        return {"scheme": scheme, "target": target, "memories": total, "eligible": total}
    print("Backup:", backup(), flush=True)
    storage.init_db()
    storage.start_reembed(target)

    def encode(texts):
        return embedder.encode(texts, prefix="passage", scheme=target)

    done = 0
    while rows := storage.pending_reembed(batch):
        vectors = encode([text for _, text in rows])
        done += storage.store_reembed(zip([i for i, _ in rows], vectors))
        print(f"Re-embedded {done} (total {total})", flush=True)
    done += storage.finish_reembed(target, encode)
    return {"scheme": target, "memories": total, "reembedded": done}


def context(memory_id: int, before: int, after: int):
    with closing(storage._get_connection(vector=False)) as conn:
        ids = [
            r[0]
            for r in conn.execute(
                """
            SELECT id FROM memories
            WHERE session_id=(SELECT session_id FROM memories WHERE id=?)
            ORDER BY CAST(json_extract(metadata,'$.chunk_index') AS INTEGER), id
        """,
                (memory_id,),
            )
        ]
    if not ids:
        raise ValueError("Unknown memory id")
    index = ids.index(memory_id)
    ids = ids[max(0, index - before) : index + after + 1]
    rows = storage.get_memories_by_ids(ids)
    return [rows[i] for i in ids if i in rows]


def run(args):
    command = args.command
    if command == "backup":
        print(daily_backup() if args.daily else backup(args.output))
    elif command == "restore":
        restore(args.path)
        print(json.dumps(doctor()))
    elif command == "doctor":
        report = doctor()
        if args.coverage:
            report["codex"] = codex_coverage()
        print(json.dumps(report))
        if report.get("codex", {}).get("missing_answers"):
            raise SystemExit(1)
    elif command == "rebuild":
        result = rebuild(args.source, apply=args.apply)
        print(json.dumps(result))
        if result.get("errors"):
            raise SystemExit(1)
    elif command == "reembed":
        print(json.dumps(reembed(apply=args.apply)))
    elif command == "context":
        if min(args.before, args.after) < 0:
            raise ValueError("Context counts must be non-negative")
        for row in context(args.id, args.before, args.after):
            print(f"[{row.id}] {row.chunk_text}")
    else:
        if storage.get_session_import_info(args.session) is None:
            raise ValueError("Unknown session")
        if command == "forget":
            storage.delete_session(args.session, forget=True)
        else:
            storage.set_import_state(
                "pin:" + args.session, "1" if command == "pin" else "0"
            )
        print(command, args.session)


def register(subparsers):
    def add(command, help_text):
        parser = subparsers.add_parser(command, help=help_text)
        parser.set_defaults(func=run)
        return parser

    add("doctor", "Check SQLite, FTS and vector indexes").add_argument(
        "--coverage",
        action="store_true",
        help="Compare stored Codex answers with unchanged source transcripts",
    )
    options = add(
        "backup", "Create a private SQLite backup"
    ).add_mutually_exclusive_group()
    options.add_argument("--output", type=Path)
    options.add_argument(
        "--daily", action="store_true", help="Keep the last seven daily backups"
    )
    restore_parser = add(
        "restore", "Restore a verified backup with the watcher stopped"
    )
    restore_parser.add_argument("path", type=Path)
    restore_parser.add_argument("--yes", required=True, action="store_true")
    rebuild_parser = add("rebuild", "Preview re-parsing stored transcripts")
    rebuild_parser.add_argument(
        "--source", choices=["claude", "codex", "opencode", "agy"]
    )
    rebuild_parser.add_argument(
        "--apply", action="store_true", help="Back up, then commit by session"
    )
    add(
        "reembed", "Preview re-embedding memories with the default model and prefixes"
    ).add_argument("--apply", action="store_true", help="Back up, then re-embed")
    context_parser = add("context", "Read neighboring chunks")
    context_parser.add_argument("id", type=int)
    for flag in ("--before", "--after"):
        context_parser.add_argument(flag, type=int, default=2)
    for command in ("pin", "unpin", "forget"):
        parser = add(command, f"{command.title()} a session")
        parser.add_argument("session")
        if command == "forget":
            parser.add_argument("--yes", required=True, action="store_true")
