"""エージェントの Hook から関連記憶を自動注入する。

- UserPromptSubmit: プロンプトに関係する過去の会話を差し込む。全文検索にはプロンプトから
  抜き出した語を、ベクトル検索（watcher がモデルを持っているときだけ）には文全体を使う
- SessionStart: 同じプロジェクトの直近のセッションで何をしていたかを差し込む
いま話している会話自身と、同じ会話ですでに差し込んだ記憶は除く。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from . import search, search_server, storage
from .chunker import _generate_session_id

MIN_PROMPT_CHARS = 4
MAX_QUERY_TERMS = 32
DEFAULT_TOP_K = 3
# 28 問と無関係な質問 10 問で決めた。全文検索だけのとき無関係な質問はすべて落ちる
DEFAULT_MIN_SCORE = 0.025
DEFAULT_MAX_CHARS = 2500


DEFAULT_RECENT_SESSIONS = 2
STATE_TTL_SECONDS = 7 * 86400


def _read_payload(raw_stdin: str, query_override: str | None) -> dict[str, Any]:
    """Hook の入力を読む。JSON でなければ全体をプロンプトとして扱う。"""
    if query_override is not None:
        return {"prompt": query_override.strip()}
    text = raw_stdin.strip()
    if not text:
        return {}
    try:
        payload: Any = json.loads(text)
    except ValueError:
        return {"prompt": text}
    return payload if isinstance(payload, dict) else {}


def _text(payload: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _extract_prompt(raw_stdin: str, query_override: str | None) -> tuple[str, str | None]:
    payload = _read_payload(raw_stdin, query_override)
    return _text(payload, "prompt", "query") or "", _text(payload, "cwd")


def _current_session(payload: dict[str, Any]) -> tuple[set[str], set[str]]:
    """いま話している会話の kasane のセッション ID と transcript のパスを返す。"""
    path = _text(payload, "transcript_path")
    session = _text(payload, "session_id")
    names = {Path(path).name} if path else set()
    if session:
        names.add(f"{session}.jsonl")
    return {_generate_session_id(n) for n in names}, {path} if path else set()


def _state_file(payload: dict[str, Any]) -> Path | None:
    session = re.sub(r"[^A-Za-z0-9_-]", "", _text(payload, "session_id") or "")
    if not session:
        return None
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "kasane" / "hook" / f"{session}.json"


def _load_injected(path: Path | None) -> set[int]:
    if path is None or not path.is_file():
        return set()
    try:
        return {int(i) for i in json.loads(path.read_text())}
    except (OSError, ValueError, TypeError):
        return set()


def _save_injected(path: Path | None, ids: set[int]) -> None:
    """差し込んだ記憶の id を会話ごとに覚える。古い会話の記録はついでに消す。"""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(ids)))
    cutoff = time.time() - STATE_TTL_SECONDS
    for old in path.parent.glob("*.json"):
        try:
            if old.stat().st_mtime < cutoff:
                old.unlink()
        except OSError:
            pass


# <task-notification> のように、エージェントが自動で送る通知はタグで始まる。人の依頼ではない
_SYSTEM_PROMPT = re.compile(r"\s*<[a-z][a-z0-9_-]*>")


def _should_skip_prompt(prompt: str) -> bool:
    if len(prompt) < MIN_PROMPT_CHARS:
        return True
    if prompt.startswith("/"):
        return True
    if _SYSTEM_PROMPT.match(prompt):
        return True
    return False


# 漢字・カタカナのつながりと、英数字で始まる語（記号を含むファイル名なども）を拾う。
# ひらがなと句読点は区切りとして捨てるので、形態素解析なしで日本語の文から語が取れる
_TERM = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_.\-/#+]*[A-Za-z0-9#+]|[A-Za-z0-9]"
    r"|[\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff々〆ヶ]+"
)
# どの会話にも出てくる語。拾うと関係のない記憶ばかり当たる
_GENERIC = {
    "確認", "修正", "対応", "作成", "追加", "変更", "削除", "実装", "問題", "結果",
    "方法", "場合", "今回", "前回", "以前", "最初", "全部", "一番", "必要", "可能",
    "使用", "利用", "教", "説明", "比較", "検討", "状態", "感", "今", "何",
}


def keywords(prompt: str, max_terms: int = 12) -> list[str]:
    """プロンプトから全文検索に使う語を抜き出す。2 文字未満とありふれた語は捨てる。"""
    terms: dict[str, None] = {}
    for term in _TERM.findall(prompt):
        if len(term) < 2 or term in _GENERIC or term.isdigit():
            continue
        terms.setdefault(term.casefold() if term.isascii() else term)
        if len(terms) >= max_terms:
            break
    return list(terms)


def _trim_query(prompt: str, max_terms: int = MAX_QUERY_TERMS) -> str:
    terms = list(dict.fromkeys(prompt.split()))[:max_terms]
    return " ".join(terms)


def build_context(
    prompt: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    max_chars: int = DEFAULT_MAX_CHARS,
    project: str | None = None,
    since: str | None = None,
    source: str | None = None,
    use_vector: bool = True,
    exclude_sessions: set[str] = frozenset(),
    exclude_paths: set[str] = frozenset(),
    skip_ids: set[int] = frozenset(),
    injected: set[int] | None = None,
) -> str:
    """プロンプトに関係する記憶を <kasane_memories> にまとめて返す。

    injected を渡すと、差し込んだ記憶の id をそこに足す。
    """
    if _should_skip_prompt(prompt):
        return ""
    db_path = storage._resolve_db_path()
    if not db_path.is_file() or not db_path.stat().st_size:
        return ""
    query = " ".join(keywords(prompt)) or _trim_query(prompt)
    if not query:
        return ""
    results = search.lookup(
        query,
        top_k=min(100, top_k + len(skip_ids) + 5),
        use_vector=use_vector,
        vector_query=prompt[:2000] if use_vector else None,
        project=project,
        since=since,
        source=source,
    )
    candidates = [
        r
        for r in results
        if r.score >= min_score
        and r.session_id not in exclude_sessions
        and (r.metadata or {}).get("transcript_path") not in exclude_paths
    ]
    # 一番よく合う記憶をこの会話ですでに渡していれば、同じ話題の続きとみなして足さない。
    # 残りは劣る候補で、28 問の測定では 3 分の 2 が別の話題だった
    if not candidates or candidates[0].id in skip_ids:
        return ""
    relevant = [r for r in candidates if r.id not in skip_ids][:top_k]
    if not relevant:
        return ""
    parts: list[str] = [
        "<kasane_memories>\n過去の会話から自動で引いた関連記憶。古い可能性があるので、"
        "現在のコードやファイルと食い違うときはそちらを優先する。"
    ]
    used = len(parts[0]) + len("\n</kasane_memories>")
    # 1 件目の長い記憶で枠が埋まらないよう、1 件あたりの長さを均等に割り当てる
    share = max(200, (max_chars - used) // len(relevant) - 2)
    for item in relevant:
        src = (item.metadata or {}).get("source") or "?"
        header = (
            f"[{item.created_at.strftime('%Y-%m-%d')} | source={src} | "
            f"session={item.session_id} | id={item.id}]"
        )
        text = item.chunk_text
        room = share - len(header) - 1
        if len(text) > room:
            text = text[: max(0, room - 3)] + "..."
        block = f"{header}\n{text}"
        if used + len(block) + 2 > max_chars:
            remaining = max_chars - used - len(header) - 6
            if remaining < 80:
                break
            block = f"{header}\n{item.chunk_text[:remaining]}..."
        parts.append(block)
        used += len(block) + 2
        if injected is not None:
            injected.add(item.id)
    if len(parts) == 1:
        return ""
    parts.append("</kasane_memories>")
    return "\n\n".join(parts)


# エージェントが内部で起こす会話（Codex の承認チェックなど）。人の作業ではないので一覧に出さない
_MACHINE_PROMPTS = ("The following is the Codex agent history", ">>> APPROVAL REQUEST")


def _question(text: str, limit: int) -> str | None:
    """チャンクの Q 部分を 1 行に縮める。ツールの通知など < で始まるものは使わない。"""
    if not text.startswith("Q:"):
        return None
    q = text[2:].split("\nA:", 1)[0].strip()
    if not q or q.startswith("<"):
        return None
    q = " ".join(q.split())
    return q if len(q) <= limit else q[:limit] + "…"


def build_session_context(
    project: str,
    *,
    limit: int = DEFAULT_RECENT_SESSIONS,
    exclude_sessions: set[str] = frozenset(),
    max_chars: int = 1200,
) -> str:
    """同じプロジェクトの直近のセッションの、最初と最後の依頼を一覧にする。"""
    db_path = storage._resolve_db_path()
    if not project or not db_path.is_file() or not db_path.stat().st_size:
        return ""
    lines = []
    for item in storage.recent_sessions(project, limit=limit * 5, exclude=exclude_sessions):
        questions = [q for q in (_question(t, 120) for t in item["texts"]) if q]
        if not questions or questions[0].startswith(_MACHINE_PROMPTS):
            continue
        if len(lines) >= limit:
            break
        day = datetime.fromisoformat(item["last"]).strftime("%Y-%m-%d")
        line = f"- {day} | source={item['source'] or '?'} | session={item['session_id']}\n  最初: {questions[0]}"
        if len(questions) > 1:
            line += f"\n  最後: {questions[-1]}"
        lines.append(line)
    if not lines:
        return ""
    body = "\n".join(lines)[:max_chars]
    return (
        "<kasane_recent_sessions>\n"
        "このプロジェクトの直近のセッション（kasane の記憶）。続きの作業なら、"
        "kasane の search_memories / get_memory_context で詳細を引ける。\n"
        f"{body}\n</kasane_recent_sessions>"
    )


def format_hook_output(context: str, fmt: str, event: str = "UserPromptSubmit") -> str:
    if not context:
        return ""
    if fmt == "text":
        return context
    return json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": event,
                "additionalContext": context,
            }
        },
        ensure_ascii=False,
    )


def run_hook_context(args: argparse.Namespace) -> None:
    try:
        raw_stdin = "" if args.query is not None or sys.stdin.isatty() else sys.stdin.read()
        payload = _read_payload(raw_stdin, args.query)
        cwd = _text(payload, "cwd")
        project = args.project or (cwd if args.match_cwd else None)
        sessions, paths = _current_session(payload)
        if payload.get("hook_event_name") == "SessionStart":
            # resume や compact では会話の中身がすでにあるので、新しく始めたときだけ
            if payload.get("source") not in (None, "startup", "clear"):
                return
            if not args.no_vector:
                # 最初のプロンプトまでに watcher がモデルを読み込んでおけるよう、先に起こす
                search_server.request_search("warmup", top_k=1, timeout=0.05)
            context = build_session_context(
                args.project or cwd or "", exclude_sessions=sessions
            )
            output = format_hook_output(context, args.format, "SessionStart")
        else:
            state = _state_file(payload)
            injected = _load_injected(state)
            before = set(injected)
            context = build_context(
                _text(payload, "prompt", "query") or "",
                top_k=args.top_k,
                min_score=args.min_score,
                max_chars=args.max_chars,
                project=project,
                since=args.since,
                source=args.source,
                use_vector=not args.no_vector,
                exclude_sessions=sessions,
                exclude_paths=paths,
                skip_ids=before,
                injected=injected,
            )
            if injected != before:
                _save_injected(state, injected)
            output = format_hook_output(context, args.format)
        if output:
            print(output)
    except Exception:
        # Hooks must never block or fail the user's prompt submission.
        return


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "hook-context",
        help="Emit relevant memories for agent UserPromptSubmit / SessionStart hooks",
    )
    parser.add_argument("--query", help="Override prompt text instead of reading stdin")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--project", help="Filter by project name or cwd")
    parser.add_argument(
        "--match-cwd",
        action="store_true",
        help="Filter by the cwd field provided in hook JSON input",
    )
    parser.add_argument("--since", help="ISO date or relative period, e.g. 90d")
    parser.add_argument(
        "--source", choices=["claude", "codex", "opencode", "agy"]
    )
    parser.add_argument(
        "--no-vector",
        action="store_true",
        help="Use full-text search only, even when the watcher has the model loaded",
    )
    parser.add_argument(
        "--format",
        choices=["claude-hook", "text"],
        default="claude-hook",
        help="Output format (default: claude-hook)",
    )
    parser.set_defaults(func=run_hook_context)
