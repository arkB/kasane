"""エージェントの Hook から軽量 FTS 検索で関連記憶を自動注入する。"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import search, storage

MIN_PROMPT_CHARS = 4
MAX_QUERY_TERMS = 32
DEFAULT_TOP_K = 3
DEFAULT_MIN_SCORE = 0.02
DEFAULT_MAX_CHARS = 2500


def _extract_prompt(raw_stdin: str, query_override: str | None) -> tuple[str, str | None]:
    if query_override is not None:
        return query_override.strip(), None
    text = raw_stdin.strip()
    if not text:
        return "", None
    try:
        payload: Any = json.loads(text)
    except ValueError:
        return text, None
    if not isinstance(payload, dict):
        return "", None
    prompt = payload.get("prompt") or payload.get("query") or ""
    cwd = payload.get("cwd")
    return (
        prompt.strip() if isinstance(prompt, str) else "",
        cwd.strip() if isinstance(cwd, str) and cwd.strip() else None,
    )


def _should_skip_prompt(prompt: str) -> bool:
    if len(prompt) < MIN_PROMPT_CHARS:
        return True
    if prompt.startswith("/"):
        return True
    return False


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
) -> str:
    if _should_skip_prompt(prompt):
        return ""
    db_path = storage._resolve_db_path()
    if not db_path.is_file() or not db_path.stat().st_size:
        return ""
    query = _trim_query(prompt)
    if not query:
        return ""
    results = search.lookup(
        query,
        top_k=top_k,
        use_vector=False,
        project=project,
        since=since,
        source=source,
    )
    relevant = [r for r in results if r.score >= min_score]
    if not relevant:
        return ""
    parts: list[str] = ["<kasane_memories>"]
    used = len(parts[0]) + len("\n</kasane_memories>")
    for item in relevant:
        src = (item.metadata or {}).get("source") or "?"
        header = (
            f"[{item.created_at.strftime('%Y-%m-%d')} | source={src} | "
            f"session={item.session_id} | id={item.id}]"
        )
        block = f"{header}\n{item.chunk_text}"
        if used + len(block) + 2 > max_chars:
            remaining = max_chars - used - len(header) - 6
            if remaining < 80:
                break
            block = f"{header}\n{item.chunk_text[:remaining]}..."
        parts.append(block)
        used += len(block) + 2
    if len(parts) == 1:
        return ""
    parts.append("</kasane_memories>")
    return "\n\n".join(parts)


def format_hook_output(context: str, fmt: str) -> str:
    if not context:
        return ""
    if fmt == "text":
        return context
    return json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": context,
            }
        },
        ensure_ascii=False,
    )


def run_hook_context(args: argparse.Namespace) -> None:
    try:
        raw_stdin = "" if args.query is not None or sys.stdin.isatty() else sys.stdin.read()
        prompt, cwd = _extract_prompt(raw_stdin, args.query)
        project = args.project or (cwd if args.match_cwd else None)
        context = build_context(
            prompt,
            top_k=args.top_k,
            min_score=args.min_score,
            max_chars=args.max_chars,
            project=project,
            since=args.since,
            source=args.source,
        )
        output = format_hook_output(context, args.format)
        if output:
            print(output)
    except Exception:
        # Hooks must never block or fail the user's prompt submission.
        return


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "hook-context",
        help="Emit relevant FTS memories for agent UserPromptSubmit hooks",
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
        "--format",
        choices=["claude-hook", "text"],
        default="claude-hook",
        help="Output format (default: claude-hook)",
    )
    parser.set_defaults(func=run_hook_context)
