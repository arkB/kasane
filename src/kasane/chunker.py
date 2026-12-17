import hashlib
import json
import logging
import os
import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .storage import MemoryChunk

logger = logging.getLogger(__name__)

MAX_CHUNK_CHARS = 2000


def parse_transcript(file_path: str | Path) -> tuple[list[MemoryChunk], datetime]:
    file_path = Path(file_path)
    session_id = _generate_session_id(file_path.name)
    transcript_mtime = os.path.getmtime(file_path)
    created_at: datetime | None = None
    cwd = ""
    messages: list[dict[str, str]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"Invalid JSON at line {line_num}: {e}")
                continue
            if not isinstance(obj, dict):
                continue
            if created_at is None:
                ts = obj.get("timestamp")
                if isinstance(ts, str):
                    created_at = _parse_iso8601(ts)
            if not cwd and obj.get("cwd"):
                cwd = str(obj["cwd"])
            message = _extract_claude_message(obj)
            if message is not None:
                messages.append(message)
    if created_at is None:
        created_at = _extract_created_at(file_path)
    pairs = _create_qa_pairs(messages)
    chunks = _split_into_chunks(
        pairs,
        session_id,
        created_at,
        str(file_path),
        transcript_mtime=transcript_mtime,
        source="claude",
    )
    _annotate(chunks, cwd)
    logger.info(f"Parsed {len(chunks)} chunks from {file_path}")
    return chunks, created_at


def is_codex_review_meta(payload: object) -> bool:
    """Codex が操作の承認を判定するために内部で起こした会話（guardian）なら True。

    人とのやりとりではなく、本来の会話の履歴を丸ごと貼った判定用のプロンプトなので取り込まない。
    """
    if not isinstance(payload, dict):
        return False
    source = payload.get("source")
    subagent = source.get("subagent") if isinstance(source, dict) else None
    return payload.get("thread_source") == "guardian_review" or (
        isinstance(subagent, dict) and subagent.get("other") == "guardian"
    )


def is_codex_review_session(file_path: str | Path) -> bool:
    """Codex の transcript が承認判定の会話かを先頭の session_meta で判定する。"""
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                return False
            if isinstance(obj, dict) and obj.get("type") == "session_meta":
                return is_codex_review_meta(obj.get("payload"))
            return False
    return False


def parse_codex_transcript(file_path: str | Path) -> tuple[list[MemoryChunk], datetime]:
    file_path = Path(file_path)
    transcript_mtime = os.path.getmtime(file_path)
    session_id: str | None = None
    created_at: datetime | None = None
    saw_session_meta = False
    cwd = ""
    messages: list[dict[str, str]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"Invalid JSON at line {line_num}: {e}")
                continue
            if not isinstance(obj, dict):
                continue
            if not saw_session_meta and obj.get("type") == "session_meta":
                saw_session_meta = True
                payload = obj.get("payload", {})
                if is_codex_review_meta(payload):
                    logger.info(f"Skipping Codex approval review session {file_path}")
                    return [], _extract_created_at(file_path)
                if isinstance(payload, dict):
                    sid = payload.get("id")
                    timestamp = payload.get("timestamp")
                    if sid and isinstance(timestamp, str):
                        session_id = str(sid)
                        created_at = _parse_iso8601(timestamp)
            if not cwd:
                meta = obj.get("payload") if obj.get("type") == "session_meta" else obj
                if isinstance(meta, dict) and meta.get("cwd"):
                    cwd = str(meta["cwd"])
            message = _extract_codex_message(obj)
            if message is not None:
                messages.append(message)
    if session_id is None or created_at is None:
        session_id = _generate_session_id(file_path.name)
        created_at = _extract_created_at(file_path)
    pairs = _create_qa_pairs(messages)
    chunks = _split_into_chunks(
        pairs,
        session_id,
        created_at,
        str(file_path),
        transcript_mtime=transcript_mtime,
        source="codex",
    )
    _annotate(chunks, cwd)
    logger.info(f"Parsed {len(chunks)} Codex chunks from {file_path}")
    return chunks, created_at


def _extract_agy_session_id(file_path: Path) -> str:
    if (
        file_path.parent.name == "logs"
        and file_path.parent.parent.name == ".system_generated"
        and file_path.parent.parent.parent.name
    ):
        return file_path.parent.parent.parent.name
    return _generate_session_id(file_path.name)


def _extract_agy_user_text(content: str) -> str:
    match = re.search(r"<USER_REQUEST>\s*(.*)\s*</USER_REQUEST>", content, flags=re.S)
    if match:
        return match.group(1).strip()
    cleaned = re.sub(
        r"<(ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>.*?</\1>",
        "",
        content,
        flags=re.S,
    )
    return cleaned.strip()


def _extract_agy_message(obj: dict[str, Any]) -> dict[str, str] | None:
    obj_type = obj.get("type")
    source = obj.get("source")
    content = obj.get("content")
    if not isinstance(content, str):
        return None
    if obj_type == "USER_INPUT" and source == "USER_EXPLICIT":
        text = _extract_agy_user_text(content)
        if text:
            return {"role": "user", "content": text}
    elif obj_type == "PLANNER_RESPONSE" and source == "MODEL":
        text = content.strip()
        if text:
            return {"role": "assistant", "content": text}
    return None


def _extract_agy_session_info(file_path: Path) -> tuple[str, datetime]:
    session_id = _extract_agy_session_id(file_path)
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"Invalid JSON at line {line_num}: {e}")
                    continue
                if not isinstance(obj, dict):
                    continue
                ts = obj.get("created_at")
                if isinstance(ts, str):
                    return session_id, _parse_iso8601(ts)
    except OSError:
        pass
    return session_id, _extract_created_at(file_path)


def parse_agy_transcript(file_path: str | Path) -> tuple[list[MemoryChunk], datetime]:
    file_path = Path(file_path)
    session_id = _extract_agy_session_id(file_path)
    transcript_mtime = os.path.getmtime(file_path)
    created_at: datetime | None = None
    messages: list[dict[str, str]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"Invalid JSON at line {line_num}: {e}")
                continue
            if not isinstance(obj, dict):
                continue
            if created_at is None:
                ts = obj.get("created_at")
                if isinstance(ts, str):
                    created_at = _parse_iso8601(ts)
            message = _extract_agy_message(obj)
            if message is not None:
                messages.append(message)
    if created_at is None:
        created_at = _extract_created_at(file_path)
    pairs = _create_qa_pairs(messages)
    chunks = _split_into_chunks(
        pairs,
        session_id,
        created_at,
        str(file_path),
        transcript_mtime=transcript_mtime,
        source="agy",
    )
    _annotate(chunks, "")
    logger.info(f"Parsed {len(chunks)} agy chunks from {file_path}")
    return chunks, created_at


def parse_opencode_session(
    db_path: str | Path, session_id: str
) -> tuple[list[MemoryChunk], datetime]:
    db_path = Path(db_path)
    session_meta, messages = _load_opencode_session(db_path, session_id)
    created_at = datetime.fromtimestamp(
        session_meta["time_created"] / 1000, tz=timezone.utc
    )
    session_updated = session_meta["time_updated"] / 1000
    pairs = _create_qa_pairs(messages)
    transcript_path = f"opencode-db:{db_path}#{session_id}"
    chunks = _split_into_chunks(
        pairs,
        session_id,
        created_at,
        transcript_path,
        transcript_mtime=session_updated,
        source="opencode",
    )
    _annotate(chunks, session_meta["directory"] or "")
    logger.info(f"Parsed {len(chunks)} OpenCode chunks from session {session_id}")
    return chunks, created_at


def _generate_session_id(filename: str) -> str:
    return hashlib.sha256(filename.encode()).hexdigest()[:16]


def _extract_created_at(file_path: Path) -> datetime:
    mtime = os.path.getmtime(file_path)
    return datetime.fromtimestamp(mtime, tz=timezone.utc)


def _parse_iso8601(value: str) -> datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return datetime.fromisoformat(value)


def _extract_codex_session_info(file_path: Path) -> tuple[str, datetime]:
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"Invalid JSON at line {line_num}: {e}")
                continue
            if obj.get("type") != "session_meta":
                continue
            payload = obj.get("payload", {})
            session_id = payload.get("id")
            timestamp = payload.get("timestamp")
            if not session_id:
                break
            if isinstance(timestamp, str):
                return str(session_id), _parse_iso8601(timestamp)
            break
    return _generate_session_id(file_path.name), _extract_created_at(file_path)


def _extract_claude_session_info(file_path: Path) -> tuple[str, datetime]:
    session_id = _generate_session_id(file_path.name)
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"Invalid JSON at line {line_num}: {e}")
                    continue
                ts = obj.get("timestamp")
                if isinstance(ts, str):
                    return session_id, _parse_iso8601(ts)
    except OSError:
        pass
    return session_id, _extract_created_at(file_path)


def _extract_claude_message(obj: dict[str, Any]) -> dict[str, str] | None:
    if obj.get("isSidechain") is True or obj.get("isMeta") is True:
        return None

    obj_type = obj.get("type")
    if obj_type in ("user", "assistant"):
        message = obj.get("message")
        if not isinstance(message, dict):
            return None
        role = message.get("role", "")
        content = _join_claude_content_parts(message.get("content", ""))
    elif "role" in obj:
        role = obj.get("role", "")
        content = obj.get("content", "")
        if isinstance(content, list):
            content_parts = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    content_parts.append(item["text"])
                elif isinstance(item, str):
                    content_parts.append(item)
            content = "\n".join(content_parts)
    else:
        return None
    if role and content:
        return {"role": role, "content": str(content)}
    return None


def _load_messages(file_path: Path) -> list[dict[str, str]]:
    messages = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"Invalid JSON at line {line_num}: {e}")
                continue
            if not isinstance(obj, dict):
                continue
            message = _extract_claude_message(obj)
            if message is not None:
                messages.append(message)
    return messages


def _join_claude_content_parts(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        content_parts = [
            item["text"]
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
            and item.get("text")
        ]
        return "\n".join(content_parts)
    return ""


def _join_content_parts(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Iterable):
        content_parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text:
                    content_parts.append(text)
            elif isinstance(item, str) and item:
                content_parts.append(item)
        return "\n".join(content_parts)
    return ""


def _is_codex_meta_message(text: str) -> bool:
    stripped = text.strip()
    if stripped.startswith("<environment_context>"):
        return "</environment_context>" in stripped
    return stripped.startswith("<codex_internal_context")


def _extract_codex_message(obj: dict[str, Any]) -> dict[str, str] | None:
    payload = obj.get("payload")
    if not isinstance(payload, dict):
        return None
    if payload.get("type") != "message":
        return None
    role = payload.get("role")
    if role not in ("user", "assistant"):
        return None
    content = _join_content_parts(payload.get("content", []))
    if role == "assistant" and payload.get("phase") == "commentary":
        return None
    if role == "user":
        content = re.sub(
            r"^\s*<(environment_context|codex_internal_context)\b[^>]*>.*?</\1>\s*",
            "",
            content,
            flags=re.S,
        )
        if _is_codex_meta_message(content) or content.startswith(
            "# AGENTS.md instructions for "
        ):
            return None
    if content:
        return {"role": str(role), "content": content}
    return None


def _load_codex_messages(file_path: Path) -> list[dict[str, str]]:
    messages = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"Invalid JSON at line {line_num}: {e}")
                continue
            if not isinstance(obj, dict):
                continue
            message = _extract_codex_message(obj)
            if message is not None:
                messages.append(message)
    return messages


def _load_opencode_session(
    db_path: Path, session_id: str
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    with closing(
        sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as conn:
        conn.execute("PRAGMA busy_timeout=5000")
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, directory, time_created, time_updated FROM session WHERE id = ?",
            (session_id,),
        )
        session_row = cursor.fetchone()
        if session_row is None:
            raise ValueError(f"OpenCode session not found: {session_id}")

        cursor.execute(
            """
            SELECT
                m.id,
                m.time_created,
                m.data,
                p.time_created,
                p.data
            FROM message m
            LEFT JOIN part p ON p.message_id = m.id
            WHERE m.session_id = ?
            ORDER BY m.time_created ASC, p.time_created ASC
            """,
            (session_id,),
        )

        message_map: dict[str, dict[str, Any]] = {}
        message_order: list[str] = []
        for (
            message_id,
            _message_time,
            message_data_raw,
            _part_time,
            part_data_raw,
        ) in cursor.fetchall():
            if message_id not in message_map:
                message_data = json.loads(message_data_raw)
                message_map[message_id] = {
                    "role": message_data.get("role", ""),
                    "parts": [],
                }
                message_order.append(message_id)
            if part_data_raw:
                message_map[message_id]["parts"].append(json.loads(part_data_raw))

    messages = []
    for message_id in message_order:
        message = message_map[message_id]
        role = str(message["role"])
        if role not in ("user", "assistant"):
            continue
        text_parts = [
            part["text"]
            for part in message["parts"]
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
            and part.get("text")
        ]
        content = "\n".join(text_parts).strip()
        if content:
            messages.append({"role": role, "content": content})

    return {
        "id": session_row[0],
        "directory": session_row[1],
        "time_created": session_row[2],
        "time_updated": session_row[3],
    }, messages


def _create_qa_pairs(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    pairs = []
    for message in messages:
        role = message["role"].lower()
        if role in ("user", "human"):
            pairs.append({"human": message["content"], "assistant": ""})
        elif role in ("assistant", "ai"):
            # Truncated or resumed transcripts may begin with an answer.
            if not pairs:
                pairs.append({"human": "", "assistant": ""})
            # Claude and OpenCode can emit several assistant messages per turn.
            pair = pairs[-1]
            pair["assistant"] = (
                pair["assistant"] + "\n\n" + message["content"]
            ).strip()
    return pairs


def _annotate(chunks: list[MemoryChunk], directory: str) -> None:
    for chunk in chunks:
        chunk.metadata.update(
            project=Path(directory).name, cwd=directory, parser_version=2
        )


def _split_into_chunks(
    pairs: list[dict[str, str]],
    session_id: str,
    created_at: datetime,
    transcript_path: str,
    transcript_mtime: float | None = None,
    source: str | None = None,
) -> list[MemoryChunk]:
    chunks = []
    chunk_index = 0
    for pair in pairs:
        human_text = pair["human"]
        assistant_text = pair["assistant"]
        combined = f"Q: {human_text}\nA: {assistant_text}"
        if len(combined) <= MAX_CHUNK_CHARS:
            chunks.append(
                MemoryChunk(
                    session_id=session_id,
                    chunk_text=combined,
                    created_at=created_at,
                    metadata={
                        "transcript_path": transcript_path,
                        "chunk_index": chunk_index,
                        "transcript_mtime": transcript_mtime,
                        "source": source,
                    },
                )
            )
            chunk_index += 1
        else:
            sub_chunks = _split_long_text(
                human_text,
                assistant_text,
                session_id,
                created_at,
                transcript_path,
                transcript_mtime=transcript_mtime,
                source=source,
            )
            for idx, sub_chunk in enumerate(sub_chunks):
                sub_chunk.metadata["chunk_index"] = chunk_index + idx
                chunks.append(sub_chunk)
            chunk_index += len(sub_chunks)
    return chunks


def _split_long_text(
    human_text: str,
    assistant_text: str,
    session_id: str,
    created_at: datetime,
    transcript_path: str,
    transcript_mtime: float | None = None,
    source: str | None = None,
) -> list[MemoryChunk]:
    chunks = []
    # Bound even a single long paragraph, including the question and answer labels.
    budget = MAX_CHUNK_CHARS - len("Q: \nA: ")
    human_budget = max(budget // 2, budget - len(assistant_text))
    answer_budget = max(budget // 2, budget - len(human_text))
    human_parts = _split_by_boundaries(human_text, human_budget)
    assistant_parts = _split_by_boundaries(assistant_text, answer_budget)
    n_parts = max(len(human_parts), len(assistant_parts))
    for i in range(n_parts):
        h_part = human_parts[i] if i < len(human_parts) else ""
        a_part = assistant_parts[i] if i < len(assistant_parts) else ""
        combined = f"Q: {h_part}\nA: {a_part}"
        chunks.append(
            MemoryChunk(
                session_id=session_id,
                chunk_text=combined,
                created_at=created_at,
                metadata={
                    "transcript_path": transcript_path,
                    "chunk_index": 0,
                    "transcript_mtime": transcript_mtime,
                    "source": source,
                },
            )
        )
    return chunks


def _split_by_boundaries(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    parts = []
    start = 0
    while len(text) - start > limit:
        end = text.rfind("\n\n", start + limit // 2, start + limit)
        start_next = end + 2 if end > start else start + limit
        parts.append(text[start:start_next])
        start = start_next
    if start < len(text):
        parts.append(text[start:])
    return parts
