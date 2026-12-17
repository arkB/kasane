import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from kasane import chunker
from kasane.chunker import (
    MemoryChunk,
    _create_qa_pairs,
    _extract_claude_session_info,
    _extract_codex_session_info,
    _generate_session_id,
    _is_codex_meta_message,
    _load_codex_messages,
    _load_messages,
    _split_into_chunks,
)


def test_generate_session_id():
    sid = _generate_session_id("test_transcript.jsonl")
    assert len(sid) == 16
    assert sid.isalnum()


def test_load_messages(tmp_path):
    jsonl_file = tmp_path / "test.jsonl"
    jsonl_file.write_text(
        '{"role": "human", "content": "Hello"}\n'
        '{"role": "assistant", "content": "Hi there"}\n'
        '{"role": "human", "content": "How are you?"}\n'
        '{"role": "assistant", "content": "I am fine"}\n',
        encoding="utf-8",
    )
    messages = _load_messages(jsonl_file)
    assert len(messages) == 4
    assert messages[0]["role"] == "human"
    assert messages[0]["content"] == "Hello"


def test_create_qa_pairs():
    messages = [
        {"role": "human", "content": "Question 1"},
        {"role": "assistant", "content": "Answer 1"},
        {"role": "human", "content": "Question 2"},
        {"role": "assistant", "content": "Answer 2"},
    ]
    pairs = _create_qa_pairs(messages)
    assert len(pairs) == 2
    assert pairs[0]["human"] == "Question 1"
    assert pairs[0]["assistant"] == "Answer 1"


def test_create_qa_pairs_handles_user_role():
    messages = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer"},
    ]
    pairs = _create_qa_pairs(messages)
    assert len(pairs) == 1
    assert pairs[0]["human"] == "Question"


def test_split_into_chunks():
    pairs = [{"human": "Q?", "assistant": "A."}]
    chunks = _split_into_chunks(
        pairs, "sid", chunker._extract_created_at(Path(__file__)), "/tmp/test.jsonl"
    )
    assert len(chunks) == 1
    assert "Q: Q?" in chunks[0].chunk_text
    assert "A: A." in chunks[0].chunk_text
    assert chunks[0].metadata["transcript_path"] == "/tmp/test.jsonl"
    assert chunks[0].metadata["chunk_index"] == 0


def test_parse_transcript_integration(tmp_path):
    jsonl_file = tmp_path / "sample.jsonl"
    jsonl_file.write_text(
        '{"role": "human", "content": "Test question?"}\n'
        '{"role": "assistant", "content": "Test answer."}\n',
        encoding="utf-8",
    )
    chunks, created_at = chunker.parse_transcript(jsonl_file)
    assert len(chunks) == 1
    assert "Q: Test question?" in chunks[0].chunk_text
    assert "A: Test answer." in chunks[0].chunk_text


def test_parse_claude_code_transcript_filters_non_conversation_content():
    fixture = Path(__file__).parent / "fixtures" / "claude_code_transcript.jsonl"

    messages = chunker._load_messages(fixture)
    assert messages == [
        {
            "role": "user",
            "content": "Claude Code transcript のパース方針を確認したい。",
        },
        {
            "role": "assistant",
            "content": "会話本文だけを保存します。\n内部ブロックは除外します。",
        },
        {"role": "user", "content": "text block だけを残して。"},
        {
            "role": "assistant",
            "content": "了解しました。text block のみを連結します。",
        },
    ]

    chunks, _ = chunker.parse_transcript(fixture)
    assert len(chunks) == 2
    chunk_text = "\n".join(chunk.chunk_text for chunk in chunks)
    assert "Q: Claude Code transcript のパース方針を確認したい。" in chunk_text
    assert "A: 会話本文だけを保存します。\n内部ブロックは除外します。" in chunk_text
    assert "Q: text block だけを残して。" in chunk_text
    assert "A: 了解しました。text block のみを連結します。" in chunk_text

    assert "{'role':" not in chunk_text
    assert "thinking" not in chunk_text
    assert "signature" not in chunk_text
    assert "tool_use" not in chunk_text
    assert "tool_result" not in chunk_text
    assert "sidechain" not in chunk_text


def test_load_codex_messages(tmp_path):
    jsonl_file = tmp_path / "codex.jsonl"
    jsonl_file.write_text(
        '{"type":"session_meta","payload":{"id":"session-1","timestamp":"2026-03-27T13:03:51.499Z"}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"kasane を Codex でも使いたい"}]}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"できます。"}]}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"developer","content":[{"type":"input_text","text":"ignore me"}]}}\n',
        encoding="utf-8",
    )
    messages = _load_codex_messages(jsonl_file)
    assert messages == [
        {"role": "user", "content": "kasane を Codex でも使いたい"},
        {"role": "assistant", "content": "できます。"},
    ]


def test_extract_codex_session_info(tmp_path):
    jsonl_file = tmp_path / "codex.jsonl"
    jsonl_file.write_text(
        '{"type":"session_meta","payload":{"id":"session-abc","timestamp":"2026-03-27T13:03:51.499Z"}}\n',
        encoding="utf-8",
    )
    session_id, created_at = _extract_codex_session_info(jsonl_file)
    assert session_id == "session-abc"
    assert created_at.isoformat().startswith("2026-03-27T13:03:51.499")


def test_parse_codex_transcript_integration(tmp_path):
    jsonl_file = tmp_path / "codex.jsonl"
    jsonl_file.write_text(
        '{"type":"session_meta","payload":{"id":"session-xyz","timestamp":"2026-03-27T13:03:51.499Z"}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"前に決めた方針は？"}]}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"watcher 方式にします。"}]}}\n',
        encoding="utf-8",
    )
    chunks, _ = chunker.parse_codex_transcript(jsonl_file)
    assert len(chunks) == 1
    assert chunks[0].session_id == "session-xyz"
    assert "Q: 前に決めた方針は？" in chunks[0].chunk_text
    assert "A: watcher 方式にします。" in chunks[0].chunk_text


def test_is_codex_meta_message_only_matches_codex_meta_blocks():
    assert _is_codex_meta_message(
        "<environment_context>\n"
        "  <cwd>/home/karaki/dev/kasane</cwd>\n"
        "  <approval_policy>on-request</approval_policy>\n"
        "</environment_context>"
    )
    assert _is_codex_meta_message(
        "<codex_internal_context source=\"goal\">\n"
        "Continue working toward the active thread goal.\n"
        "</codex_internal_context>"
    )
    assert not _is_codex_meta_message(
        "説明文として <environment_context> という文字列を扱う場合は残してください。"
    )
    assert not _is_codex_meta_message(
        "説明文として <codex_internal_context という文字列を扱う場合も残してください。"
    )


def test_parse_codex_transcript_filters_environment_context_meta_message():
    fixture = (
        Path(__file__).parent
        / "fixtures"
        / "codex_environment_context_transcript.jsonl"
    )

    messages = _load_codex_messages(fixture)
    assert messages == [
        {"role": "user", "content": "Codex transcript parser の挙動を確認したい。"},
        {"role": "assistant", "content": "通常の依頼と応答は保存します。"},
        {
            "role": "user",
            "content": "説明文として <environment_context> という文字列を扱う場合は残してください。",
        },
        {
            "role": "assistant",
            "content": "説明対象の文字列は通常の会話として扱います。",
        },
        {
            "role": "user",
            "content": "説明文として <codex_internal_context という文字列を扱う場合も残してください。",
        },
        {
            "role": "assistant",
            "content": "内部コンテキスト名の説明は通常の会話として扱います。",
        },
    ]

    chunks, _ = chunker.parse_codex_transcript(fixture)
    assert len(chunks) == 3
    chunk_text = "\n".join(chunk.chunk_text for chunk in chunks)

    assert "Q: Codex transcript parser の挙動を確認したい。" in chunk_text
    assert "A: 通常の依頼と応答は保存します。" in chunk_text
    assert (
        "Q: 説明文として <environment_context> という文字列を扱う場合は残してください。"
        in chunk_text
    )
    assert "A: 説明対象の文字列は通常の会話として扱います。" in chunk_text
    assert (
        "Q: 説明文として <codex_internal_context という文字列を扱う場合も残してください。"
        in chunk_text
    )
    assert "A: 内部コンテキスト名の説明は通常の会話として扱います。" in chunk_text

    assert "<cwd>" not in chunk_text
    assert "approval_policy" not in chunk_text
    assert "sandbox_mode" not in chunk_text
    assert "network_access" not in chunk_text
    assert "Continue working toward the active thread goal" not in chunk_text


def test_extract_claude_session_info_with_timestamp(tmp_path):
    jsonl_file = tmp_path / "abc123.jsonl"
    jsonl_file.write_text(
        '{"type":"mode","mode":"default"}\n'
        '{"type":"user","message":{"role":"user","content":"hello"},"timestamp":"2025-11-15T08:30:00.000Z"}\n',
        encoding="utf-8",
    )
    session_id, created_at = _extract_claude_session_info(jsonl_file)
    assert session_id == _generate_session_id("abc123.jsonl")
    assert created_at.isoformat().startswith("2025-11-15T08:30:00")


def test_extract_claude_session_info_without_timestamp(tmp_path):
    jsonl_file = tmp_path / "no_ts.jsonl"
    jsonl_file.write_text(
        '{"type":"mode","mode":"default"}\n'
        '{"type":"user","message":{"role":"user","content":"hello"}}\n',
        encoding="utf-8",
    )
    import os
    os.utime(jsonl_file, (1700000000.0, 1700000000.0))
    session_id, created_at = _extract_claude_session_info(jsonl_file)
    assert session_id == _generate_session_id("no_ts.jsonl")
    expected = datetime.fromtimestamp(1700000000.0, tz=timezone.utc)
    assert created_at == expected


def test_parse_transcript_chunks_have_claude_source(tmp_path):
    jsonl_file = tmp_path / "session.jsonl"
    jsonl_file.write_text(
        '{"role": "human", "content": "What is kasane?"}\n'
        '{"role": "assistant", "content": "A memory system."}\n',
        encoding="utf-8",
    )
    chunks, _ = chunker.parse_transcript(jsonl_file)
    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "claude"


def test_parse_codex_transcript_chunks_have_codex_source(tmp_path):
    jsonl_file = tmp_path / "codex.jsonl"
    jsonl_file.write_text(
        '{"type":"session_meta","payload":{"id":"s1","timestamp":"2026-01-01T00:00:00.000Z"}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"q"}]}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"a"}]}}\n',
        encoding="utf-8",
    )
    chunks, _ = chunker.parse_codex_transcript(jsonl_file)
    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "codex"


def test_parse_opencode_session_chunks_have_opencode_source(tmp_path):
    db_path = tmp_path / "opencode.db"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE session (id TEXT PRIMARY KEY, directory TEXT, time_created INTEGER, time_updated INTEGER, time_archived INTEGER);
        CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT);
        CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT);
        """
    )
    cur.execute("INSERT INTO session VALUES (?, ?, ?, ?, ?)", ("s1", "/tmp", 1000000000000, 1000000001000, None))
    cur.execute("INSERT INTO message VALUES (?, ?, ?, ?, ?)", ("m1", "s1", 1000000000000, 1000000000000, '{"role":"user"}'))
    cur.execute("INSERT INTO message VALUES (?, ?, ?, ?, ?)", ("m2", "s1", 1000000000001, 1000000000001, '{"role":"assistant"}'))
    cur.execute("INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)", ("p1", "m1", "s1", 1000000000000, 1000000000000, '{"type":"text","text":"q"}'))
    cur.execute("INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)", ("p2", "m2", "s1", 1000000000001, 1000000000001, '{"type":"text","text":"a"}'))
    conn.commit()
    conn.close()

    chunks, _ = chunker.parse_opencode_session(db_path, "s1")
    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "opencode"


def test_parse_opencode_session_integration(tmp_path):
    db_path = tmp_path / "opencode.db"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "CREATE TABLE session (id TEXT PRIMARY KEY, directory TEXT, time_created INTEGER, time_updated INTEGER, time_archived INTEGER)"
    )
    cur.execute(
        "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT)"
    )
    cur.execute(
        "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT)"
    )
    cur.execute(
        "INSERT INTO session VALUES (?, ?, ?, ?, ?)",
        ("ses_1", "/tmp/project", 1774540537313, 1774541463395, None),
    )
    cur.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?, ?)",
        (
            "msg_1",
            "ses_1",
            1774540537313,
            1774540537313,
            '{"role":"user"}',
        ),
    )
    cur.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?, ?)",
        (
            "msg_2",
            "ses_1",
            1774540537314,
            1774540537315,
            '{"role":"assistant"}',
        ),
    )
    cur.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
        (
            "prt_1",
            "msg_1",
            "ses_1",
            1774540537313,
            1774540537313,
            '{"type":"text","text":"kasane を opencode でも使いたい"}',
        ),
    )
    cur.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
        (
            "prt_2",
            "msg_2",
            "ses_1",
            1774540537314,
            1774540537314,
            '{"type":"reasoning","text":"ignore"}',
        ),
    )
    cur.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
        (
            "prt_3",
            "msg_2",
            "ses_1",
            1774540537315,
            1774540537315,
            '{"type":"text","text":"watcher 方式で使えます。"}',
        ),
    )
    conn.commit()
    conn.close()

    chunks, created_at = chunker.parse_opencode_session(db_path, "ses_1")
    assert len(chunks) == 1
    assert chunks[0].session_id == "ses_1"
    assert "Q: kasane を opencode でも使いたい" in chunks[0].chunk_text
    assert "A: watcher 方式で使えます。" in chunks[0].chunk_text
    assert chunks[0].metadata["transcript_path"].startswith("opencode-db:")
    assert chunks[0].metadata["transcript_mtime"] == 1774541463.395
    assert created_at == datetime.fromtimestamp(1774540537313 / 1000, tz=timezone.utc)


def test_parse_transcripts_read_jsonl_in_single_pass(tmp_path, monkeypatch):
    import builtins

    claude = tmp_path / "claude.jsonl"
    claude.write_text(
        '{"type":"user","cwd":"/tmp/app","timestamp":"2026-01-01T00:00:00Z","message":{"role":"user","content":"q"}}\n'
        '{"type":"assistant","message":{"role":"assistant","content":"a"}}\n',
        encoding="utf-8",
    )
    codex = tmp_path / "codex.jsonl"
    codex.write_text(
        '{"type":"session_meta","payload":{"id":"s1","timestamp":"2026-01-01T00:00:00Z","cwd":"/tmp/app"}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"q"}]}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"a"}]}}\n',
        encoding="utf-8",
    )
    real_open = builtins.open
    opens: list[Path] = []

    def counting_open(file, *args, **kwargs):
        opens.append(Path(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counting_open)
    c_chunks, _ = chunker.parse_transcript(claude)
    x_chunks, _ = chunker.parse_codex_transcript(codex)
    assert c_chunks[0].metadata["project"] == "app"
    assert x_chunks[0].metadata["project"] == "app"
    assert opens.count(claude) == 1
    assert opens.count(codex) == 1


def test_parse_agy_transcript_extracts_user_request_and_model_response(tmp_path):
    logs_dir = tmp_path / "conv-uuid-1234" / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True)
    transcript = logs_dir / "transcript_full.jsonl"
    transcript.write_text(
        '{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","created_at":"2026-12-16T14:31:37Z","content":"<USER_REQUEST>\\nレビューして。\\n</USER_REQUEST>\\n<ADDITIONAL_METADATA>\\nThe current local time is: 2026-12-16T23:31:37+09:00.\\n</ADDITIONAL_METADATA>"}\n'
        '{"step_index":1,"source":"MODEL","type":"PLANNER_RESPONSE","created_at":"2026-12-16T14:31:38Z","thinking":"internal thought","tool_calls":[{"name":"run_command"}]}\n'
        '{"step_index":2,"source":"MODEL","type":"GENERIC","created_at":"2026-12-16T14:31:39Z","content":"tool output should be ignored"}\n'
        '{"step_index":3,"source":"MODEL","type":"PLANNER_RESPONSE","created_at":"2026-12-16T14:32:00Z","content":"レビュー結果です。","thinking":"hidden"}\n',
        encoding="utf-8",
    )
    chunks, created_at = chunker.parse_agy_transcript(transcript)
    assert len(chunks) == 1
    assert chunks[0].session_id == "conv-uuid-1234"
    assert chunks[0].metadata["source"] == "agy"
    assert chunks[0].chunk_text == "Q: レビューして。\nA: レビュー結果です。"
    assert created_at == datetime(2026, 12, 16, 14, 31, 37, tzinfo=timezone.utc)
    assert "ADDITIONAL_METADATA" not in chunks[0].chunk_text
    assert "tool output" not in chunks[0].chunk_text
    assert "hidden" not in chunks[0].chunk_text


def test_extract_agy_user_text_preserves_literal_closing_tag():
    raw = (
        "<USER_REQUEST>\n"
        "説明用に </USER_REQUEST> タグを含む質問です。\n"
        "</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\nmeta\n</ADDITIONAL_METADATA>"
    )
    assert (
        chunker._extract_agy_user_text(raw)
        == "説明用に </USER_REQUEST> タグを含む質問です。"
    )


def test_codex_approval_review_sessions_are_not_imported(tmp_path):
    """Codex が承認判定のために起こした会話（guardian）は記憶にしない。"""
    review = tmp_path / "review.jsonl"
    review.write_text(
        '{"type":"session_meta","payload":{"id":"r1","timestamp":"2026-09-23T13:20:58Z",'
        '"source":{"subagent":{"other":"guardian"}},"thread_source":"guardian_review"}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"The following is the Codex agent history"}]}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"allow"}]}}\n',
        encoding="utf-8",
    )
    normal = tmp_path / "normal.jsonl"
    normal.write_text(
        '{"type":"session_meta","payload":{"id":"n1","timestamp":"2026-09-23T13:20:58Z","source":"cli","thread_source":"user"}}\n',
        encoding="utf-8",
    )
    assert chunker.parse_codex_transcript(review)[0] == []
    assert chunker.is_codex_review_session(review)
    assert not chunker.is_codex_review_session(normal)
