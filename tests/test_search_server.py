"""search_server モジュールのテスト。"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import pytest

from kasane import search_server, storage
from kasane.storage import MemoryResult


def _make_memory(
    id: int = 1,
    session_id: str = "sess-1",
    chunk_text: str = "Q: foo\nA: bar",
    score: float = 0.5,
    created_at: datetime | None = None,
    metadata: dict | None = None,
) -> MemoryResult:
    """テスト用の MemoryResult を生成する。"""
    return MemoryResult(
        id=id,
        session_id=session_id,
        chunk_text=chunk_text,
        score=score,
        created_at=created_at or datetime(2025, 6, 1, 12, 0, 0),
        metadata=metadata or {},
    )


@pytest.fixture()
def tmp_socket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """KASANE_SEARCH_SOCKET を tmp_path 内のパスに固定する。"""
    sock_path = tmp_path / "test-search.sock"
    monkeypatch.setenv("KASANE_SEARCH_SOCKET", str(sock_path))
    return sock_path


# --- get_socket_path ---


def test_get_socket_path_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """KASANE_SEARCH_SOCKET が設定されていればそのパスを返す。"""
    custom = tmp_path / "my.sock"
    monkeypatch.setenv("KASANE_SEARCH_SOCKET", str(custom))
    assert search_server.get_socket_path() == custom


def test_get_socket_path_default_derivation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """KASANE_SEARCH_SOCKET 未設定時は DB ファイルの隣に置く。"""
    db_path = tmp_path / "memory.db"
    monkeypatch.delenv("KASANE_SEARCH_SOCKET", raising=False)
    monkeypatch.setattr(storage, "DB_PATH", db_path)
    assert search_server.get_socket_path() == tmp_path / "kasane-search.sock"


# --- request_search (client-only) ---


def test_request_search_returns_none_when_no_socket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ソケットファイルが存在しない場合は None を返す。"""
    monkeypatch.setenv("KASANE_SEARCH_SOCKET", str(tmp_path / "nonexistent.sock"))
    result = search_server.request_search("test query")
    assert result is None


# --- server round-trip ---


def test_server_roundtrip(
    tmp_socket: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """サーバーへのリクエストが正しく往復し、期待する dict が返る。"""
    from kasane import search as search_module

    memory = _make_memory(
        id=42,
        session_id="my-session",
        chunk_text="Q: what?\nA: this",
        score=0.123,
        created_at=datetime(2025, 6, 1, 12, 0, 0),
        metadata={"source": "claude"},
    )
    monkeypatch.setattr(
        search_module,
        "hybrid_search",
        lambda query, top_k=5, use_vector=True, **kw: [memory],
    )

    search_server.start_search_server()
    time.sleep(0.05)  # サーバー起動を待つ

    results = search_server.request_search("what", top_k=3, use_vector=False)
    assert results is not None
    assert len(results) == 1
    r = results[0]
    assert r["id"] == 42
    assert r["session_id"] == "my-session"
    assert r["chunk_text"] == "Q: what?\nA: this"
    assert abs(r["score"] - 0.123) < 1e-6
    assert "2025-06-01" in r["created_at"]
    assert r["metadata"] == {"source": "claude"}


def test_server_returns_none_on_empty_results(
    tmp_socket: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """hybrid_search が空リストを返した場合は空リスト（not None）が返る。"""
    from kasane import search as search_module

    monkeypatch.setattr(
        search_module,
        "hybrid_search",
        lambda query, top_k=5, use_vector=True, **kw: [],
    )

    search_server.start_search_server()
    time.sleep(0.05)

    results = search_server.request_search("nothing")
    assert results is not None
    assert results == []


def test_server_returns_none_when_hybrid_search_raises(
    tmp_socket: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """hybrid_search が例外を送出したとき、クライアントは None を返す。"""
    from kasane import search as search_module

    def raising_search(*args: object, **kwargs: object) -> list:
        raise RuntimeError("db error")

    monkeypatch.setattr(search_module, "hybrid_search", raising_search)

    search_server.start_search_server()
    time.sleep(0.05)

    result = search_server.request_search("broken query")
    assert result is None


def test_stalled_client_does_not_block_other_requests(
    tmp_socket: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """送信しないクライアントが接続中でも別リクエストがタイムアウトせず応答する。"""
    import socket
    from kasane import search as search_module

    memory = _make_memory(id=7, chunk_text="Q: ok?\nA: yes")
    monkeypatch.setattr(
        search_module,
        "hybrid_search",
        lambda query, top_k=5, use_vector=True, **kw: [memory],
    )

    search_server.start_search_server()
    time.sleep(0.05)
    assert tmp_socket.stat().st_mode & 0o777 == 0o600

    stalled = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stalled.connect(str(tmp_socket))
    try:
        results = search_server.request_search("ok", timeout=0.3)
        assert results is not None
        assert results[0]["id"] == 7
    finally:
        stalled.close()


def test_server_passes_vector_query(tmp_socket, monkeypatch):
    """vector_query はサーバーの hybrid_search まで届く。"""
    from kasane import search as search_module

    seen = {}

    def fake(query, top_k=5, use_vector=True, **kw):
        seen.update(kw, query=query)
        return []

    monkeypatch.setattr(search_module, "hybrid_search", fake)
    search_server.start_search_server()
    time.sleep(0.05)
    assert search_server.request_search("語", vector_query="文全体") == []
    assert seen["query"] == "語" and seen["vector_query"] == "文全体"
