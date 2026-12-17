"""ウォームサーチサーバー。

watcher は検索と取り込みで推論用プロセスを共有し、待機中に解放する。

プロトコル（1 コネクション 1 リクエスト）:
  - クライアント → サーバー: JSON 1 行 + "\\n"
      {"query": str, "top_k": int, "use_vector": bool}
  - サーバー → クライアント: JSON 1 行 + "\\n"
      成功: {"ok": true, "results": [...]}
      失敗: {"ok": false, "error": str}

result の各要素:
  {"id": int, "session_id": str, "chunk_text": str, "score": float,
   "created_at": str (ISO format), "metadata": dict}
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import socket
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

SOCKET_ENV_VAR = "KASANE_SEARCH_SOCKET"


def get_socket_path() -> Path:
    """ソケットファイルのパスを返す。

    KASANE_SEARCH_SOCKET が設定されていればその値を使い、
    未設定時は DB ファイルと同じディレクトリの kasane-search.sock を使う。
    """
    override = os.environ.get(SOCKET_ENV_VAR)
    if override:
        return Path(override)
    from .storage import _resolve_db_path

    db = _resolve_db_path().resolve()
    name = "kasane-search.sock" if db.name == "memory.db" else f"{db.name}.sock"
    return db.parent / name


def _handle_connection(conn: socket.socket) -> None:
    """1 接続ぶんのリクエストを処理する。例外はすべてこの関数内で握りつぶす。"""
    from . import search

    with conn:
        conn.settimeout(1.0)
        try:
            data = b""
            while b"\n" not in data:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
                if len(data) > 65536:
                    raise ValueError("Request too large")
            if not data:
                return
            line = data.split(b"\n", 1)[0]
            request = json.loads(line.decode("utf-8"))
            if not isinstance(request, dict):
                raise ValueError("Invalid search request")
            query = str(request["query"])
            top_k = int(request.get("top_k", 5))
            use_vector = bool(request.get("use_vector", True))
            filters = request.get("filters") or {}
            if not isinstance(filters, dict):
                raise ValueError("Invalid search filters")
            if not 1 <= top_k <= 100 or set(filters) - {"source", "since", "project"}:
                raise ValueError("Invalid search options")
            vector_query = request.get("vector_query")
            if vector_query is not None and not isinstance(vector_query, str):
                raise ValueError("Invalid vector query")
            results = search.hybrid_search(
                query,
                top_k=top_k,
                use_vector=use_vector,
                vector_query=vector_query,
                **filters,
            )
            result_dicts = [
                {
                    "id": r.id,
                    "session_id": r.session_id,
                    "chunk_text": r.chunk_text,
                    "score": r.score,
                    "created_at": r.created_at.isoformat(),
                    "metadata": r.metadata,
                }
                for r in results
            ]
            response = json.dumps({"ok": True, "results": result_dicts})
            logger.debug("Search results: %d", len(results))
            conn.sendall(response.encode("utf-8") + b"\n")
        except (BrokenPipeError, ConnectionResetError):
            # The client may already have returned FTS results during startup.
            return
        except Exception as e:
            logger.warning(f"search server handler error: {e}")
            try:
                error_response = json.dumps({"ok": False, "error": str(e)})
                conn.sendall(error_response.encode("utf-8") + b"\n")
            except Exception:
                pass


def _serve(sock: socket.socket) -> None:
    """accept ループ。ソケットがクローズされるまで接続を受け付ける。"""
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="kasane-search") as pool:
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                break
            try:
                pool.submit(_handle_connection, conn)
            except Exception as e:
                conn.close()
                logger.warning(f"search server accept loop error: {e}")


def start_search_server() -> threading.Thread:
    """ウォームサーチサーバーをデーモンスレッドで起動する。

    応答しない古いソケットだけを再作成する。
    ソケットのパーミッションは 0o600 に設定する。
    """
    socket_path = get_socket_path()
    if socket_path.exists():
        if not socket_path.is_socket():
            raise FileExistsError(socket_path)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.2)
            try:
                probe.connect(str(socket_path))
            except OSError:
                # Refused, timed out or vanished: no live server owns the path.
                socket_path.unlink(missing_ok=True)
            else:
                raise RuntimeError(f"Search server already active at {socket_path}")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    bound = False
    try:
        old_umask = os.umask(0o077)
        try:
            sock.bind(str(socket_path))
            bound = True
        finally:
            os.umask(old_umask)
        os.chmod(str(socket_path), 0o600)
        sock.listen(10)
    except Exception:
        sock.close()
        if bound:
            socket_path.unlink(missing_ok=True)
        raise
    thread = threading.Thread(target=_serve, args=(sock,), daemon=True)
    thread.start()
    logger.info(f"Search server listening on {socket_path}")
    return thread


def request_search(
    query: str,
    top_k: int = 5,
    use_vector: bool = True,
    timeout: float | None = None,
    filters: dict | None = None,
    vector_query: str | None = None,
) -> list[dict] | None:
    """ウォームサーチサーバーに検索を委譲する。

    ソケットが存在しない、接続失敗、タイムアウト、レスポンス不正、
    サーバー側エラーのいずれの場合も None を返す（例外を送出しない）。
    None が返った場合は呼び出し元がインプロセス検索にフォールバックする。
    """
    try:
        socket_path = get_socket_path()
        if not socket_path.exists():
            return None
        if timeout is None:
            timeout = float(os.environ.get("KASANE_VECTOR_TIMEOUT", "0.7"))
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        deadline = time.monotonic() + timeout
        try:
            sock.settimeout(timeout)
            sock.connect(str(socket_path))
            request = json.dumps(
                {
                    "query": query,
                    "top_k": top_k,
                    "use_vector": use_vector,
                    "filters": filters or {},
                    "vector_query": vector_query,
                }
            )
            sock.sendall(request.encode("utf-8") + b"\n")
            data = b""
            while b"\n" not in data:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                sock.settimeout(remaining)
                chunk = sock.recv(65536)
                if not chunk:
                    break
                data += chunk
        finally:
            sock.close()
        if not data:
            return None
        line = data.split(b"\n", 1)[0]
        response = json.loads(line.decode("utf-8"))
        if not response.get("ok"):
            return None
        return list(response["results"])
    except Exception:
        return None
