import json
import sys
from typing import Any

from kasane import maintenance
from kasane import search
from kasane import storage


SERVER_INFO = {"name": "kasane", "version": "0.1.0"}
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

SEARCH_TOOL = {
    "name": "search_memories",
    "description": "Search saved kasane memories and return the most relevant past conversation chunks.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query in Japanese or English.",
            },
            "source": {"type": "string", "enum": ["claude", "codex", "opencode", "agy"]},
            "project": {"type": "string"},
            "since": {"type": "string", "description": "ISO date or e.g. 90d"},
            "use_vector": {
                "type": "boolean",
                "default": False,
                "description": "Try hybrid search via the watcher.",
            },
            "top_k": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "default": 5,
                "description": "Maximum number of memories to return.",
            },
        },
        "required": ["query"],
    },
}

CONTEXT_TOOL = {
    "name": "get_memory_context",
    "description": "Read neighboring conversation chunks before and after a memory id returned by search_memories.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "id": {
                "type": "integer",
                "minimum": 1,
                "description": "Memory chunk id returned by search_memories.",
            },
            "before": {
                "type": "integer",
                "minimum": 0,
                "maximum": 20,
                "default": 2,
                "description": "Number of preceding chunks to include.",
            },
            "after": {
                "type": "integer",
                "minimum": 0,
                "maximum": 20,
                "default": 2,
                "description": "Number of following chunks to include.",
            },
        },
        "required": ["id"],
    },
}

STATS_TOOL = {
    "name": "memory_stats",
    "description": "Show kasane database statistics.",
    "inputSchema": {"type": "object", "properties": {}},
}


def _read_message() -> dict[str, Any] | None:
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if not line.strip():
            continue
        message = json.loads(line)
        if not isinstance(message, dict):
            raise TypeError("Expected a JSON-RPC object")
        return message


def _write_message(message: dict[str, Any]) -> None:
    sys.stdout.buffer.write(
        json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n"
    )
    sys.stdout.buffer.flush()


def _error_response(message_id: Any, code: int, text: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": message_id,
        "error": {"code": code, "message": text},
    }


def _format_search_results(
    query: str, top_k: int, use_vector: bool = False, **filters
) -> str:
    return search.format_results(
        query, search.lookup(query, top_k, use_vector=use_vector, **filters)
    )


def _format_context(memory_id: int, before: int = 2, after: int = 2) -> str:
    storage.ensure_readable()
    rows = maintenance.context(memory_id, before, after)
    return "\n---\n".join(f"[{row.id}] {row.chunk_text}" for row in rows)


def _format_stats() -> str:
    storage.ensure_readable()
    return storage.format_stats(storage.get_stats())


def _handle_initialize(message_id: Any, params: dict[str, Any]) -> dict[str, Any]:
    protocol_version = params.get("protocolVersion")
    if protocol_version not in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"):
        protocol_version = DEFAULT_PROTOCOL_VERSION
    return {
        "jsonrpc": "2.0",
        "id": message_id,
        "result": {
            "protocolVersion": protocol_version,
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        },
    }


def _handle_tools_call(message_id: Any, params: dict[str, Any]) -> dict[str, Any]:
    name = params.get("name")
    arguments = params.get("arguments")
    if arguments is None:
        arguments = {}
    elif not isinstance(arguments, dict):
        return _error_response(message_id, -32602, "arguments must be an object")
    if name == "search_memories":
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return _error_response(
                message_id, -32602, "query must be a non-empty string"
            )
        top_k = arguments.get("top_k", 5)
        if type(top_k) is not int or not 1 <= top_k <= 20:
            return _error_response(
                message_id, -32602, "top_k must be an integer between 1 and 20"
            )
        use_vector = arguments.get("use_vector", False)
        if not isinstance(use_vector, bool):
            return _error_response(message_id, -32602, "use_vector must be boolean")
        filters = {
            k: arguments[k]
            for k in ("source", "project", "since")
            if arguments.get(k) is not None
        }
        if any(not isinstance(v, str) for v in filters.values()):
            return _error_response(message_id, -32602, "Expected string filters")
        if "source" in filters and filters["source"] not in (
            "claude",
            "codex",
            "opencode",
            "agy",
        ):
            return _error_response(message_id, -32602, "Invalid source")
        text = _format_search_results(query.strip(), top_k, use_vector, **filters)
    elif name == "get_memory_context":
        memory_id = arguments.get("id")
        if type(memory_id) is not int or memory_id < 1:
            return _error_response(message_id, -32602, "id must be a positive integer")
        before = arguments.get("before")
        after = arguments.get("after")
        if before is None:
            before = 2
        if after is None:
            after = 2
        if type(before) is not int or not 0 <= before <= 20:
            return _error_response(
                message_id, -32602, "before must be an integer between 0 and 20"
            )
        if type(after) is not int or not 0 <= after <= 20:
            return _error_response(
                message_id, -32602, "after must be an integer between 0 and 20"
            )
        text = _format_context(memory_id, before, after)
    elif name == "memory_stats":
        text = _format_stats()
    else:
        return _error_response(message_id, -32601, f"Unknown tool: {name}")

    return {
        "jsonrpc": "2.0",
        "id": message_id,
        "result": {"content": [{"type": "text", "text": text}], "isError": False},
    }


def _handle_request(message: dict[str, Any]) -> dict[str, Any] | None:
    message_id = message.get("id")
    method = message.get("method")
    params = message.get("params", {})

    if method == "initialize":
        return _handle_initialize(message_id, params)
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": message_id, "result": {}}
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": message_id,
            "result": {"tools": [SEARCH_TOOL, CONTEXT_TOOL, STATS_TOOL]},
        }
    if method == "tools/call":
        try:
            return _handle_tools_call(message_id, params)
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": message_id,
                "result": {
                    "content": [{"type": "text", "text": f"kasane error: {exc}"}],
                    "isError": True,
                },
            }
    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": message_id, "result": {"resources": []}}

    return _error_response(message_id, -32601, f"Method not found: {method}")


def main() -> None:
    while True:
        try:
            message = _read_message()
        except ValueError:
            _write_message(_error_response(None, -32700, "Parse error"))
            continue
        except TypeError:
            _write_message(_error_response(None, -32600, "Invalid request"))
            continue
        if message is None:
            break
        if message.get("jsonrpc") != "2.0" or not isinstance(
            message.get("method"), str
        ):
            _write_message(
                _error_response(message.get("id"), -32600, "Invalid request")
            )
            continue
        if "id" not in message:
            continue
        try:
            response = _handle_request(message)
        except (AttributeError, TypeError, ValueError):
            response = _error_response(message["id"], -32602, "Invalid params")
        if response is not None:
            _write_message(response)


if __name__ == "__main__":
    main()
