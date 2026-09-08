"""Benchmark kasane search latency.

Usage:
    uv run python scripts/benchmark_search.py --query "Tailscale 設定" --top-k 3
    uv run python scripts/benchmark_search.py --query "Tailscale 設定" --top-k 3 --runs 1
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import time


def _run_cli_search(query: str, top_k: int, no_vector: bool) -> None:
    command = [
        "uv",
        "run",
        "kasane",
        "search",
        "--query",
        query,
        "--top-k",
        str(top_k),
    ]
    if no_vector:
        command.append("--no-vector")
    subprocess.run(command, check=True, capture_output=True, text=True)


def _run_in_process_search(query: str, top_k: int, use_vector: bool) -> int:
    from kasane import search, storage

    storage.init_db()
    return len(search.hybrid_search(query, top_k=top_k, use_vector=use_vector))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark kasane search latency")
    parser.add_argument("--query", required=True, help="Search query to benchmark")
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of search results to request (default: 3)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of runs per benchmark target (default: 3)",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    cases = [
        ("cli search", lambda: _run_cli_search(args.query, args.top_k, False)),
        ("cli search --no-vector", lambda: _run_cli_search(args.query, args.top_k, True)),
        ("in-process hybrid_search", lambda: _run_in_process_search(args.query, args.top_k, True)),
        ("in-process hybrid_search use_vector=False", lambda: _run_in_process_search(args.query, args.top_k, False)),
    ]

    print(f"query={args.query!r} top_k={args.top_k}")
    for name, call in cases:
        seconds = []
        for _ in range(args.runs):
            started = time.perf_counter()
            call()
            seconds.append(time.perf_counter() - started)
        print(
            f"{name}: runs={args.runs} avg={statistics.fmean(seconds):.4f}s "
            f"min={min(seconds):.4f}s max={max(seconds):.4f}s"
        )


if __name__ == "__main__":
    main()
