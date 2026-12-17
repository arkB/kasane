import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from kasane import embedder, inference


def test_watcher_loads_only_on_demand(monkeypatch):
    monkeypatch.setattr(embedder, "_worker", None)
    monkeypatch.setattr(embedder, "get_model", lambda: pytest.fail("unexpected load"))
    monkeypatch.delenv("KASANE_MODEL_IDLE_SECONDS", raising=False)
    embedder.configure_watcher()
    assert embedder._worker.idle_seconds == 120
    assert embedder._worker._pool is None


def test_resident_mode(monkeypatch):
    calls = []
    monkeypatch.setattr(embedder, "get_model", lambda: calls.append("preload"))
    monkeypatch.setenv("KASANE_MODEL_IDLE_SECONDS", "0")
    embedder.configure_watcher()
    assert calls == ["preload"]


def test_idle_worker_releases_and_restarts(monkeypatch):
    # Exercise the real spawned process without downloading model weights.
    monkeypatch.setattr(inference, "_encode_batch", sorted)
    worker = inference.IdleWorker(0.2)
    assert worker.run(["b", "a"], query=False) == ["a", "b"]
    first = worker._pool
    assert worker.run(["c"], query=True) == ["c"]
    assert worker._pool is first
    deadline = time.monotonic() + 4
    while worker._pool is not None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert worker._pool is None
    with pytest.raises(RuntimeError, match="warming up"):
        worker.run(["d"], query=True)
    assert worker._pool is not first
    assert worker._warming.result(timeout=30) == ["query: warmup"]
    assert worker.run(["d"], query=True) == ["d"]


def test_cold_query_returns_immediately_and_warms(monkeypatch):
    release = Event()

    def slow(batch):
        assert release.wait(5)
        return batch

    monkeypatch.setattr(inference, "_encode_batch", slow)
    monkeypatch.setattr(
        inference, "ProcessPoolExecutor", lambda **kw: ThreadPoolExecutor(1)
    )
    worker = inference.IdleWorker(0.01)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="warming up"):
        worker.run(["q"], query=True)
    assert time.monotonic() - started < 0.5
    time.sleep(0.1)
    # Still loading: not released, and later queries do not wait for it.
    assert worker._pool is not None
    with pytest.raises(RuntimeError, match="warming up"):
        worker.run(["q"], query=True)
    release.set()
    worker._warming.result(timeout=2)
    assert worker.run(["q"], query=True) == ["q"]


def test_invalid_idle_seconds_falls_back_to_default(monkeypatch):
    monkeypatch.setattr(embedder, "_worker", None)
    monkeypatch.setenv("KASANE_MODEL_IDLE_SECONDS", "abc")
    embedder.configure_watcher()
    assert embedder._worker.idle_seconds == 120


def test_busy_worker_never_expires_mid_batch(monkeypatch):
    entered = Event()
    release = Event()

    def slow(batch):
        entered.set()
        assert release.wait(5)
        return batch

    monkeypatch.setattr(inference, "_encode_batch", slow)
    monkeypatch.setattr(
        inference, "ProcessPoolExecutor", lambda **kw: ThreadPoolExecutor(1)
    )
    worker = inference.IdleWorker(0.05)
    with ThreadPoolExecutor(1) as caller:
        pending = caller.submit(worker.run, ["batch"], query=False)
        assert entered.wait(2)
        try:
            time.sleep(0.1)
            assert worker._pool is not None
            with pytest.raises(RuntimeError, match="busy"):
                worker.run(["query"], query=True)
        finally:
            release.set()
        assert pending.result() == ["batch"]


def test_large_chunks_run_alone_in_order(monkeypatch):
    batches = []

    def fake(batch):
        batches.append(batch)
        return [[len(t)] for t in batch]

    monkeypatch.setattr(embedder, "_encode_batch", lambda batch, model=None: fake(batch))
    monkeypatch.setattr("kasane.storage.embedding_scheme", lambda: "legacy")
    monkeypatch.setenv("KASANE_BATCH_SIZE", "4")
    data = ["a", "b", "x" * 1800, "c"]
    assert embedder.encode(data) == [[len(t) + 9] for t in data]
    assert [len(b) for b in batches] == [2, 1, 1]
    assert embedder.encode("abc", prefix="query") == [10]


def test_model_and_prefix_follow_database_scheme(monkeypatch):
    """モデルと prefix は DB に記録された方式に従う。"""
    seen = []
    monkeypatch.setattr(
        embedder, "_encode_batch",
        lambda batch, model=None: seen.extend((model, t) for t in batch) or [[0]] * len(batch),
    )
    monkeypatch.setattr("kasane.storage.embedding_scheme", lambda: "ruri-v3-130m")
    embedder.encode("設定", prefix="query")
    embedder.encode(["本文"])
    embedder.encode("設定", prefix="query", scheme="legacy")
    assert seen == [
        ("cl-nagoya/ruri-v3-130m", "検索クエリ: 設定"),
        ("cl-nagoya/ruri-v3-130m", "検索文書: 本文"),
        ("cl-nagoya/ruri-v3-310m", "query: 設定"),
    ]
