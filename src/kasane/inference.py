"""watcher の推論だけを子プロセスに隔離し、待機中にランタイムごと解放する。"""

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import logging
import multiprocessing
import threading
import time

from .embedder import _encode_batch

logger = logging.getLogger(__name__)


class IdleWorker:
    """同時に1バッチだけ実行し、処理中のモデルは解放しない。"""

    def __init__(self, idle_seconds: int):
        self.idle_seconds = idle_seconds
        self._pool = None
        self._lock = threading.Lock()
        self._deadline = 0.0
        self._warming = None

    def run(
        self, batch: list[str], *, query: bool, model: str | None = None
    ) -> list[list[float]]:
        """バッチをベクトル化する。

        検索クエリはモデルの読み込みを待たない。ワーカーが停止中または起動中なら
        裏で読み込みを始めて RuntimeError を送出し、呼び出し元を全文検索に戻す。
        """
        # Allow a brief deadline check by the expiry thread to finish.
        if not self._lock.acquire(timeout=0.01 if query else -1):
            raise RuntimeError("Embedding worker busy")
        try:
            if self._pool is None:
                self._start_pool()
                if query:
                    self._warm_in_background(model)
                    raise RuntimeError("Embedding worker warming up")
            if query and self._warming is not None and not self._warming.done():
                raise RuntimeError("Embedding worker warming up")
            try:
                return self._submit(batch, model).result()
            except BrokenProcessPool:
                self._pool.shutdown(wait=False)
                self._pool = None
                self._warming = None
                raise
        finally:
            self._touch()
            self._lock.release()

    def _start_pool(self) -> None:
        # Never fork a multithreaded watcher or inherit its SQLite connections.
        self._pool = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        )
        self._warming = None
        threading.Thread(target=self._expire, args=(self._pool,), daemon=True).start()

    def _submit(self, batch: list[str], model: str | None):
        # model を省略したときは子プロセスが DB の方式からモデルを選ぶ
        if model is None:
            return self._pool.submit(_encode_batch, batch)
        return self._pool.submit(_encode_batch, batch, model)

    def _warm_in_background(self, model: str | None = None) -> None:
        self._warming = self._submit(["query: warmup"], model)
        # Count the idle period from when the model is ready, not from the request.
        self._warming.add_done_callback(lambda _future: self._touch())

    def _touch(self) -> None:
        self._deadline = time.monotonic() + self.idle_seconds

    def _expire(self, pool: ProcessPoolExecutor) -> None:
        while True:
            with self._lock:
                if self._pool is not pool:
                    return
                remaining = self._deadline - time.monotonic()
                if self._warming is not None and not self._warming.done():
                    # Never release a worker that is still loading the model.
                    remaining = max(remaining, 0.1)
                elif remaining <= 0:
                    self._pool = None
                    break
            time.sleep(remaining)
        pool.shutdown()
        logger.info("Released idle embedding worker")
