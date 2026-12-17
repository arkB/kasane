import pytest

from kasane import storage


@pytest.fixture(autouse=True)
def isolate_config(monkeypatch, tmp_path):
    monkeypatch.delenv("KASANE_DB_PATH", raising=False)
    monkeypatch.setattr(storage, "DB_CONFIG", tmp_path / "db-path")
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setenv("KASANE_SEARCH_SOCKET", str(tmp_path / "search.sock"))
    # 既存のテストは 768 次元のベクトルを書くので、新しい DB も旧方式で作る
    monkeypatch.setattr(storage, "DEFAULT_SCHEME", "legacy")
