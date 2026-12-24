"""M1 任務 2：SQLiteCache。用可控制的假時鐘測試過期。"""
from travel_assistant.data.cache import SQLiteCache, make_key


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_set_get_roundtrip_unicode():
    c = SQLiteCache(":memory:")
    c.set("k", {"站": "台南", "n": [1, 2]}, ttl=60)
    assert c.get("k") == {"站": "台南", "n": [1, 2]}
    assert c.get("missing") is None


def test_expiry():
    clock = Clock()
    c = SQLiteCache(":memory:", clock=clock)
    c.set("k", 1, ttl=60)
    clock.t += 59
    assert c.get("k") == 1
    clock.t += 2
    assert c.get("k") is None


def test_persists_on_disk(tmp_path):
    p = tmp_path / "sub" / "c.sqlite"                      # 資料夾不存在時要自動建立
    SQLiteCache(p).set("k", [1], ttl=60)
    assert SQLiteCache(p).get("k") == [1]


def test_get_or_fetch_calls_once():
    c, calls = SQLiteCache(":memory:"), []
    fetch = lambda: calls.append(1) or {"v": 1}
    assert c.get_or_fetch("k", 60, fetch) == {"v": 1}
    assert c.get_or_fetch("k", 60, fetch) == {"v": 1}
    assert len(calls) == 1


def test_get_or_fetch_does_not_cache_errors():
    c = SQLiteCache(":memory:")
    def boom():
        raise RuntimeError("API down")
    try:
        c.get_or_fetch("k", 60, boom)
    except RuntimeError:
        pass
    assert c.get("k") is None


def test_make_key_ignores_param_order():
    assert make_key("tt", o="1000", d="1060") == make_key("tt", d="1060", o="1000")
    assert make_key("tt", o="1000", d="1060") != make_key("tt", o="1060", d="1000")
