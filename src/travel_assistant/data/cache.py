"""SQLite 快取：外部 API 的回應存在本機，開發時不重複呼叫（省錢、省配額、離線也能跑）。"""
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable

DAY = 86400
TTL = {                     # 不同資料變動速度不同，存活時間也不同
    "timetable": 1 * DAY,   # 時刻表：每天可能調整
    "fare": 30 * DAY,       # 票價：很少變
    "geocode": 90 * DAY,    # 地址 → 座標：幾乎不變
    "route": 30 * DAY,      # 路線時間
    "places": 7 * DAY,      # 營業時間、評分
}


def make_key(namespace: str, **params) -> str:
    """同樣的參數一定得到同樣的 key；參數順序不影響。"""
    raw = json.dumps(params, sort_keys=True, ensure_ascii=False)
    return f"{namespace}:{hashlib.sha256(raw.encode()).hexdigest()[:16]}"


class SQLiteCache:
    def __init__(self, path: str | Path = "data/cache/cache.sqlite", clock: Callable[[], float] = time.time):
        self.clock = clock
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.RLock()                 # 同一個連線會被多個執行緒用（平行查 Google Places）
        self.conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT, expires REAL)")

    def get(self, key: str) -> Any | None:
        """回傳快取的值；不存在或已過期回傳 None（過期的列順便刪掉）。"""
        with self._lock:
            row = self.conn.execute("SELECT value, expires FROM cache WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            if row[1] <= self.clock():
                with self.conn:
                    self.conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                return None
        return json.loads(row[0])

    def set(self, key: str, value: Any, ttl: float) -> None:
        with self._lock, self.conn:
            self.conn.execute("INSERT OR REPLACE INTO cache (key, value, expires) VALUES (?, ?, ?)",
                              (key, json.dumps(value, ensure_ascii=False), self.clock() + ttl))

    def get_or_fetch(self, key: str, ttl: float, fetch: Callable[[], Any]) -> Any:
        """有快取就用快取，沒有才呼叫 fetch()，並把結果存起來。fetch 丟出例外時不寫入快取。"""
        hit = self.get(key)
        if hit is not None:
            return hit
        value = fetch()
        self.set(key, value, ttl)
        return value
