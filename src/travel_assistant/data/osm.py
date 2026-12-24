"""OpenStreetMap：Nominatim 地理編碼、OSRM 行車時間。都不需要金鑰，但有使用規範。"""
import threading
import time
from typing import Callable

import httpx

from travel_assistant.data.cache import TTL, SQLiteCache, make_key
from travel_assistant.data.http import request_json

NOMINATIM = "https://nominatim.openstreetmap.org/search"
OSRM = "https://router.project-osrm.org"


class RateLimiter:
    """保證兩次呼叫之間至少間隔 min_interval 秒（Nominatim 公開服務規定每秒最多 1 次）。執行緒安全。"""

    def __init__(self, min_interval: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.min_interval, self.clock, self.sleep = min_interval, clock, sleep
        self._last = float("-inf")
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            gap = self.clock() - self._last
            if gap < self.min_interval:
                self.sleep(self.min_interval - gap)
            self._last = self.clock()


class OSMClient:
    def __init__(self, cache: SQLiteCache, user_agent: str, client: httpx.Client | None = None,
                 limiter: RateLimiter | None = None):
        self.cache = cache
        self.client = client or httpx.Client(timeout=15, headers={"User-Agent": user_agent})
        self.limiter = limiter or RateLimiter(1.0)

    def geocode(self, query: str) -> tuple[float, float] | None:
        """地名 → (lat, lon)，限定台灣。找不到回傳 None。結果會快取（命中快取時不受速率限制）。"""
        def fetch():
            self.limiter.wait()
            rows = request_json(self.client, "GET", NOMINATIM, params={
                "q": query, "format": "jsonv2", "limit": 1, "countrycodes": "tw", "accept-language": "zh-TW"})
            return [float(rows[0]["lat"]), float(rows[0]["lon"])] if rows else []
        hit = self.cache.get_or_fetch(make_key("geocode", q=query), TTL["geocode"], fetch)
        return tuple(hit) if hit else None

    def drive(self, a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        """兩點間開車的 (分鐘, 公里)。OSRM 的座標順序是「經度,緯度」，和一般習慣相反。"""
        coords = f"{a[1]},{a[0]};{b[1]},{b[0]}"
        def fetch():
            data = request_json(self.client, "GET", f"{OSRM}/route/v1/driving/{coords}", params={"overview": "false"})
            route = data["routes"][0]
            return [route["duration"] / 60, route["distance"] / 1000]
        minutes, km = self.cache.get_or_fetch(make_key("route", coords=coords), TTL["route"], fetch)
        return minutes, km
