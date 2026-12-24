"""M1 任務 4：Nominatim 速率限制與 OSRM。"""
import httpx
import pytest
import respx

from travel_assistant.data.cache import SQLiteCache
from travel_assistant.data.osm import NOMINATIM, OSRM, OSMClient, RateLimiter


class FakeTime:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.slept.append(round(s, 3))
        self.t += s


def test_rate_limiter_spaces_calls():
    ft = FakeTime()
    rl = RateLimiter(1.0, clock=ft.clock, sleep=ft.sleep)
    rl.wait()                      # 第一次不用等
    ft.t += 0.3
    rl.wait()                      # 距離上次 0.3 秒 → 再等 0.7
    ft.t += 5
    rl.wait()                      # 已經超過 1 秒 → 不用等
    assert ft.slept == [0.7]


def osm(ft=None):
    ft = ft or FakeTime()
    return OSMClient(SQLiteCache(":memory:"), "test-agent", limiter=RateLimiter(1.0, ft.clock, ft.sleep)), ft


@respx.mock
def test_geocode_parses_and_caches(fixture):
    route = respx.get(NOMINATIM).mock(return_value=httpx.Response(200, json=fixture("nominatim_chihkan.json")))
    c, ft = osm()
    lat, lon = c.geocode("赤崁樓")
    assert abs(lat - 22.9973) < 1e-3 and abs(lon - 120.2027) < 1e-3
    assert c.geocode("赤崁樓") == (lat, lon)
    assert route.call_count == 1 and ft.slept == []       # 第二次命中快取，不打 API 也不用等
    q = route.calls[0].request.url.params
    assert q["countrycodes"] == "tw" and q["format"] == "jsonv2"


@respx.mock
def test_geocode_not_found():
    respx.get(NOMINATIM).mock(return_value=httpx.Response(200, json=[]))
    assert osm()[0].geocode("不存在的地方xyz") is None


@respx.mock
def test_user_agent_is_sent(fixture):
    route = respx.get(NOMINATIM).mock(return_value=httpx.Response(200, json=fixture("nominatim_chihkan.json")))
    osm()[0].geocode("赤崁樓")
    assert route.calls[0].request.headers["user-agent"] == "test-agent"


@respx.mock
def test_osrm_lon_lat_order(fixture):
    route = respx.get(url__startswith=OSRM).mock(return_value=httpx.Response(200, json=fixture("osrm_101_palace.json")))
    minutes, km = osm()[0].drive((25.0340, 121.5645), (25.1024, 121.5485))     # (lat, lon)
    assert "121.5645,25.034;121.5485,25.1024" in str(route.calls[0].request.url)
    assert round(minutes, 1) == 14.1 and round(km, 1) == 10.0


@pytest.mark.network
def test_real_nominatim():
    from travel_assistant.config import Settings
    c = OSMClient(SQLiteCache(":memory:"), Settings().nominatim_user_agent)
    lat, lon = c.geocode("安平古堡")
    assert 22.9 < lat < 23.1 and 120.1 < lon < 120.3
