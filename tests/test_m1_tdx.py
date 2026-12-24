"""M1 任務 3：TDX 用戶端（token 快取、時刻表與票價解析）。"""
from datetime import date

import httpx
import pytest
import respx

from travel_assistant.config import Settings
from travel_assistant.data.cache import SQLiteCache
from travel_assistant.data.http import DataSourceError
from travel_assistant.data.tdx import BASE, TOKEN_URL, TDXClient, duration, parse_thsr_timetable, \
    parse_tra_timetable, standard_fare

KEYS = dict(tdx_client_id="id", tdx_client_secret="secret")


def test_duration_overnight():
    assert duration("09:21", "11:05") == 104
    assert duration("22:50", "01:58") == 188


def test_parse_thsr(fixture):
    trains = parse_thsr_timetable(fixture("tdx_thsr_od.json"))
    assert [t.train_no for t in trains] == ["0609", "0803", "0117"]        # 依出發時間排序
    t = trains[0]
    assert (t.mode, t.origin, t.destination, t.depart, t.arrive, t.duration_min) == \
        ("高鐵", "台北", "台南", "08:46", "10:31", 105)


def test_parse_tra_skips_suspended(fixture):
    trains = parse_tra_timetable(fixture("tdx_tra_od.json"))
    assert [t.train_no for t in trains] == ["272", "408", "4128"]          # 418 停駛
    assert trains[0].train_type == "自強(3000)" and trains[-1].duration_min == 188


def test_standard_fare(fixture):
    assert standard_fare(fixture("tdx_thsr_fare.json")[0]["Fares"]) == 1350   # 不是商務、孩童、自由座
    assert standard_fare([]) is None


def test_requires_keys():
    with pytest.raises(DataSourceError):
        TDXClient(Settings(_env_file=None), SQLiteCache(":memory:"))


@respx.mock
def test_token_is_cached_until_expiry(fixture):
    now = [0.0]
    token = respx.post(TOKEN_URL).mock(return_value=httpx.Response(200, json={"access_token": "T1", "expires_in": 3600}))
    api = respx.get(url__startswith=BASE).mock(return_value=httpx.Response(200, json=fixture("tdx_thsr_od.json")))
    c = TDXClient(Settings(_env_file=None, **KEYS), SQLiteCache(":memory:"), clock=lambda: now[0])
    c.thsr_timetable("1000", "1060", date(2026, 12, 5))
    c.thsr_timetable("1000", "1070", date(2026, 12, 5))
    assert token.call_count == 1 and api.call_count == 2
    assert api.calls[0].request.headers["authorization"] == "Bearer T1"
    assert token.calls[0].request.content.decode().count("grant_type=client_credentials") == 1
    now[0] = 3600 - 30                                     # 到期前 60 秒內：重新取得
    c.thsr_timetable("1000", "1040", date(2026, 12, 5))
    assert token.call_count == 2


@respx.mock
def test_results_are_cached(fixture):
    respx.post(TOKEN_URL).mock(return_value=httpx.Response(200, json={"access_token": "T", "expires_in": 3600}))
    api = respx.get(url__startswith=BASE).mock(return_value=httpx.Response(200, json=fixture("tdx_thsr_fare.json")))
    c = TDXClient(Settings(_env_file=None, **KEYS), SQLiteCache(":memory:"))
    assert c.thsr_fare("1000", "1060") == 1350
    assert c.thsr_fare("1000", "1060") == 1350
    assert api.call_count == 1
    assert "/v2/Rail/THSR/ODFare/1000/to/1060" in str(api.calls[0].request.url)


@respx.mock
def test_tra_fares_by_train_type(fixture):
    respx.post(TOKEN_URL).mock(return_value=httpx.Response(200, json={"access_token": "T", "expires_in": 3600}))
    respx.get(url__startswith=BASE).mock(return_value=httpx.Response(200, json=fixture("tdx_tra_fare.json")))
    c = TDXClient(Settings(_env_file=None, **KEYS), SQLiteCache(":memory:"))
    assert c.tra_fares("1000", "7000") == {"3": 440, "6": 283}


@pytest.mark.network
def test_real_tdx_stations():
    """需要 .env 裡的 TDX 金鑰：驗證 cities.py 的高鐵車站代碼。"""
    from travel_assistant.cities import THSR_STATIONS
    s = Settings()
    if "TDX_CLIENT_ID / TDX_CLIENT_SECRET" in s.missing_keys():
        pytest.skip("沒有 TDX 金鑰")
    real = TDXClient(s, SQLiteCache(":memory:")).thsr_stations()
    for sid, name in THSR_STATIONS.values():
        assert real[name] == sid, (name, real.get(name))
