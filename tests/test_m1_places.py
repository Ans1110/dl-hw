"""M1 任務 5：Google Places 營業時間解析。"""
import httpx
import pytest
import respx

from travel_assistant.config import Settings
from travel_assistant.data.cache import SQLiteCache
from travel_assistant.data.http import DataSourceError
from travel_assistant.data.places import FIELD_MASK, SEARCH_URL, PlacesClient, parse_periods


def p(od, oh, om, cd, ch, cm):
    return {"open": {"day": od, "hour": oh, "minute": om}, "close": {"day": cd, "hour": ch, "minute": cm}}


def test_weekday_mapping():
    # Google day 1 = 週一 → 我們的 0；Google day 0 = 週日 → 我們的 6
    assert parse_periods([p(1, 9, 0, 1, 17, 30), p(0, 10, 0, 0, 16, 0)]) == {0: [(540, 1050)], 6: [(600, 960)]}


def test_overnight():
    # 週六 18:00 到 週日 01:00；週六 → Google day 6 → 我們的 5
    assert parse_periods([p(6, 18, 0, 0, 1, 0)]) == {5: [(1080, 1500)]}


def test_split_hours_same_day():
    h = parse_periods([p(2, 14, 0, 2, 20, 0), p(2, 11, 0, 2, 13, 0)])
    assert h == {1: [(660, 780), (840, 1200)]}               # 午休：兩段，依時間排序


def test_always_open():
    assert parse_periods([{"open": {"day": 0, "hour": 0, "minute": 0}}]) == {d: [(0, 1440)] for d in range(7)}


@respx.mock
def test_search_parses_and_sends_field_mask(fixture):
    route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=fixture("google_places_search.json")))
    c = PlacesClient(Settings(_env_file=None, google_maps_api_key="k"), SQLiteCache(":memory:"))
    places = c.search("台南 博物館")
    req = route.calls[0].request
    assert req.headers["X-Goog-FieldMask"] == FIELD_MASK and req.headers["X-Goog-Api-Key"] == "k"
    museum, night, park, temple = places
    assert 0 not in museum.hours                           # 週一休館：沒有這一天
    assert museum.hours[1] == [(540, 1020)] and museum.rating == 4.5
    assert night.hours == {3: [(1080, 1500)], 5: [(1080, 1500)], 6: [(1080, 1470)]}
    assert park.hours[2] == [(0, 1440)]
    assert temple.hours is None and temple.rating is None   # 沒有營業時間 ≠ 沒開
    c.search("台南 博物館")
    assert route.call_count == 1


def test_requires_key():
    with pytest.raises(DataSourceError):
        PlacesClient(Settings(_env_file=None), SQLiteCache(":memory:"))
