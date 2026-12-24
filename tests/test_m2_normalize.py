"""M2 任務 1：槽位正規化。今天固定為 2026-11-13（星期五），結果才可重現。"""
from datetime import date

import pytest

from travel_assistant.nlu.normalize import cn_to_int, normalize_slots, parse_budget, parse_date, parse_days, \
    parse_people

TODAY = date(2026, 11, 13)          # 星期五


@pytest.mark.parametrize("s,n", [("十二", 12), ("二十五", 25), ("三百", 300), ("一百零五", 105), ("兩千五", 2500),
                                 ("一萬五", 15000), ("一萬兩千", 12000), ("1萬2", 12000), ("5000", 5000), ("十", 10)])
def test_cn_to_int(s, n):
    assert cn_to_int(s) == n


def test_cn_to_int_rejects_text():
    assert cn_to_int("便宜") is None


@pytest.mark.parametrize("s,n", [("三天兩夜", 3), ("兩天一夜", 2), ("一日遊", 1), ("半天", 1), ("一週", 7),
                                 ("五天四夜", 5), ("兩夜", 3)])
def test_days(s, n):
    assert parse_days(s) == n


@pytest.mark.parametrize("s,n", [("兩個人", 2), ("一家四口", 4), ("我們四個", 4), ("兩大一小", 3), ("一個人", 1),
                                 ("我跟我女友", 2), ("爸媽和我", 3), ("3人", 3)])
def test_people(s, n):
    assert parse_people(s) == n


@pytest.mark.parametrize("s,n", [("一萬", 10000), ("一萬五", 15000), ("3000元", 3000), ("八千塊", 8000),
                                 ("兩萬以內", 20000), ("預算兩萬五", 25000)])
def test_budget(s, n):
    assert parse_budget(s) == n


@pytest.mark.parametrize("s,d", [("明天", "2026-11-14"), ("後天", "2026-11-15"), ("今天下午", "2026-11-13"),
                                 ("這週六", "2026-11-14"), ("週五", "2026-11-13"), ("下週六", "2026-11-21"),
                                 ("下禮拜天", "2026-11-22"), ("下週三早上", "2026-11-18"), ("這個週末", "2026-11-14"),
                                 ("12月5日", "2026-12-05"), ("十二月二十號", "2026-12-20"), ("1/10", "2027-01-10"),
                                 ("11月1日", "2027-11-01")])
def test_dates(s, d):
    assert str(parse_date(s, TODAY)) == d


@pytest.mark.parametrize("s", ["下個月", "過年", "連假", "找時間"])
def test_vague_dates_are_none(s):
    assert parse_date(s, TODAY) is None              # 說不準就不要猜，交給對話追問


def test_normalize_slots():
    s = normalize_slots({"TO": ["府城"], "FROM": ["臺北"], "DATE": ["下週六"], "DUR": ["三天兩夜"],
                         "PEOPLE": ["兩大一小"], "BUDGET": ["一萬五"], "TRANS": ["自強號"], "PREF": ["美食", "古蹟"]},
                        TODAY)
    assert (s.destination, s.origin, str(s.start_date), s.days, s.people, s.budget, s.transport) == \
        ("台南", "台北", "2026-11-21", 3, 3, 15000, "台鐵")
    assert s.prefs == ["美食", "古蹟"]
