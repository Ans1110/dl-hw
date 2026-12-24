"""M5 任務 1～3：對話流程的純函式（合併槽位、追問、修改、行程文字）。"""
from datetime import date

from travel_assistant.agent.logic import Trip, apply_modification, merge_slots, missing_question, \
    render_itinerary, unsupported_destination
from travel_assistant.models import Attraction, DayPlan, Itinerary, Stop, TrainOption
from travel_assistant.nlu.schema import NLUResult, TripSlots


def N(text, intent="plan_trip", raw=None, **slots):
    return NLUResult(text=text, intent=intent, confidence=0.9, raw_slots=raw or {}, slots=TripSlots(**slots))


def test_merge_accumulates():
    t = merge_slots(Trip(), N("想去台南", destination="台南", prefs=["美食"]))
    t = merge_slots(t, N("下週六，兩天，喜歡古蹟", start_date=date(2026, 11, 21), days=2, prefs=["古蹟", "美食"]))
    assert (t.destination, t.days, t.prefs) == ("台南", 2, ["美食", "古蹟"])


def test_missing_question_order():
    assert "哪個城市" in missing_question(Trip())
    assert "哪一天" in missing_question(Trip(destination="台南"))
    assert "幾天" in missing_question(Trip(destination="台南", start_date=date(2026, 11, 21)))
    assert missing_question(Trip(destination="台南", start_date=date(2026, 11, 21), days=2)) is None


def test_unsupported_destination():
    assert unsupported_destination(N("去台東", raw={"TO": ["台東"]})) == "台東"
    assert unsupported_destination(N("去台南", raw={"TO": ["台南"]}, destination="台南")) is None


def test_modify_negative_spot():
    t = Trip(must_visit=["赤崁樓", "林百貨"])
    t = apply_modification(t, N("林百貨不想去了", "modify_plan", spots=["林百貨"]))
    assert t.must_visit == ["赤崁樓"] and t.avoid == ["林百貨"]


def test_modify_swap_and_add():
    t = apply_modification(Trip(), N("把西門町換成中正紀念堂", "modify_plan", spots=["西門町", "中正紀念堂"]))
    assert (t.avoid, t.must_visit) == (["西門町"], ["中正紀念堂"])
    t = apply_modification(t, N("第一天加入西門町", "modify_plan", spots=["西門町"]))
    assert t.avoid == [] and t.must_visit == ["中正紀念堂", "西門町"]          # 改變心意：從 avoid 拿掉


def test_modify_prefs_and_scalars():
    t = Trip(prefs=["夜市", "古蹟"], days=3)
    t = apply_modification(t, N("不想去夜市，換成博物館，改成兩天", "modify_plan", prefs=["夜市", "博物館"], days=2))
    assert t.prefs == ["古蹟", "博物館"] and t.days == 2


def test_render_itinerary_is_exact():
    a = Attraction(id="1", name="赤崁樓", city="台南", lat=0, lon=0)
    b = Attraction(id="2", name="林百貨", city="台南", lat=0, lon=0)
    it = Itinerary(city="台南", days=[DayPlan(date="2026-11-21", lunch=(720, 780), stops=[
        Stop(attraction=a, arrive=600, depart=660), Stop(attraction=b, arrive=790, depart=850, hours_known=False)])],
        outbound=TrainOption(mode="高鐵", train_no="0803", origin="台北", destination="台南", depart="08:00",
                             arrive="09:45", duration_min=105, price=1350),
        cost={"交通": 1350, "總計": 1350}, warnings=["測試警告"])
    assert render_itinerary(it) == (
        "去程：高鐵 台北 08:00 → 台南 09:45，1350 元\n"
        "\n第 1 天（2026-11-21）\n"
        "  10:00–11:00 赤崁樓\n"
        "  12:00–13:00 午餐\n"
        "  13:10–14:10 林百貨（營業時間請確認）\n"
        "\n每人花費估計：交通 1350 元、總計 1350 元\n"
        "⚠ 測試警告")
