"""M4：排程器。用人造的座標與營業時間，每個結果都能用手算驗證。"""
from datetime import date

import pytest

from travel_assistant.models import Attraction, TrainOption
from travel_assistant.planner.geo import cluster_days, order_stops, route_minutes, travel_minutes
from travel_assistant.planner.plan import TripRequest, anchor_score, candidate_pool, fill_day, plan_trip
from travel_assistant.planner.schedule import fit_visit, fmt, opening_windows, schedule_day
from travel_assistant.planner.transport import choose, estimate_options, tdx_options

SAT = date(2026, 11, 21)          # 星期六 → weekday 5
LAT0, LON0 = 22.9968, 120.2130    # 台南車站


def A(name, dlat=0.0, dlon=0.0, minutes=60, hours=None, classes=()):
    """在台南車站附近 (dlat, dlon) 度的位置放一個景點；0.01 度約 1.1 公里。"""
    return Attraction(id=name, name=name, city="台南", lat=LAT0 + dlat, lon=LON0 + dlon, visit_minutes=minutes,
                      hours=hours, classes=list(classes))


# ---------- 任務 1：距離、分天、順序 ----------

def test_travel_minutes():
    assert travel_minutes((LAT0, LON0), (LAT0, LON0 + 0.005)) == 9          # 約 0.66 公里 → 走路
    assert travel_minutes((LAT0, LON0), (LAT0, LON0 + 0.1)) == 41           # 直線 10.25 公里 × 1.3 ÷ 22 km/h + 5


def test_cluster_days_separates_two_areas_and_balances():
    west = [A(f"W{i}", 0.001 * i, -0.10) for i in range(4)]
    east = [A(f"E{i}", 0.001 * i, +0.10) for i in range(4)]
    days = cluster_days(west + east, 2, seed=3)
    assert [sorted(a.name for a in d) for d in days] == [sorted(a.name for a in west), sorted(a.name for a in east)]
    lopsided = cluster_days([A(f"X{i}", 0, 0.001 * i) for i in range(7)] + [A("far", 0, 0.3)], 2)
    assert sorted(len(d) for d in lopsided) == [4, 4]                         # 每天最多 ceil(8/2) = 4 個


def test_cluster_more_days_than_items():
    assert [len(d) for d in cluster_days([A("a"), A("b", 0.01)], 3)] == [1, 1]


def test_order_stops_on_a_line():
    pts = [A(n, 0, d) for n, d in [("c", 0.03), ("a", 0.01), ("d", 0.04), ("b", 0.02)]]
    assert [a.name for a in order_stops(pts, start=(LAT0, LON0))] == ["a", "b", "c", "d"]


def test_two_opt_improves_nearest_neighbour():
    # 最近鄰居會先往右一步、再回頭走完左邊、最後又跑到最右邊；2-opt 會修掉交叉
    pts = [A("r1", 0, 0.010), A("l1", 0, -0.011), A("l2", 0, -0.03), A("r2", 0, 0.05)]
    start = (LAT0, LON0)
    route = order_stops(pts, start)
    nn = [pts[0], pts[1], pts[2], pts[3]]
    assert route_minutes(route, start) < route_minutes(nn, start)


# ---------- 任務 2：營業時間與一天的時間表 ----------

def test_default_hours_by_type():
    windows, known = opening_windows(A("花園夜市"), SAT)
    assert windows == [(17 * 60, 24 * 60)] and known is False
    assert opening_windows(A("x", classes=["藝文場館類"]), SAT)[0] == [(540, 1020)]
    assert opening_windows(A("x", hours={5: [(600, 700)]}), SAT) == ([(600, 700)], True)
    assert opening_windows(A("x", hours={0: [(600, 700)]}), SAT) == ([], True)   # 有資料但週六沒開 = 休息


def test_fit_visit():
    assert fit_visit([(540, 720), (840, 1020)], 600, 60) == 600
    assert fit_visit([(540, 720), (840, 1020)], 690, 60) == 840                 # 上午那段剩 30 分鐘不夠
    assert fit_visit([(540, 720)], 700, 60) is None


def test_schedule_waits_lunch_and_drops():
    order = [A("早", 0, 0.001, 150), A("午", 0, 0.002, 60), A("休館", 0, 0.003, 60, hours={0: [(540, 1020)]}),
             A("晚", 0, 0.004, 60, hours={5: [(1080, 1500)]})]
    plan = schedule_day(order, SAT, start=(LAT0, LON0))
    names = [s.attraction.name for s in plan.stops]
    assert names == ["早", "午", "晚"] and plan.dropped == ["休館（當天休息）"]
    first, second, night = plan.stops
    assert (first.arrive, first.depart) == (540 + first.travel_min, 540 + first.travel_min + 150)
    assert first.depart >= 690 and plan.lunch == (first.depart, first.depart + 60)   # 11:30 之後才結束 → 先吃飯
    assert second.arrive == plan.lunch[1] + second.travel_min
    assert night.arrive == 1080                                                 # 太早到：等 18:00 開門


def test_schedule_respects_day_end():
    plan = schedule_day([A("a", minutes=300), A("b", 0, 0.001, 120)], SAT, day_start=600, day_end=900)
    assert [s.attraction.name for s in plan.stops] == ["a"] and plan.dropped == ["b（時間排不下）"]


def test_fmt():
    assert (fmt(545), fmt(1500)) == ("09:05", "隔天 01:00")


# ---------- 任務 3：城市間交通 ----------

def test_estimate_is_calibrated_on_taipei_tainan():
    hsr, tra = estimate_options("台北", "台南", 8 * 60)
    assert (hsr.mode, hsr.duration_min, hsr.price, hsr.source) == ("高鐵", 105, 1350, "estimate")
    assert tra.mode == "台鐵" and tra.duration_min > hsr.duration_min and tra.price < hsr.price


def test_no_hsr_to_hualien():
    assert [o.mode for o in estimate_options("台北", "花蓮")] == ["台鐵"]


def opt(mode, dur, price):
    return TrainOption(mode=mode, train_no="1", origin="a", destination="b", depart="08:00", arrive="09:00",
                       duration_min=dur, price=price)


def test_choose():
    opts = [opt("高鐵", 105, 1350), opt("台鐵", 240, 740)]
    assert choose(opts, priority="fastest").mode == "高鐵"
    assert choose(opts, priority="cheapest").mode == "台鐵"
    assert choose(opts, priority="balanced").mode == "高鐵"       # 1350+525=1875 < 740+1200=1940
    assert choose(opts, prefer="台鐵", priority="fastest").mode == "台鐵"
    assert choose([opt("高鐵", 60, None), opt("台鐵", 90, 400)], priority="cheapest").mode == "台鐵"
    assert choose([]) is None


class FakeTDX:
    def thsr_timetable(self, o, d, day):
        return [opt("高鐵", 105, None).model_copy(update={"depart": t, "train_no": n})
                for n, t in [("0601", "06:30"), ("0803", "09:21")]]

    def thsr_fare(self, o, d):
        return 1350

    def tra_timetable(self, o, d, day):
        return [opt("台鐵", 200, None).model_copy(update={"depart": "08:10", "train_type": "區間快", "train_no": "4"}),
                opt("台鐵", 240, None).model_copy(update={"depart": "09:00", "train_type": "自強(3000)", "train_no": "5"})]

    def tra_fares(self, o, d):
        return {"3": 738, "6": 476}


def test_tdx_options_pick_first_train_after_time_and_attach_fares():
    hsr, tra = tdx_options(FakeTDX(), "台北", "台南", SAT, 8 * 60)
    assert (hsr.train_no, hsr.price) == ("0803", 1350)                     # 06:30 那班太早
    assert (tra.train_no, tra.train_type, tra.price) == ("5", "自強(3000)", 738)   # 優先自強號


# ---------- 任務 4：整合 plan_trip ----------

def req(**kw):
    return TripRequest(**{"destination": "台南", "start_date": SAT, "days": 2, **kw})


def test_candidate_pool_radius_avoid_and_must():
    far = A("白河", 0.30, 0.10)
    pool = candidate_pool([A("a"), far, A("b", 0.01), A("a")], req(avoid=["b"]))
    assert [a.name for a in pool] == ["a"]
    assert [a.name for a in candidate_pool([far], req(must_visit=["白河"]))] == ["白河"]


def test_fill_day_anchor_and_budget():
    center = [A(f"c{i}", 0, 0.002 * i) for i in range(5)]
    lonely = A("lonely", 0.2, 0.2)
    region = [lonely] + center                                    # 相關度第一名在角落
    assert anchor_score(center[2], region, 6) > anchor_score(lonely, region, 6)
    day = fill_day(region, [], minutes=180)
    assert "lonely" not in [a.name for a in day] and len(day) == 3   # 只能放 3 個 60 分鐘的景點
    assert [a.name for a in fill_day(region, ["lonely"], minutes=120)][0] == "lonely"


def test_plan_trip_invariants():
    cands = [A(f"W{i}", 0.002 * i, -0.04) for i in range(5)] + [A(f"E{i}", 0.002 * i, 0.04) for i in range(5)]
    it = plan_trip(req(origin="台北", budget=1000, must_visit=["E3"]), cands)
    assert len(it.days) == 2 and it.outbound and it.inbound
    for d in it.days:
        for s, t in zip(d.stops, d.stops[1:]):
            assert s.depart + t.travel_min <= t.arrive                       # 不重疊
        if d.lunch:
            assert all(s.depart <= d.lunch[0] or s.arrive >= d.lunch[1] for s in d.stops)
    names = [s.attraction.name for d in it.days for s in d.stops]
    assert "E3" in names and len(names) == len(set(names))
    first = it.days[0].stops[0]
    assert first.arrive >= int(it.outbound.arrive[:2]) * 60 + int(it.outbound.arrive[3:]) + 30
    assert any("超過預算" in w for w in it.warnings) and any("估計值" in w for w in it.warnings)
    assert it.cost["總計"] == sum(v for k, v in it.cost.items() if k != "總計")


def test_plan_trip_without_origin_has_no_trains():
    it = plan_trip(req(days=1), [A("a"), A("b", 0, 0.002)])
    assert it.outbound is None and [s.attraction.name for s in it.days[0].stops] in (["a", "b"], ["b", "a"])
