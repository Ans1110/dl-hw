"""把所有排程步驟串起來：選景點 → 分天 → 排順序 → 排時間 → 城市間交通 → 預算。"""
import math
from datetime import date, timedelta

from pydantic import BaseModel, Field

from travel_assistant.cities import CENTERS
from travel_assistant.data.attractions import haversine_km
from travel_assistant.data.tdx import TDXClient, hhmm_to_min
from travel_assistant.models import Attraction, DayPlan, Itinerary
from travel_assistant.planner.geo import centroid, cluster_days, order_stops
from travel_assistant.planner.schedule import DAY_END, DAY_START, schedule_day
from travel_assistant.planner.transport import choose, transport_options

# 每人每天的花費估計（新台幣）：只是估計，回覆時要說明
FOOD_PER_DAY = 800
LODGING_PER_NIGHT = 1500              # 兩人一間、每間 3000 元的平價旅館
VISIT_MINUTES_PER_DAY = 6 * 60        # 每天景點停留的總時間上限（不含移動、吃飯）
MAX_KM_FROM_CENTER = 12               # 直轄市範圍很大（台南白河、北門離市區 40 公里），預設只排市中心附近
MAX_SPREAD_KM = 6                     # 同一天的景點離「當天第一個景點」不超過這個距離


class TripRequest(BaseModel):
    destination: str
    start_date: date
    days: int = Field(ge=1, le=7)
    origin: str | None = None
    people: int = 1
    budget: int | None = None          # 每人總預算
    transport: str | None = None       # 「高鐵」「台鐵」
    priority: str = "balanced"         # fastest / cheapest / balanced
    must_visit: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)
    max_km: float = MAX_KM_FROM_CENTER


def candidate_pool(candidates: list[Attraction], req: TripRequest) -> list[Attraction]:
    """候選景點（已依相關度排序）→ 可以排的景點：去掉 avoid、去掉離市中心超過 max_km 的
    （must_visit 例外），保持原本的相關度順序、不重複。"""
    center, out = CENTERS[req.destination], []
    for a in candidates:
        if a in out or a.name in req.avoid:
            continue
        if a.name in req.must_visit or haversine_km(center, (a.lat, a.lon)) <= req.max_km:
            out.append(a)
    return out


def anchor_score(a: Attraction, region: list[Attraction], spread_km: float) -> float:
    """a 附近（spread_km 內，含自己）景點的相關度權重總和；region 依相關度排序，第 r 名權重 1/(1 + r/5)。"""
    return sum(1 / (1 + r / 5) for r, b in enumerate(region)
               if haversine_km((a.lat, a.lon), (b.lat, b.lon)) <= spread_km)


def fill_day(region: list[Attraction], must_visit: list[str], minutes: int = VISIT_MINUTES_PER_DAY,
             spread_km: float = MAX_SPREAD_KM) -> list[Attraction]:
    """一個區域（已依相關度排序）→ 這一天要去的景點。

    1. 先放 must_visit；
    2. 錨點 = 第一個 must_visit；沒有的話選「附近相關景點最多」的景點（anchor_score），
       不直接用相關度第一名：第一名可能孤零零在角落，那天就只剩它一個；
    3. 依相關度加入離錨點 spread_km 公里內的景點，總停留時間不超過 minutes。
    分群只保證「大致同一區」，錨點限制才能避免一天裡從城市的一端跑到另一端。
    """
    must = [a for a in region if a.name in must_visit]
    chosen, total = list(must), sum(a.visit_minutes for a in must)
    anchor = must[0] if must else (max(region, key=lambda a: anchor_score(a, region, spread_km)) if region else None)
    for a in region:
        if a in chosen or total + a.visit_minutes > minutes:
            continue
        if anchor is not None and haversine_km((anchor.lat, anchor.lon), (a.lat, a.lon)) > spread_km:
            continue
        chosen.append(a)
        total += a.visit_minutes
    return chosen


def estimate_cost(it: Itinerary, days: int) -> dict[str, int]:
    """每人花費估計。門票只算有資料的景點。"""
    transport = sum(t.price or 0 for t in (it.outbound, it.inbound) if t)
    tickets = sum(s.attraction.fee or 0 for d in it.days for s in d.stops)
    cost = {"交通": transport, "門票": tickets, "餐飲": FOOD_PER_DAY * days, "住宿": LODGING_PER_NIGHT * (days - 1)}
    cost["總計"] = sum(cost.values())
    return cost


def plan_trip(req: TripRequest, candidates: list[Attraction], tdx: TDXClient | None = None) -> Itinerary:
    it = Itinerary(city=req.destination, days=[])
    day_start, last_day_end = DAY_START, DAY_END
    if req.origin and req.origin != req.destination:
        out = choose(transport_options(req.origin, req.destination, req.start_date, 7 * 60, tdx),
                     req.transport, req.priority)
        last = req.start_date + timedelta(days=req.days - 1)
        back = choose(transport_options(req.destination, req.origin, last, 17 * 60, tdx), req.transport, req.priority)
        it.outbound, it.inbound = out, back
        if out:
            day_start = max(DAY_START, hhmm_to_min(out.arrive) + 30)          # 出站、寄放行李
        if back:
            last_day_end = min(DAY_END, hhmm_to_min(back.depart) - 60)        # 提早一小時到車站
        if any(t and t.source == "estimate" for t in (out, back)):
            it.warnings.append("城市間交通是估計值（沒有 TDX 金鑰或查詢失敗），實際班次與票價請以官網為準。")

    # 先把「全部候選」依地理位置分成 days 個區域，再在每個區域挑相關度最高的景點：
    # 如果先挑景點再分天，平衡分群會把離群的景點硬塞進某一天，造成一天裡來回跑。
    pool = candidate_pool(candidates, req)
    rank = {a.id: i for i, a in enumerate(pool)}
    station = CENTERS[req.destination]
    regions = cluster_days(pool, req.days)
    regions.sort(key=lambda g: haversine_km(station, centroid(g)) if g else 999)   # 第一天：離車站最近的區域
    for i, region in enumerate(regions):
        picked = fill_day(sorted(region, key=lambda a: rank[a.id]), req.must_visit)
        day = req.start_date + timedelta(days=i)
        start = station if i == 0 else None
        plan = schedule_day(order_stops(picked, start), day, start,
                            day_start=day_start if i == 0 else DAY_START,
                            day_end=last_day_end if i == req.days - 1 else DAY_END)
        it.days.append(plan)

    if any(not s.hours_known for d in it.days for s in d.stops):
        it.warnings.append("部分景點沒有營業時間資料，是依類型估計的，出發前請確認。")
    it.cost = estimate_cost(it, req.days)
    if req.budget is not None and it.cost["總計"] > req.budget:
        it.warnings.append(f"估計每人花費 {it.cost['總計']} 元，超過預算 {req.budget} 元。")
    return it
