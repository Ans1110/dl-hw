"""城市間交通：有 TDX 金鑰用真實時刻表與票價，沒有就用估計值（並且標示「估計」）。"""
from datetime import date

from travel_assistant.cities import CENTERS, THSR_STATIONS, TRA_STATIONS
from travel_assistant.data.attractions import haversine_km
from travel_assistant.data.http import DataSourceError
from travel_assistant.data.tdx import TDXClient, hhmm_to_min
from travel_assistant.models import TrainOption

# 估計模型（直線距離 → 時間、票價），用幾個已知班次校正：台北→台南高鐵約 105 分鐘、標準車廂 1350 元
HSR_KMH, HSR_OVERHEAD, HSR_NT_PER_KM = 180, 17, 5.1
TRA_KMH, TRA_NT_PER_KM, EAST_FACTOR = 66, 2.8, 1.25       # 往花蓮的鐵路繞山，時間與票價都多約 25%


def estimate_options(origin: str, dest: str, depart_after: int = 8 * 60) -> list[TrainOption]:
    """沒有 TDX 金鑰時的估計：高鐵（兩地都有站時）與台鐵自強號各一個選項，出發時間 = depart_after。"""
    km = haversine_km(CENTERS[origin], CENTERS[dest])
    factor = EAST_FACTOR if "花蓮" in (origin, dest) else 1.0
    out = []
    to_hhmm = lambda m: f"{m // 60 % 24:02d}:{m % 60:02d}"
    if origin in THSR_STATIONS and dest in THSR_STATIONS:
        dur = round(km / HSR_KMH * 60 + HSR_OVERHEAD)
        out.append(TrainOption(mode="高鐵", train_no="估計", origin=THSR_STATIONS[origin][1],
                               destination=THSR_STATIONS[dest][1], depart=to_hhmm(depart_after),
                               arrive=to_hhmm(depart_after + dur), duration_min=dur,
                               price=round(km * HSR_NT_PER_KM, -1), source="estimate"))
    dur = round(km / TRA_KMH * 60 * factor)
    out.append(TrainOption(mode="台鐵", train_no="估計", train_type="自強", origin=TRA_STATIONS[origin][1],
                           destination=TRA_STATIONS[dest][1], depart=to_hhmm(depart_after),
                           arrive=to_hhmm(depart_after + dur), duration_min=dur,
                           price=round(km * TRA_NT_PER_KM * factor, -1), source="estimate"))
    return out


def tdx_options(tdx: TDXClient, origin: str, dest: str, day: date, depart_after: int) -> list[TrainOption]:
    """真實資料：每種交通工具取 depart_after 之後的第一班，附上票價。"""
    out = []
    if origin in THSR_STATIONS and dest in THSR_STATIONS:
        o, d = THSR_STATIONS[origin][0], THSR_STATIONS[dest][0]
        trains = [t for t in tdx.thsr_timetable(o, d, day) if hhmm_to_min(t.depart) >= depart_after]
        if trains:
            out.append(trains[0].model_copy(update={"price": tdx.thsr_fare(o, d)}))
    o, d = TRA_STATIONS[origin][0], TRA_STATIONS[dest][0]
    trains = [t for t in tdx.tra_timetable(o, d, day) if hhmm_to_min(t.depart) >= depart_after]
    fares = tdx.tra_fares(o, d)
    fast = [t for t in trains if "自強" in t.train_type or "普悠瑪" in t.train_type or "太魯閣" in t.train_type]
    if fast:
        out.append(fast[0].model_copy(update={"price": fares.get("3") or fares.get("2") or fares.get("1")}))
    elif trains:
        out.append(trains[0].model_copy(update={"price": fares.get("6")}))
    return out


def transport_options(origin: str, dest: str, day: date, depart_after: int = 8 * 60,
                      tdx: TDXClient | None = None) -> list[TrainOption]:
    """有 TDX 就查真實班次；沒有金鑰或 TDX 失敗時降級成估計（不讓整個行程規劃失敗）。"""
    if origin == dest:
        return []
    if tdx is not None:
        try:
            opts = tdx_options(tdx, origin, dest, day, depart_after)
            if opts:
                return opts
        except DataSourceError:
            pass
    return estimate_options(origin, dest, depart_after)


def choose(options: list[TrainOption], prefer: str | None = None, priority: str = "balanced") -> TrainOption | None:
    """選一個交通方式。

    - prefer：使用者指定「高鐵」或「台鐵」→ 有就選它。
    - priority："fastest" 最快、"cheapest" 最便宜、"balanced" 每省 10 分鐘值 50 元（票價 + 時間成本最低）。
      票價未知的選項當成很貴（不知道就不要優先推薦）。
    """
    if not options:
        return None
    if prefer:
        options = [o for o in options if o.mode == prefer] or options
    price = lambda o: o.price if o.price is not None else 10 ** 9
    keys = {"fastest": lambda o: (o.duration_min, price(o)),
            "cheapest": lambda o: (price(o), o.duration_min),
            "balanced": lambda o: (price(o) + o.duration_min * 5, o.duration_min)}   # 每 10 分鐘值 50 元
    return min(options, key=keys.get(priority, keys["balanced"]))
