"""TDX（運輸資料流通服務）用戶端：高鐵、台鐵的時刻表與票價。

欄位名稱依照 TDX 官方 OpenAPI 規格（公共運輸-軌道 v2 / v3）。
"""
import time
from datetime import date
from typing import Callable

import httpx

from travel_assistant.config import Settings
from travel_assistant.data.cache import TTL, SQLiteCache, make_key
from travel_assistant.data.http import DataSourceError, request_json
from travel_assistant.models import TrainOption

TOKEN_URL = "https://tdx.transportdata.tw/auth/realms/TDXConnect/protocol/openid-connect/token"
BASE = "https://tdx.transportdata.tw/api/basic"


def hhmm_to_min(t: str) -> int:
    """"08:05" 或 "08:05:00" → 485。"""
    h, m = t.split(":")[:2]
    return int(h) * 60 + int(m)


def duration(depart: str, arrive: str) -> int:
    """到達時間比出發早代表跨夜（例如 23:30 → 00:40 = 70 分鐘）。"""
    d = hhmm_to_min(arrive) - hhmm_to_min(depart)
    return d if d >= 0 else d + 1440


def parse_thsr_timetable(rows: list[dict]) -> list[TrainOption]:
    """高鐵 /v2/Rail/THSR/DailyTimetable/OD/... 的回應（JSON 陣列）→ 依出發時間排序的 TrainOption。"""
    out = []
    for r in rows:
        o, d = r["OriginStopTime"], r["DestinationStopTime"]
        dep, arr = o["DepartureTime"][:5], d["ArrivalTime"][:5]
        out.append(TrainOption(mode="高鐵", train_no=r["DailyTrainInfo"]["TrainNo"],
                               origin=o["StationName"]["Zh_tw"], destination=d["StationName"]["Zh_tw"],
                               depart=dep, arrive=arr, duration_min=duration(dep, arr)))
    return sorted(out, key=lambda t: t.depart)


def parse_tra_timetable(payload: dict) -> list[TrainOption]:
    """台鐵 /v3/Rail/TRA/DailyTrainTimetable/OD/... 的回應（外層有 TrainTimetables）→ TrainOption。
    停駛的車次（SuspendedFlag != 0）不列入。"""
    out = []
    for t in payload.get("TrainTimetables", []):
        info, stops = t["TrainInfo"], t["StopTimes"]
        if info.get("SuspendedFlag", 0) != 0 or len(stops) < 2:
            continue
        o, d = stops[0], stops[-1]
        dep, arr = o["DepartureTime"][:5], d["ArrivalTime"][:5]
        out.append(TrainOption(mode="台鐵", train_no=info["TrainNo"], train_type=info["TrainTypeName"]["Zh_tw"],
                               origin=o["StationName"]["Zh_tw"], destination=d["StationName"]["Zh_tw"],
                               depart=dep, arrive=arr, duration_min=duration(dep, arr)))
    return sorted(out, key=lambda t: t.depart)


def standard_fare(fares: list[dict]) -> int | None:
    """從 Fares 陣列挑出「一般票、成人、標準座車廂」：TicketType=1, FareClass=1, CabinClass=1。"""
    for f in fares:
        if f.get("TicketType") == 1 and f.get("FareClass") == 1 and f.get("CabinClass", 1) == 1:
            return f["Price"]
    return None


class TDXClient:
    def __init__(self, settings: Settings, cache: SQLiteCache, client: httpx.Client | None = None,
                 clock: Callable[[], float] = time.time):
        if not settings.tdx_client_id or not settings.tdx_client_secret.get_secret_value():
            raise DataSourceError("沒有設定 TDX_CLIENT_ID / TDX_CLIENT_SECRET")
        self.settings, self.cache, self.clock = settings, cache, clock
        self.client = client or httpx.Client(timeout=10)
        self._token: str | None = None
        self._token_expires = 0.0

    def token(self) -> str:
        """取得 access token 並快取在記憶體；到期前 60 秒內視為過期，重新取得。
        （token 端點每個 IP 每分鐘只能呼叫 20 次，每個請求都重新取 token 很快就會被擋。）"""
        now = self.clock()
        if self._token and now < self._token_expires - 60:
            return self._token
        data = request_json(self.client, "POST", TOKEN_URL, data={
            "grant_type": "client_credentials", "client_id": self.settings.tdx_client_id,
            "client_secret": self.settings.tdx_client_secret.get_secret_value()})
        self._token, self._token_expires = data["access_token"], now + float(data.get("expires_in", 0))
        return self._token

    def get(self, path: str, **params):
        params = {"$format": "JSON", **params}
        return request_json(self.client, "GET", BASE + path, params=params,
                            headers={"authorization": f"Bearer {self.token()}", "Accept-Encoding": "gzip"})

    def thsr_timetable(self, origin_id: str, dest_id: str, day: date) -> list[TrainOption]:
        key = make_key("thsr_tt", o=origin_id, d=dest_id, day=day.isoformat())
        rows = self.cache.get_or_fetch(key, TTL["timetable"], lambda: self.get(
            f"/v2/Rail/THSR/DailyTimetable/OD/{origin_id}/to/{dest_id}/{day.isoformat()}"))
        return parse_thsr_timetable(rows)

    def tra_timetable(self, origin_id: str, dest_id: str, day: date) -> list[TrainOption]:
        key = make_key("tra_tt", o=origin_id, d=dest_id, day=day.isoformat())
        payload = self.cache.get_or_fetch(key, TTL["timetable"], lambda: self.get(
            f"/v3/Rail/TRA/DailyTrainTimetable/OD/{origin_id}/to/{dest_id}/{day.isoformat()}"))
        return parse_tra_timetable(payload)

    def thsr_fare(self, origin_id: str, dest_id: str) -> int | None:
        key = make_key("thsr_fare", o=origin_id, d=dest_id)
        rows = self.cache.get_or_fetch(key, TTL["fare"], lambda: self.get(
            f"/v2/Rail/THSR/ODFare/{origin_id}/to/{dest_id}"))
        return standard_fare(rows[0]["Fares"]) if rows else None

    def tra_fares(self, origin_id: str, dest_id: str) -> dict[str, int]:
        """台鐵票價依車種不同：回傳 {車種簡碼: 成人單程票價}，車種簡碼 3=自強、6=區間…"""
        key = make_key("tra_fare", o=origin_id, d=dest_id)
        payload = self.cache.get_or_fetch(key, TTL["fare"], lambda: self.get(
            f"/v3/Rail/TRA/ODFare/{origin_id}/to/{dest_id}"))
        # 台鐵是環島路線：同一車種會有兩個 Direction，一個走西部幹線、一個繞東部（遠很多也貴很多）。
        # 每個車種只保留較短的路線（TravelDistance 較小；沒有距離資料時取較便宜的）。
        best: dict[str, tuple[tuple[float, int], int]] = {}
        for od in payload.get("ODFares", []):
            price = standard_fare(od.get("Fares", []))
            if price is None:
                continue
            rank = (od.get("TravelDistance") or float("inf"), price)
            t = str(od["TrainType"])
            if t not in best or rank < best[t][0]:
                best[t] = (rank, price)
        return {t: price for t, (_, price) in best.items()}

    def thsr_stations(self) -> dict[str, str]:
        """{站名: StationID}，用來驗證 cities.THSR_STATIONS。"""
        rows = self.get("/v2/Rail/THSR/Station")
        return {r["StationName"]["Zh_tw"]: r["StationID"] for r in rows}
