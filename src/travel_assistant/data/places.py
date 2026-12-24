"""Google Places API (New)：景點的營業時間與評分。需要 GOOGLE_MAPS_API_KEY（有免費額度，超過要付費）。"""
import logging
from concurrent.futures import ThreadPoolExecutor

import httpx

from travel_assistant.config import Settings
from travel_assistant.data.cache import TTL, SQLiteCache, make_key
from travel_assistant.data.http import DataSourceError, request_json
from travel_assistant.data.attractions import haversine_km
from travel_assistant.models import Attraction, Place, WeeklyHours

log = logging.getLogger(__name__)

SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"
# 欄位遮罩決定回傳哪些欄位，也決定計費等級：只要需要的
FIELD_MASK = ",".join(f"places.{f}" for f in
                      ("id", "displayName", "formattedAddress", "location", "rating", "userRatingCount",
                       "regularOpeningHours"))


def parse_periods(periods: list[dict]) -> WeeklyHours:
    """Google 的 regularOpeningHours.periods → WeeklyHours。

    - Google 的 day：0=週日 … 6=週六；我們的星期：0=週一 … 6=週日。
    - 跨夜：close 的 day 是隔天時，關門分鐘要 +1440。
    - 24 小時營業：只有 open（day 0, 00:00），沒有 close → 每天 (0, 1440)。
    """
    def ours(google_day: int) -> int:
        return (google_day + 6) % 7
    if len(periods) == 1 and "close" not in periods[0]:
        return {d: [(0, 1440)] for d in range(7)}
    hours: WeeklyHours = {}
    for p in periods:
        o, c = p["open"], p.get("close")
        start = o.get("hour", 0) * 60 + o.get("minute", 0)
        if c is None:
            end = 1440
        else:
            end = c.get("hour", 0) * 60 + c.get("minute", 0)
            if c["day"] != o["day"] or end <= start:
                end += 1440
        hours.setdefault(ours(o["day"]), []).append((start, end))
    return {d: sorted(v) for d, v in sorted(hours.items())}


def parse_place(p: dict) -> Place:
    oh = p.get("regularOpeningHours")
    return Place(id=p["id"], name=p["displayName"]["text"], address=p.get("formattedAddress", ""),
                 lat=p["location"]["latitude"], lon=p["location"]["longitude"], rating=p.get("rating"),
                 rating_count=p.get("userRatingCount", 0),
                 hours=parse_periods(oh["periods"]) if oh and "periods" in oh else None)


class PlacesClient:
    def __init__(self, settings: Settings, cache: SQLiteCache, client: httpx.Client | None = None):
        key = settings.google_maps_api_key.get_secret_value()
        if not key:
            raise DataSourceError("沒有設定 GOOGLE_MAPS_API_KEY")
        self.cache = cache
        self.client = client or httpx.Client(timeout=10)
        self.headers = {"X-Goog-Api-Key": key, "X-Goog-FieldMask": FIELD_MASK}

    def search(self, text: str, limit: int = 5) -> list[Place]:
        body = {"textQuery": text, "languageCode": "zh-TW", "regionCode": "TW", "pageSize": limit}
        rows = self.cache.get_or_fetch(make_key("places", **body), TTL["places"], lambda: request_json(
            self.client, "POST", SEARCH_URL, json=body, headers=self.headers).get("places", []))
        return [parse_place(p) for p in rows]


def match_place(a: Attraction, places: list[Place], max_km: float = 0.5) -> Place | None:
    """搜尋結果裡第一個離景點 max_km 公里內的地點（名稱相同但在別的城市的不算）。"""
    return next((p for p in places if haversine_km((a.lat, a.lon), (p.lat, p.lon)) <= max_km), None)


def enrich_attractions(items: list[Attraction], client: "PlacesClient | None", *, max_km: float = 0.5,
                       workers: int = 8) -> list[Attraction]:
    """開放資料沒有營業時間的景點 → 用 Google Places 補上營業時間（評分也沒有時一起補）。

    - 只查 hours 是 None 的景點（每次查詢都要計費；結果快取 7 天）。
    - 搜尋「名稱 城市」，取 max_km 內的第一筆；找不到或 Google 也沒有營業時間就維持原樣（排程會用估計值）。
    - 第一筆就被拒絕（金鑰錯、API 沒啟用：4xx）時整批放棄，不要對每個景點都再失敗一次。
    回傳新的列表，不修改原本的 Attraction（知識庫裡的物件是所有對話共用的）。
    """
    todo = [i for i, a in enumerate(items) if a.hours is None]
    if client is None or not todo:
        return list(items)

    def look(a: Attraction) -> Place | None:
        return match_place(a, client.search(f"{a.name} {a.city}", limit=3), max_km)

    found: dict[int, Place | None] = {}
    try:
        found[todo[0]] = look(items[todo[0]])
    except DataSourceError as e:
        log.warning("Google Places 無法使用，營業時間改用估計值：%s", e)
        return list(items)

    def safe(i: int) -> tuple[int, Place | None]:
        try:
            return i, look(items[i])
        except Exception as e:                         # 單一景點失敗：這個景點維持估計值
            log.info("Google Places 查詢失敗（%s）：%s", items[i].name, e)
            return i, None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        found.update(pool.map(safe, todo[1:]))

    out = list(items)
    for i, p in found.items():
        if p is None or p.hours is None:
            continue
        update = {"hours": p.hours}
        if out[i].rating is None and p.rating is not None:
            update["rating"] = p.rating
        out[i] = out[i].model_copy(update=update)
    return out
