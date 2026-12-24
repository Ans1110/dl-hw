"""交通部觀光署「觀光資訊資料庫」景點開放資料（觀光資料標準 V2.1）→ Attraction。

下載：https://media.taiwan.net.tw/XMLReleaseAll_public/v2.0/Zh_tw/Attraction-json.zip（免金鑰，每日更新）
壓縮檔裡有三個檔：AttractionList.json（基本資料）、AttractionServiceTimeList.json（營業時間）、
AttractionFeeList.json（收費）。代碼表見觀光資料標準 V2.1 附錄。
"""
import io
import json
import math
import zipfile
from pathlib import Path

import httpx

from travel_assistant.cities import normalize_city
from travel_assistant.models import Attraction, WeeklyHours

ZIP_URL = "https://media.taiwan.net.tw/XMLReleaseAll_public/v2.0/Zh_tw/Attraction-json.zip"

CLASS_NAMES = {   # 景點類型代碼 AttractionClassEnum
    1: "文化類", 2: "生態類", 3: "文化資產類", 4: "宗教廟宇類", 5: "藝術類", 6: "商圈商店類", 7: "國家公園類",
    8: "國家風景區類", 9: "休閒農業類", 10: "溫泉類", 11: "自然風景類", 12: "遊憩類", 13: "體育健身類",
    14: "觀光工廠類", 15: "都會公園類", 16: "森林遊樂區類", 17: "平地森林園區類", 18: "國家自然公園類",
    19: "公園綠地類", 20: "觀光遊樂業類", 21: "原住民文化類", 22: "客家文化類", 23: "交通場站類",
    24: "水域環境類", 25: "藝文場館類", 26: "生態場館類", 27: "娛樂場館類", 254: "其他",
}
OPEN = 1                                   # ServiceStatus：0 永久停止、1 正常營運、3 暫時停止營運、9 待確認
DAYS = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}

# 資料沒有建議停留時間（VisitDuration 幾乎都是空的）時，依類型估計（分鐘）
DEFAULT_MINUTES = {"觀光遊樂業類": 240, "國家公園類": 180, "森林遊樂區類": 180, "國家風景區類": 150,
                   "藝文場館類": 120, "生態場館類": 120, "商圈商店類": 90, "文化資產類": 60, "宗教廟宇類": 40,
                   "公園綠地類": 45}


def download(dest: str | Path = "data/opendata") -> Path:
    """下載並解壓縮到 dest，回傳資料夾。"""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    r = httpx.get(ZIP_URL, timeout=120, follow_redirects=True)
    r.raise_for_status()
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(dest)
    return dest


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))      # 檔案開頭有 BOM


def parse_service_times(times: list[dict]) -> WeeklyHours:
    """ServiceTimes → WeeklyHours。結束時間早於開始時間 = 跨夜。"""
    def minutes(t: str) -> int:
        h, m = t.split(":")[:2]
        return int(h) * 60 + int(m)
    hours: WeeklyHours = {}
    for t in times or []:
        if not t.get("StartTime") or not t.get("EndTime"):
            continue
        start, end = minutes(t["StartTime"]), minutes(t["EndTime"])
        if end <= start:                     # 跨夜（00:00–00:00 視為 24 小時）
            end += 1440
        for day in t.get("ServiceDays") or []:
            if day in DAYS:
                hours.setdefault(DAYS[day], []).append((start, end))
    return {d: sorted(set(v)) for d, v in sorted(hours.items())}


def _adult_fee(entry: dict) -> int | None:
    """收費資料 → 成人票價（新台幣）。優先「全票／成人」，否則取最低的非零票價；格式不符回傳 None。"""
    rows = entry.get("Fees") or entry.get("FeeList") or []
    prices = []
    for f in rows:
        price = f.get("Price", f.get("Fee"))
        try:
            price = int(float(price))
        except (TypeError, ValueError):
            continue
        name = f.get("Name") or f.get("FeeName") or ""
        if any(w in name for w in ("全票", "成人", "一般")):
            return price
        prices.append(price)
    paid = [p for p in prices if p > 0]
    return min(paid) if paid else (0 if prices else None)


def parse_attractions(attractions: dict, service_times: dict | None = None, fees: dict | None = None) -> list[Attraction]:
    """三個開放資料檔（已讀成 dict）→ Attraction 列表。

    只保留：支援的城市、正常營運（ServiceStatus=1）、有座標。
    同名而且相距 300 公尺以內的視為重複（資料裡同一個景點常由不同單位各登錄一次），保留描述較長的。
    """
    hours_by_id = {x["AttractionID"]: parse_service_times(x.get("ServiceTimes") or [])
                   for x in (service_times or {}).get("AttractionServiceTimes", [])}
    fee_by_id = {x["AttractionID"]: f for x in (fees or {}).get("AttractionFees", [])
                 if (f := _adult_fee(x)) is not None}
    kept: list[Attraction] = []
    for r in attractions.get("Attractions", []):
        if r.get("ServiceStatus") != OPEN:
            continue
        lat, lon = r.get("PositionLat"), r.get("PositionLon")
        if lat is None or lon is None or (lat == 0 and lon == 0):
            continue
        addr = r.get("PostalAddress") or {}
        city = normalize_city(addr.get("City") or "")
        if city is None:
            continue
        classes = [CLASS_NAMES[c] for c in r.get("AttractionClasses") or [] if c in CLASS_NAMES]
        known = [DEFAULT_MINUTES[c] for c in classes if c in DEFAULT_MINUTES]
        visit = r.get("VisitDuration")
        fee = fee_by_id.get(r["AttractionID"])
        if fee is None and r.get("IsAccessibleForFree") is True:
            fee = 0
        a = Attraction(id=r["AttractionID"], name=r["AttractionName"].strip(), city=city, town=addr.get("Town") or "",
                       lat=float(lat), lon=float(lon), classes=classes, description=(r.get("Description") or "").strip(),
                       hours=hours_by_id.get(r["AttractionID"]) or None, fee=fee,
                       visit_minutes=int(visit) if isinstance(visit, (int, float)) and visit > 0 else max(known, default=90))
        dup = next((i for i, b in enumerate(kept)
                    if b.name == a.name and haversine_km((a.lat, a.lon), (b.lat, b.lon)) <= 0.3), None)
        if dup is None:
            kept.append(a)
            continue
        b = kept[dup]
        best, other = (a, b) if len(a.description) > len(b.description) else (b, a)
        kept[dup] = best.model_copy(update={"hours": best.hours or other.hours,
                                            "fee": best.fee if best.fee is not None else other.fee,
                                            "classes": best.classes or other.classes})
    return kept


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """球面上兩點 (lat, lon) 的距離（公里）。"""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def load_folder(folder: str | Path) -> list[Attraction]:
    folder = Path(folder)
    opt = lambda name: read_json(folder / name) if (folder / name).exists() else None
    return parse_attractions(read_json(folder / "AttractionList.json"), opt("AttractionServiceTimeList.json"),
                             opt("AttractionFeeList.json"))


def save_jsonl(items: list[Attraction], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(a.model_dump_json() for a in items) + "\n", encoding="utf-8")


def load_jsonl(path: str | Path = "data/attractions.jsonl") -> list[Attraction]:
    return [Attraction.model_validate_json(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l]
