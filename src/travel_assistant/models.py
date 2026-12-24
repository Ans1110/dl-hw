"""整個專案共用的資料模型。所有外部資料（TDX、Google、OSM、開放資料）都先轉成這些型別，
後面的檢索、排程、對話只認得這些型別，不碰原始 JSON。"""
from typing import Literal

from pydantic import BaseModel, Field

# 營業時間：星期（0=週一 … 6=週日，和 Python 的 date.weekday() 一致）→ [(開門分鐘, 關門分鐘)]
# 分鐘從當天 00:00 起算；跨夜營業時關門時間 > 1440（例如 18:00–02:00 = (1080, 1560)）。
WeeklyHours = dict[int, list[tuple[int, int]]]


class Attraction(BaseModel):
    id: str
    name: str
    city: str                                   # SUPPORTED_CITIES 裡的名稱，例如「台南」
    town: str = ""
    lat: float
    lon: float
    classes: list[str] = Field(default_factory=list)    # 景點類型，例如 ["文化資產類"]
    description: str = ""
    hours: WeeklyHours | None = None            # None = 營業時間未知
    fee: int | None = None                      # 門票（新台幣），None = 未知
    visit_minutes: int = 90                     # 建議停留時間
    rating: float | None = None
    source: str = "opendata"


class Place(BaseModel):
    """Google Places 的搜尋結果（只取我們用得到的欄位）。"""
    id: str
    name: str
    address: str = ""
    lat: float
    lon: float
    rating: float | None = None
    rating_count: int = 0
    hours: WeeklyHours | None = None


class TrainOption(BaseModel):
    mode: Literal["高鐵", "台鐵"]
    train_no: str
    train_type: str = ""                        # 台鐵車種：自強、區間…；高鐵留空
    origin: str                                 # 車站名稱
    destination: str
    depart: str                                 # "HH:MM"
    arrive: str
    duration_min: int
    price: int | None = None                    # 成人單程標準票價，None = 查不到
    source: Literal["tdx", "estimate"] = "tdx"


class Stop(BaseModel):
    attraction: Attraction
    arrive: int                                 # 當天的分鐘數（540 = 09:00）
    depart: int
    travel_min: int = 0                         # 從上一站（或當天起點）過來的移動時間
    hours_known: bool = True                    # False = 營業時間是依類型估計的，要提醒使用者確認


class DayPlan(BaseModel):
    date: str                                   # "2026-11-21"
    stops: list[Stop] = Field(default_factory=list)
    lunch: tuple[int, int] | None = None        # 午餐時段
    dropped: list[str] = Field(default_factory=list)   # 排不進去的景點與原因


class Itinerary(BaseModel):
    city: str
    days: list[DayPlan]
    outbound: TrainOption | None = None
    inbound: TrainOption | None = None
    cost: dict[str, int] = Field(default_factory=dict)  # 每人花費估計：交通、門票、餐飲、住宿、總計
    warnings: list[str] = Field(default_factory=list)
