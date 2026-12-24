"""第一版支援的城市：名稱正規化、市中心座標、主要車站代碼。

台鐵車站代碼取自臺鐵公司開放資料「臺鐵車站基本資料集」（data.gov.tw 33425）。
高鐵車站代碼取自 TDX 的慣用代碼；第一次設定 TDX 金鑰後執行
`uv run pytest -m network tests/test_m1_tdx.py` 會用 TDX 的車站 API 驗證。
"""
from travel_assistant.config import SUPPORTED_CITIES

ALIASES = {
    "台北": ["台北", "臺北", "台北市", "臺北市", "北市", "taipei"],
    "新北": ["新北", "新北市", "newtaipei", "new taipei"],
    "台中": ["台中", "臺中", "台中市", "臺中市", "中市", "taichung"],
    "台南": ["台南", "臺南", "台南市", "臺南市", "南市", "府城", "tainan"],
    "高雄": ["高雄", "高雄市", "雄市", "kaohsiung"],
    "花蓮": ["花蓮", "花蓮縣", "洄瀾", "hualien"],
}
_LOOKUP = {a.lower(): city for city, names in ALIASES.items() for a in names}

CENTERS = {                                    # 市中心（主要火車站附近）座標 (lat, lon)
    "台北": (25.0478, 121.5171), "新北": (25.0143, 121.4638), "台中": (24.1373, 120.6869),
    "台南": (22.9968, 120.2130), "高雄": (22.6395, 120.3029), "花蓮": (23.9927, 121.6013),
}

# 台鐵（臺鐵公司開放資料驗證過）
TRA_STATIONS = {"台北": ("1000", "臺北"), "新北": ("1020", "板橋"), "台中": ("3300", "臺中"),
                "台南": ("4220", "臺南"), "高雄": ("4400", "高雄"), "花蓮": ("7000", "花蓮")}

# 高鐵：花蓮沒有高鐵；新北用板橋站、高雄用左營站
THSR_STATIONS = {"台北": ("1000", "台北"), "新北": ("1010", "板橋"), "台中": ("1040", "台中"),
                 "台南": ("1060", "台南"), "高雄": ("1070", "左營")}

assert set(ALIASES) == set(SUPPORTED_CITIES)


def normalize_city(text: str) -> str | None:
    """「臺南市」「府城」→「台南」；不支援的城市回傳 None。"""
    return _LOOKUP.get(text.strip().lower().replace(" ", "")) or _LOOKUP.get(text.strip().lower())
