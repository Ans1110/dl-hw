"""M3 任務 1：開放資料 → Attraction。固定資料是從真實開放資料檔截取的幾筆。"""
from travel_assistant.data.attractions import haversine_km, parse_attractions, parse_service_times


def load(fixture):
    return parse_attractions(fixture("opendata_AttractionList.json"), fixture("opendata_AttractionServiceTimeList.json"),
                             fixture("opendata_AttractionFeeList.json"))


def test_filters_city_status_and_dedupes(fixture):
    names = sorted(a.name for a in load(fixture))
    # 太平山在宜蘭（不支援）、太魯閣暫停營運（ServiceStatus=3）；滿月圓在資料裡登錄了兩次
    assert names == ["國立故宮博物院", "安平古堡", "滿月圓國家森林遊樂區", "赤崁樓"]


def test_fields(fixture):
    a = {x.name: x for x in load(fixture)}
    chihkan = a["赤崁樓"]
    assert chihkan.city == "台南" and chihkan.town == "中西區" and chihkan.classes == ["文化資產類"]
    assert abs(chihkan.lat - 22.99722) < 1e-4
    assert chihkan.visit_minutes == 60                   # 文化資產類的預設停留時間
    assert chihkan.hours is None and chihkan.fee is None  # 資料沒有就是未知，不要當成 0
    assert "藝文場館類" in a["國立故宮博物院"].classes


def test_service_times_become_weekly_hours(fixture):
    a = {x.name: x for x in load(fixture)}["滿月圓國家森林遊樂區"]
    assert a.hours[0] == [(480, 1020)] and a.hours[5] == [(420, 1020)]   # 平日 8–17、假日 7–17


def test_overnight_service_time():
    h = parse_service_times([{"ServiceDays": ["Friday"], "StartTime": "18:00:00", "EndTime": "02:00:00"}])
    assert h == {4: [(1080, 1560)]}


def test_haversine():
    assert round(haversine_km((25.0478, 121.5171), (22.9968, 120.2130)), 0) == 264   # 台北車站 → 台南車站（直線距離）
