"""Google Places 補營業時間：用假的 PlacesClient，不打真的 API。"""
from travel_assistant.data.http import DataSourceError
from travel_assistant.data.places import enrich_attractions
from travel_assistant.models import Attraction, Place

HOURS = {d: [(540, 1020)] for d in range(7)}


def A(name, lat=22.997, lon=120.202, hours=None, rating=None):
    return Attraction(id=name, name=name, city="台南", lat=lat, lon=lon, hours=hours, rating=rating)


def P(name, lat=22.997, lon=120.202, hours=HOURS, rating=4.4):
    return Place(id=name, name=name, lat=lat, lon=lon, hours=hours, rating=rating)


class FakePlaces:
    def __init__(self, table=None, error=None):
        self.table, self.error, self.queries = table or {}, error, []

    def search(self, text, limit=5):
        self.queries.append(text)
        if self.error:
            raise self.error
        return self.table.get(text, [])


def test_fills_missing_hours_and_rating_without_touching_known():
    known = A("赤崁樓", hours={0: [(600, 700)]}, rating=4.0)
    missing = A("林百貨")
    client = FakePlaces({"林百貨 台南": [P("林百貨")]})
    out = enrich_attractions([known, missing], client)
    assert out[0] is known and client.queries == ["林百貨 台南"]      # 有營業時間的不查（每次查詢都要錢）
    assert out[1].hours == HOURS and out[1].rating == 4.4
    assert missing.hours is None                                     # 不修改知識庫共用的物件


def test_ignores_results_that_are_far_away():
    client = FakePlaces({"林百貨 台南": [P("林百貨", lat=25.03, lon=121.56)]})   # 同名但在台北
    assert enrich_attractions([A("林百貨")], client)[0].hours is None


def test_place_without_hours_keeps_estimate():
    client = FakePlaces({"林百貨 台南": [P("林百貨", hours=None)]})
    assert enrich_attractions([A("林百貨")], client)[0].hours is None


def test_rejected_key_stops_after_first_lookup():
    client = FakePlaces(error=DataSourceError("HTTP 403: API not enabled"))
    items = [A("a"), A("b"), A("c")]
    assert enrich_attractions(items, client) == items and len(client.queries) == 1


def test_no_client_is_a_no_op():
    items = [A("a")]
    assert enrich_attractions(items, None) == items
