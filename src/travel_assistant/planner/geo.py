"""距離與移動時間的估計，以及依地理位置把景點分到每一天。"""
import math
import random

from travel_assistant.data.attractions import haversine_km
from travel_assistant.models import Attraction

DETOUR = 1.3           # 實際路線比直線長的比例（市區常見 1.2～1.4）
WALK_KMH = 4.5
CITY_KMH = 22.0        # 市區大眾運輸 / 計程車含等車的平均速度（粗估）
WALK_LIMIT_KM = 1.0


def travel_minutes(a: tuple[float, float], b: tuple[float, float]) -> int:
    """兩點間的移動時間估計（分鐘）：1 公里內用走的，否則用市區平均速度，再加 5 分鐘轉乘/等車。
    沒有路線 API 時用這個；有 OSRM 時可以換成真實的行車時間。"""
    km = haversine_km(a, b) * DETOUR
    if km == 0:
        return 0
    if km <= WALK_LIMIT_KM:
        return round(km / WALK_KMH * 60)
    return round(km / CITY_KMH * 60 + 5)


def centroid(items: list[Attraction]) -> tuple[float, float]:
    return (sum(a.lat for a in items) / len(items), sum(a.lon for a in items) / len(items))


def cluster_days(items: list[Attraction], days: int, seed: int = 0, iters: int = 50) -> list[list[Attraction]]:
    """平衡的 k-means：分成 days 群，每群最多 ceil(n / days) 個景點（不然可能一天 8 個、一天 1 個）。

    1. 初始中心：k-means++（第一個隨機，之後挑離現有中心最遠的機率較高）。
    2. 指派：所有 (景點, 中心) 依距離排序，由近到遠指派，某群滿了就跳過。
    3. 更新中心，重複直到指派不再改變。
    回傳的每一天依「群中心的經度」排序（從西到東），讓結果穩定可重現。
    """
    if not items or days <= 0:
        return []
    k = min(days, len(items))
    cap = math.ceil(len(items) / k)
    pts = [(a.lat, a.lon) for a in items]
    rng = random.Random(seed)
    centers = [pts[rng.randrange(len(pts))]]
    while len(centers) < k:                                   # k-means++
        d2 = [min(haversine_km(p, c) for c in centers) ** 2 for p in pts]
        if sum(d2) == 0:
            centers.append(pts[rng.randrange(len(pts))])
            continue
        centers.append(pts[rng.choices(range(len(pts)), weights=d2)[0]])
    assign: list[int] | None = None
    for _ in range(iters):
        pairs = sorted((haversine_km(p, c), i, j) for i, p in enumerate(pts) for j, c in enumerate(centers))
        new, size = [-1] * len(pts), [0] * k
        for _, i, j in pairs:                                 # 每群先拿到離它最近的一個，避免空群
            if size[j] == 0 and new[i] == -1:
                new[i], size[j] = j, 1
        for _, i, j in pairs:                                 # 由近到遠指派，滿了就跳過
            if new[i] == -1 and size[j] < cap:
                new[i] = j
                size[j] += 1
        if new == assign:
            break
        assign = new
        centers = [centroid([items[i] for i in range(len(items)) if assign[i] == j]) for j in range(k)]
    groups = [[items[i] for i in range(len(items)) if assign[i] == j] for j in range(k)]
    return sorted((g for g in groups if g), key=lambda g: centroid(g)[1])


def route_minutes(order: list[Attraction], start: tuple[float, float] | None = None) -> int:
    pts = ([start] if start else []) + [(a.lat, a.lon) for a in order]
    return sum(travel_minutes(p, q) for p, q in zip(pts, pts[1:]))


def order_stops(items: list[Attraction], start: tuple[float, float] | None = None) -> list[Attraction]:
    """決定一天內的參觀順序，讓移動時間盡量短（旅行推銷員問題的近似解）：
    1. 最近鄰居：從起點出發，每次走到最近的下一個景點；
    2. 2-opt：反轉任一段路線如果能變短就反轉，直到不能再改善。
    起點 start（例如飯店或車站）不在回傳的列表裡。路線不用回到起點。
    """
    if len(items) <= 1:
        return list(items)
    def cost(route: list[Attraction]) -> float:               # 移動分鐘數為主，直線距離當同分時的依據
        pts = ([start] if start else []) + [(a.lat, a.lon) for a in route]
        return route_minutes(route, start) + 1e-3 * sum(haversine_km(p, q) for p, q in zip(pts, pts[1:]))
    rest = list(items)
    pos = start if start else (rest[0].lat, rest[0].lon)
    route = []
    while rest:                                               # 最近鄰居
        nxt = min(rest, key=lambda a: haversine_km(pos, (a.lat, a.lon)))
        route.append(nxt)
        rest.remove(nxt)
        pos = (nxt.lat, nxt.lon)
    best = cost(route)
    improved = True
    while improved:                                           # 2-opt
        improved = False
        for i in range(len(route) - 1):
            for j in range(i + 1, len(route)):
                cand = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
                c = cost(cand)
                if c < best - 1e-9:
                    route, best, improved = cand, c, True
    return route
