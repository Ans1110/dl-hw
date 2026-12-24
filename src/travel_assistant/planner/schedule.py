"""一天的時間表：營業時間、停留時間、移動時間、午餐。"""
from datetime import date

from travel_assistant.models import Attraction, DayPlan, Stop, WeeklyHours
from travel_assistant.planner.geo import travel_minutes

DAY_START, DAY_END = 9 * 60, 21 * 60           # 一天的行程從 09:00 到 21:00
LUNCH_WINDOW, LUNCH_MIN = (11 * 60 + 30, 13 * 60 + 30), 60


def default_hours(a: Attraction) -> WeeklyHours:
    """資料沒有營業時間時，依名稱與類型估計（只是估計！排程結果要標示「請確認」）。"""
    if "夜市" in a.name:
        span = (17 * 60, 24 * 60)
    elif {"藝文場館類", "生態場館類", "觀光工廠類"} & set(a.classes):
        span = (9 * 60, 17 * 60)
    elif {"自然風景類", "國家公園類", "水域環境類", "森林遊樂區類", "公園綠地類", "體育健身類"} & set(a.classes):
        span = (6 * 60, 18 * 60)
    else:
        span = (9 * 60, 18 * 60)
    return {d: [span] for d in range(7)}


def opening_windows(a: Attraction, day: date) -> tuple[list[tuple[int, int]], bool]:
    """(這一天的營業時段, 是否為真實資料)。真實資料裡沒有這一天 = 休館。"""
    if a.hours is not None:
        return a.hours.get(day.weekday(), []), True
    return default_hours(a)[day.weekday()], False


def fit_visit(windows: list[tuple[int, int]], earliest: int, minutes: int) -> int | None:
    """在營業時段內找最早可以開始參觀、而且能待滿 minutes 的時間；找不到回傳 None。"""
    for open_, close in sorted(windows):
        begin = max(earliest, open_)
        if begin + minutes <= close:
            return begin
    return None


def schedule_day(order: list[Attraction], day: date, start: tuple[float, float] | None = None,
                 day_start: int = DAY_START, day_end: int = DAY_END) -> DayPlan:
    """依照給定順序排一天：

    - 從 day_start 出發，每站：移動 → 等開門（如果太早到）→ 停留 visit_minutes。
    - 午餐：若某站結束時已進入午餐時段（11:30 之後）而且還沒吃，先吃 60 分鐘再去下一站。
    - 某站在營業時間內排不下（已關門、時間不夠、超過 day_end）→ 跳過，記到 dropped，繼續排下一站。
    """
    plan = DayPlan(date=day.isoformat())
    t, pos = day_start, start
    for a in order:
        windows, known = opening_windows(a, day)
        if not windows:
            plan.dropped.append(f"{a.name}（當天休息）")
            continue
        move = travel_minutes(pos, (a.lat, a.lon)) if pos else 0
        begin = fit_visit(windows, t + move, a.visit_minutes)
        if begin is None or begin + a.visit_minutes > day_end:
            plan.dropped.append(f"{a.name}（時間排不下）")
            continue
        plan.stops.append(Stop(attraction=a, arrive=begin, depart=begin + a.visit_minutes, travel_min=move,
                               hours_known=known))
        t, pos = begin + a.visit_minutes, (a.lat, a.lon)
        if plan.lunch is None and t >= LUNCH_WINDOW[0]:
            plan.lunch = (t, t + LUNCH_MIN)
            t += LUNCH_MIN
    return plan


def fmt(minutes: int) -> str:
    """540 → "09:00"；跨夜 1500 → "25:00" 不好讀，改成 "隔天 01:00"。"""
    h, m = divmod(minutes, 60)
    return f"{h:02d}:{m:02d}" if h < 24 else f"隔天 {h - 24:02d}:{m:02d}"
