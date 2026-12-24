"""對話流程裡「不需要 LLM」的部分：合併槽位、判斷缺什麼、處理修改、把行程排成文字。

這些都是純函式（輸入 → 輸出，沒有副作用），所以很好測試；LangGraph 的節點只是把它們串起來。
"""

import re
from datetime import date

from pydantic import BaseModel, Field

from travel_assistant.config import SUPPORTED_CITIES
from travel_assistant.models import Itinerary
from travel_assistant.nlu.schema import NLUResult
from travel_assistant.planner.schedule import fmt


class Trip(BaseModel):
    """對話中累積的旅行需求。每一輪使用者說的新資訊都合併進來。"""

    destination: str | None = None
    origin: str | None = None
    start_date: date | None = None
    days: int | None = None
    people: int | None = None
    budget: int | None = None
    transport: str | None = None
    prefs: list[str] = Field(default_factory=list)
    must_visit: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)


REQUIRED = [
    ("destination", "想去哪個城市呢？目前支援：" + "、".join(SUPPORTED_CITIES) + "。"),
    ("start_date", "哪一天出發呢？（例如「下週六」或「12月5日」）"),
    ("days", "預計玩幾天呢？"),
]

NEGATIVE = re.compile(r"不要|不想|不去|別去|取消|刪掉|刪除|拿掉|換掉|移除")
SWAP = re.compile(r"換成|改成|改去|換去")


def _add(base: list[str], extra: list[str]) -> list[str]:
    """依序加入、不重複。"""
    out = list(base)
    for x in extra:
        if x not in out:
            out.append(x)
    return out


def merge_slots(trip: Trip, nlu: NLUResult) -> Trip:
    """把這一句抽到的槽位合併進 trip：新的值覆蓋舊的，偏好與景點累加（不重複）。
    目的地不在支援範圍（「台東」normalize 後是 None）時保留原文以外的資訊，不覆蓋舊目的地。"""
    s = nlu.slots
    update = {
        f: getattr(s, f)
        for f in (
            "destination",
            "origin",
            "start_date",
            "days",
            "people",
            "budget",
            "transport",
        )
        if getattr(s, f) is not None
    }
    t = trip.model_copy(update=update)
    t.prefs = _add(t.prefs, s.prefs)
    t.must_visit = _add(t.must_visit, s.spots)
    t.avoid = [x for x in t.avoid if x not in s.spots]
    return t


def unsupported_destination(nlu: NLUResult) -> str | None:
    """使用者提到目的地，但不在支援的城市裡（例如「台東」）：回傳原文，讓回覆可以說明。"""
    raw = nlu.raw_slots.get("TO", [])
    return raw[0] if raw and nlu.slots.destination is None else None


def missing_question(trip: Trip) -> str | None:
    """依序檢查必要欄位，回傳第一個缺少欄位的追問句；都齊了回傳 None。一次只問一件事。"""
    return next((q for f, q in REQUIRED if getattr(trip, f) is None), None)


def apply_modification(trip: Trip, nlu: NLUResult) -> Trip:
    """「修改行程」的句子：

    - 有否定詞（不要、換掉、刪掉…）時，句子裡第一個景點進 avoid（並從 must_visit 移除）；
      「把 A 換成 B」：A 進 avoid、B 進 must_visit。
    - 沒有否定詞時，提到的景點進 must_visit（「第一天加入赤崁樓」）。
    - 偏好：否定句裡的偏好從 prefs 移除，否則加入。
    - 其他槽位（天數、日期、交通、預算、人數、目的地）直接覆蓋。
    """
    s, text = nlu.slots, nlu.text
    t = trip.model_copy(
        update={
            f: getattr(s, f)
            for f in (
                "destination",
                "origin",
                "start_date",
                "days",
                "people",
                "budget",
                "transport",
            )
            if getattr(s, f) is not None
        }
    )
    negative = bool(NEGATIVE.search(text))
    swap = SWAP.search(text)

    def after_swap(x: str) -> bool:  # 「A 換成 B」：B 是換上來的
        return (
            bool(swap)
            and text.find(x, swap.end()) >= 0
            and text.find(x) >= swap.start()
        )

    avoid, add = [], []
    if swap and s.spots:
        avoid = [x for x in s.spots if not after_swap(x)]
        add = [x for x in s.spots if after_swap(x)]
    elif negative and s.spots:
        avoid = s.spots[:1]
        add = s.spots[1:]
    else:
        add = list(s.spots)
    t.avoid = _add([x for x in t.avoid if x not in add], avoid)
    t.must_visit = _add([x for x in t.must_visit if x not in avoid], add)
    if swap:
        drop = [p for p in s.prefs if not after_swap(p)]
        keep = [p for p in s.prefs if after_swap(p)]
    elif negative:
        drop, keep = list(s.prefs), []
    else:
        drop, keep = [], list(s.prefs)
    t.prefs = _add([p for p in t.prefs if p not in drop], keep)
    return t


def render_itinerary(it: Itinerary) -> str:
    """行程 → 文字（固定格式，不經過 LLM：時間、地點、票價都必須和排程結果一模一樣）。"""

    def train(label: str, o) -> str:
        kind = o.mode + (f" {o.train_type}" if o.train_type else "")
        price = f"{o.price} 元" if o.price is not None else "票價未知"
        est = "（估計值）" if o.source == "estimate" else ""
        return f"{label}：{kind} {o.origin} {o.depart} → {o.destination} {o.arrive}，{price}{est}"

    blocks = []
    if it.outbound:
        blocks.append(train("去程", it.outbound))
    for i, d in enumerate(it.days, 1):
        lines = [f"第 {i} 天（{d.date}）"]
        lunch = d.lunch
        for s in d.stops:
            if lunch and s.arrive >= lunch[1]:
                lines.append(f"  {fmt(lunch[0])}–{fmt(lunch[1])} 午餐")
                lunch = None
            note = "" if s.hours_known else "（營業時間請確認）"
            lines.append(f"  {fmt(s.arrive)}–{fmt(s.depart)} {s.attraction.name}{note}")
        if lunch:
            lines.append(f"  {fmt(lunch[0])}–{fmt(lunch[1])} 午餐")
        if not d.stops:
            lines.append("  （這天沒有排到景點）")
        blocks.append("\n".join(lines))
    if it.inbound:
        blocks.append(train("回程", it.inbound))
    tail = []
    if it.cost:
        tail.append(
            "每人花費估計：" + "、".join(f"{k} {v} 元" for k, v in it.cost.items())
        )
    tail += [f"⚠ {w}" for w in it.warnings]
    if tail:
        blocks.append("\n".join(tail))
    return "\n\n".join(blocks)


OUT_OF_SCOPE_REPLY = (
    "抱歉，我是台灣旅遊行程助理，只能幫忙規劃行程、查交通和介紹景點（目前支援"
    + "、".join(SUPPORTED_CITIES)
    + "）。"
)
