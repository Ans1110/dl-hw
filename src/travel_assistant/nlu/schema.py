"""NLU 的標籤定義與標註格式。

標註格式：「從[台北](FROM)去[台南](TO)」，方括號是槽位文字，括號是槽位標籤。
"""
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

INTENTS = ["plan_trip", "query_transport", "recommend", "modify_plan", "ask_info", "chitchat",
           "confirm", "out_of_scope"]
SLOTS = ["FROM", "TO", "DATE", "DUR", "TRANS", "PEOPLE", "BUDGET", "PREF", "SPOT"]
TAGS = ["O"] + [f"{p}-{s}" for s in SLOTS for p in "BI"]

INTENT_ZH = {"plan_trip": "規劃行程", "query_transport": "查交通", "recommend": "推薦景點",
             "modify_plan": "修改行程", "ask_info": "問景點資訊", "chitchat": "閒聊",
             "confirm": "確認", "out_of_scope": "範圍外"}

_ANN = re.compile(r"\[([^\]]+)\]\(([A-Z]+)\)")


class Example(BaseModel):
    text: str                                   # 原始句子（不含標註）
    intent: str
    spans: list[tuple[int, int, str]] = Field(default_factory=list)   # (開始, 結束, 標籤)，字元位置
    source: str = "template"                    # template / paraphrase / human


def parse_annotated(annotated: str, intent: str, source: str = "template") -> Example:
    """'從[台北](FROM)去' → Example(text='從台北去', spans=[(1, 3, 'FROM')])。"""
    text, spans, pos = "", [], 0
    for m in _ANN.finditer(annotated):
        text += annotated[pos:m.start()]
        start = len(text)
        text += m.group(1)
        spans.append((start, len(text), m.group(2)))
        pos = m.end()
    text += annotated[pos:]
    for *_, lab in spans:
        assert lab in SLOTS, f"未知的槽位標籤 {lab}：{annotated}"
    return Example(text=text, intent=intent, spans=spans, source=source)


def char_bio(ex: Example) -> list[str]:
    """字元級 BIO 標籤，長度等於 len(ex.text)。"""
    tags = ["O"] * len(ex.text)
    for s, e, lab in ex.spans:
        tags[s] = f"B-{lab}"
        for i in range(s + 1, e):
            tags[i] = f"I-{lab}"
    return tags


def spans_to_slots(text: str, spans: list[tuple[int, int, str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for s, e, lab in spans:
        out.setdefault(lab, []).append(text[s:e])
    return out


class TripSlots(BaseModel):
    """正規化之後的槽位：對話狀態直接用這個。None = 這句話沒提到。"""
    origin: str | None = None
    destination: str | None = None              # SUPPORTED_CITIES 裡的城市
    start_date: date | None = None
    days: int | None = None
    people: int | None = None
    budget: int | None = None                   # 新台幣，全程每人
    prefs: list[str] = Field(default_factory=list)
    transport: str | None = None
    spots: list[str] = Field(default_factory=list)


class NLUResult(BaseModel):
    text: str
    intent: str
    confidence: float
    raw_slots: dict[str, list[str]] = Field(default_factory=dict)
    slots: TripSlots = Field(default_factory=TripSlots)
    source: Literal["bert", "llm", "rule"] = "bert"
