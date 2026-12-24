"""混合式 NLU：BERT 先判斷，信心低才問本機 LLM。

BERT：約 10 ms、可評估，但只認得訓練過的說法。
LLM：約 1～3 秒，能處理沒看過的說法，但比較慢、偶爾格式錯。
"""
from datetime import date
from typing import Callable, Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from travel_assistant.nlu.normalize import normalize_slots
from travel_assistant.nlu.schema import INTENT_ZH, INTENTS, NLUResult, spans_to_slots

IntentName = Literal[tuple(INTENTS)]  # type: ignore[valid-type]


class LLMParse(BaseModel):
    """給 LLM 填的結構（with_structured_output 會把它轉成 JSON schema）。欄位是原文片段，正規化交給程式。"""
    intent: IntentName = Field(description="；".join(f"{k}={v}" for k, v in INTENT_ZH.items()))
    origin: str | None = Field(None, description="出發地，原文")
    destination: str | None = Field(None, description="目的地城市，原文")
    date: str | None = Field(None, description="日期，原文，例如「下週六」")
    duration: str | None = Field(None, description="天數，原文，例如「三天兩夜」")
    people: str | None = Field(None, description="人數，原文，例如「一家四口」")
    budget: str | None = Field(None, description="預算金額，原文，例如「一萬五」")
    transport: str | None = Field(None, description="交通工具，原文")
    prefs: list[str] = Field(default_factory=list, description="偏好，例如美食、親子")
    spots: list[str] = Field(default_factory=list, description="提到的具體景點名稱")


LLM_PROMPT = """你是台灣旅遊助理的語意解析器。判斷使用者訊息的意圖，並抽出提到的資訊（照原文，不要改寫、不要推測沒提到的）。
使用者訊息：{text}"""

_FIELD_TO_LABEL = {"origin": "FROM", "destination": "TO", "date": "DATE", "duration": "DUR", "people": "PEOPLE",
                   "budget": "BUDGET", "transport": "TRANS"}


def llm_to_raw(p: LLMParse, text: str) -> dict[str, list[str]]:
    """LLMParse → {標籤: [文字]}。只保留「真的出現在原句」的片段（擋掉 LLM 自己編的值）。"""
    raw: dict[str, list[str]] = {}
    for field, lab in _FIELD_TO_LABEL.items():
        v = getattr(p, field)
        if v and v in text:
            raw[lab] = [v]
    for lab, vals in (("PREF", p.prefs), ("SPOT", p.spots)):
        vals = [v for v in vals if v and v in text]
        if vals:
            raw[lab] = vals
    return raw


class NLU:
    def __init__(self, model, llm: BaseChatModel | None = None, threshold: float = 0.7,
                 today: Callable[[], date] = date.today):
        self.model, self.threshold, self.today = model, threshold, today
        self.parser = llm.with_structured_output(LLMParse) if llm is not None else None

    def parse(self, text: str) -> NLUResult:
        intent, conf, spans = self.model.predict([text])[0]
        raw = spans_to_slots(text, spans)
        source = "bert"
        if conf < self.threshold and self.parser is not None:
            try:
                p: LLMParse = self.parser.invoke(LLM_PROMPT.format(text=text))
                intent, source = p.intent, "llm"
                for lab, vals in llm_to_raw(p, text).items():   # BERT 有抽到的保留，LLM 補 BERT 沒抽到的標籤
                    raw.setdefault(lab, vals)
            except Exception:            # LLM 格式錯、逾時：退回 BERT 的結果，不讓對話壞掉
                pass
        return NLUResult(text=text, intent=intent, confidence=conf, raw_slots=raw,
                         slots=normalize_slots(raw, self.today()), source=source)
