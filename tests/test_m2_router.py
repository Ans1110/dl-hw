"""M2 任務 5：混合路由（BERT 信心低才用 LLM）。用假模型測試邏輯，不需要真的 BERT 或 Ollama。"""
from datetime import date

import pytest

from travel_assistant.nlu.router import NLU, LLMParse, llm_to_raw


class FakeBert:
    def __init__(self, intent, conf, spans):
        self.out = (intent, conf, spans)

    def predict(self, texts):
        return [self.out for _ in texts]


class FakeLLM:
    """模擬 ChatOllama.with_structured_output(LLMParse)：記錄被呼叫幾次。"""
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, 0

    def with_structured_output(self, schema):
        assert schema is LLMParse
        return self

    def invoke(self, prompt):
        self.calls += 1
        if self.error:
            raise self.error
        return self.result


TODAY = lambda: date(2026, 11, 13)


def test_high_confidence_skips_llm():
    llm = FakeLLM(LLMParse(intent="chitchat"))
    r = NLU(FakeBert("plan_trip", 0.95, [(0, 2, "TO")]), llm, today=TODAY).parse("台南三天")
    assert (r.intent, r.source, r.slots.destination, llm.calls) == ("plan_trip", "bert", "台南", 0)


def test_low_confidence_uses_llm_and_merges_slots():
    llm = FakeLLM(LLMParse(intent="plan_trip", destination="台南", duration="三天", budget="一萬"))
    r = NLU(FakeBert("recommend", 0.41, [(0, 2, "TO")]), llm, today=TODAY).parse("台南三天，大概一萬")
    assert (r.intent, r.source, llm.calls) == ("plan_trip", "llm", 1)
    assert r.slots.days == 3 and r.slots.budget == 10000 and r.raw_slots["TO"] == ["台南"]


def test_llm_hallucinated_values_are_dropped():
    p = LLMParse(intent="plan_trip", destination="高雄", date="下週六")   # 句子裡沒有「高雄」
    assert llm_to_raw(p, "下週六去台南") == {"DATE": ["下週六"]}


def test_llm_failure_falls_back_to_bert():
    llm = FakeLLM(error=ValueError("bad json"))
    r = NLU(FakeBert("recommend", 0.3, []), llm, today=TODAY).parse("隨便")
    assert (r.intent, r.source) == ("recommend", "bert")


def test_no_llm_configured():
    r = NLU(FakeBert("recommend", 0.3, []), None, today=TODAY).parse("隨便")
    assert r.source == "bert"


@pytest.mark.ollama
def test_real_llm_parse():
    from travel_assistant.llm import get_chat_model
    nlu = NLU(FakeBert("chitchat", 0.1, []), get_chat_model(), today=TODAY)
    r = nlu.parse("想跟老婆去花蓮放空三天，大概花一萬五")
    assert r.source == "llm" and r.intent == "plan_trip"
    assert r.slots.destination == "花蓮" and r.slots.days == 3 and r.slots.budget == 15000
