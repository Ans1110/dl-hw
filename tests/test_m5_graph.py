"""M5 任務 4～5：LangGraph 對話流程。NLU、知識庫、LLM 都用假的，整段多輪對話可以在 1 秒內跑完。"""
from datetime import date

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from travel_assistant.agent.graph import Assistant, Deps
from travel_assistant.models import Attraction
from travel_assistant.nlu.schema import NLUResult, TripSlots

SAT = date(2026, 11, 21)
SPOTS = [Attraction(id=n, name=n, city="台南", lat=22.99 + i * 0.002, lon=120.20 + i * 0.002, visit_minutes=60,
                    description=f"{n}的介紹")
         for i, n in enumerate(["赤崁樓", "林百貨", "神農街", "孔廟", "安平古堡", "奇美博物館"])]


class FakeNLU:
    """依照句子查表；表裡沒有的句子當成閒聊。"""
    TABLE = {
        "我想去台南玩": NLUResult(text="", intent="plan_trip", confidence=.9, raw_slots={"TO": ["台南"]},
                             slots=TripSlots(destination="台南")),
        "下週六出發": NLUResult(text="", intent="plan_trip", confidence=.9, slots=TripSlots(start_date=SAT)),
        "兩天": NLUResult(text="", intent="plan_trip", confidence=.9, slots=TripSlots(days=2)),
        "不要去林百貨": NLUResult(text="", intent="modify_plan", confidence=.9, slots=TripSlots(spots=["林百貨"])),
        "好": NLUResult(text="", intent="confirm", confidence=.95),
        "想去台東": NLUResult(text="", intent="plan_trip", confidence=.9, raw_slots={"TO": ["台東"]}),
        "台北到台南怎麼去": NLUResult(text="", intent="query_transport", confidence=.9,
                                  slots=TripSlots(origin="台北", destination="台南")),
        "赤崁樓是什麼": NLUResult(text="", intent="ask_info", confidence=.9, slots=TripSlots(spots=["赤崁樓"])),
        "台南有滑雪場嗎": NLUResult(text="", intent="recommend", confidence=.9, slots=TripSlots(destination="台南")),
        "幫我寫程式": NLUResult(text="", intent="out_of_scope", confidence=.9),
    }

    def parse(self, text):
        r = self.TABLE.get(text, NLUResult(text="", intent="chitchat", confidence=.9))
        return r.model_copy(update={"text": text})


class FakeKB:
    def find(self, name, city=None):
        return next((a for a in SPOTS if a.name == name), None)

    def retrieve(self, query, k=5, city=None, **_):
        if "滑雪" in query:
            return []                       # 守門：知識庫沒有
        return [(a, 0.9) for a in SPOTS if city in (None, a.city)][:k]


def assistant(llm_replies=("（LLM 回覆）",)):
    llm = GenericFakeChatModel(messages=iter([AIMessage(r) for r in llm_replies]))
    return Assistant(Deps(nlu=FakeNLU(), kb=FakeKB(), llm=llm, today=lambda: date(2026, 11, 13)))


def test_multi_turn_plan_modify_confirm():
    a, t = assistant(), "user-1"
    assert "哪一天" in a.send(t, "我想去台南玩")
    assert "幾天" in a.send(t, "下週六出發")
    reply = a.send(t, "兩天")
    assert "第 1 天（2026-11-21）" in reply and "第 2 天（2026-11-22）" in reply and "要這樣排嗎" in reply
    assert a.waiting(t)                                         # 停在 interrupt 等確認
    reply = a.send(t, "不要去林百貨")                             # 不是確認 → 當成修改，重新排
    assert "林百貨" not in reply and "要這樣排嗎" in reply and a.waiting(t)
    assert a.state(t)["trip"]["avoid"] == ["林百貨"]
    assert "確認了" in a.send(t, "好")
    assert not a.waiting(t)
    assert a.state(t)["trip"] == {} and a.state(t)["confirmed"]["city"] == "台南"
    last_two = [m.content for m in a.state(t)["messages"][-2:]]
    assert last_two[0] == "好" and "確認了" in last_two[1]          # 使用者的「好」也要記錄在對話裡
    assert "哪一天" in a.send(t, "我想去台南玩")                  # 新的旅行：不沿用上一趟的日期


def test_avoiding_a_spot_that_is_not_planned():
    a, t = assistant(), "u"
    for text in ["我想去台南玩", "下週六出發", "兩天"]:
        a.send(t, text)
    FakeNLU.TABLE["不要去鹿港"] = NLUResult(text="", intent="modify_plan", confidence=.9, slots=TripSlots(spots=["鹿港"]))
    assert "「鹿港」本來就不在行程裡" in a.send(t, "不要去鹿港")


def test_threads_are_independent():
    a = assistant()
    a.send("A", "我想去台南玩")
    assert "哪個城市" in a.send("B", "下週六出發")                # B 沒說過目的地


def test_unsupported_city():
    assert "不支援「台東」" in assistant().send("u", "想去台東")


def test_transport_uses_estimate_without_tdx():
    reply = assistant().send("u", "台北到台南怎麼去")
    assert "高鐵：08:00 出發，約 105 分鐘，1350 元（估計值）" in reply and "2026-11-14" in reply   # 沒說日期 → 明天


def test_info_is_grounded_and_gated():
    a = assistant(["赤崁樓是台南的古蹟。"])
    assert a.send("u", "赤崁樓是什麼") == "赤崁樓是台南的古蹟。"
    assert "找不到" in a.send("u2", "台南有滑雪場嗎")              # 不呼叫 LLM，直接說沒有


def test_out_of_scope_and_lonely_confirm():
    a = assistant()
    assert "只能幫忙規劃行程" in a.send("u", "幫我寫程式")
    assert "沒有待確認的行程" in a.send("u", "好")


def test_llm_output_is_converted_to_taiwan():
    assert assistant(["我可以帮助你规划行程"]).send("u", "你好") == "我可以幫助你規劃行程"
