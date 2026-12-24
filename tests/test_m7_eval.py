"""M7：評估與可觀測性。"""
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from tests.test_m5_graph import FakeKB, FakeNLU, assistant
from travel_assistant.agent.graph import LLM_DOWN, Assistant, Deps
from travel_assistant.evaluation.conversations import check, percentile, run


def test_check():
    assert check({"contains": ["第 1 天"], "waiting": True}, "第 1 天 ...", True, "plan_trip") == []
    fails = check({"contains": ["x"], "not_contains": ["y"], "intent": "a", "waiting": False}, "y", True, "b")
    assert len(fails) == 4


def test_percentile_nearest_rank():
    xs = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert (percentile(xs, 50), percentile(xs, 95), percentile([5], 95)) == (50, 100, 5)


def test_run_reports_pass_rate():
    scenarios = [{"name": "s", "turns": [{"user": "我想去台南玩", "contains": ["哪一天"], "intent": "plan_trip"},
                                         {"user": "幫我寫程式", "contains": ["不可能出現的字"]}]}]
    r = run(assistant(), scenarios)
    assert (r["passed"], r["total"]) == (1, 2) and r["turns"][1]["fails"] == ["缺少「不可能出現的字」"]


def test_node_timing_events():
    events = []
    a = assistant()
    a.deps.on_event = events.append
    for text in ["我想去台南玩", "下週六出發", "兩天"]:
        a.send("t", text)
    nodes = [(e["node"], e["status"]) for e in events]
    assert ("nlu", "ok") in nodes and ("plan", "ok") in nodes
    assert nodes[-1] == ("confirm", "interrupt")             # interrupt 也要記錄，而且不能被吞掉
    assert a.waiting("t") and all(e["ms"] >= 0 for e in events)


class DeadLLM(GenericFakeChatModel):
    def _generate(self, *args, **kwargs):
        raise ConnectionError("ollama is down")


def test_llm_down_degrades_gracefully():
    a = Assistant(Deps(nlu=FakeNLU(), kb=FakeKB(), llm=DeadLLM(messages=iter([]))))
    reply = a.send("u", "赤崁樓是什麼")
    assert "赤崁樓" in reply and LLM_DOWN in reply                 # 還是列出找到的景點
    assert LLM_DOWN in a.send("u", "你好")
    assert "第 1 天" in "".join(a.send("p", t) for t in ["我想去台南玩", "下週六出發", "兩天"])   # 排程不需要 LLM
