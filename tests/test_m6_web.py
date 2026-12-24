"""M6：Web API。用 M5 的假助理（不載入模型），測 API 格式與 SSE 串流。"""
import json

import httpx
import respx
from fastapi.testclient import TestClient

from tests.test_m5_graph import assistant
from travel_assistant.web.app import create_app, sse


def client():
    return TestClient(create_app(lambda: assistant(["赤崁樓是台南的古蹟。"])))


def events(resp) -> list[dict]:
    """SSE 回應 → 事件列表。"""
    return [json.loads(block.removeprefix("data: ")) for block in resp.text.split("\n\n") if block.strip()]


def test_sse_format():
    s = sse({"type": "token", "text": "第一行\n第二行"})
    assert s.endswith("\n\n") and s.count("\n") == 2           # 換行在 JSON 裡被轉義，不會弄斷事件


def test_chat_multi_turn_and_itinerary():
    c = client()
    for text in ["我想去台南玩", "下週六出發"]:
        r = c.post("/api/chat", json={"session_id": "s1", "message": text})
        assert r.status_code == 200 and r.json()["waiting"] is False
    r = c.post("/api/chat", json={"session_id": "s1", "message": "兩天"}).json()
    assert r["waiting"] is True and len(r["itinerary"]["days"]) == 2
    assert r["itinerary"]["days"][0]["stops"][0]["attraction"]["lat"] > 22


def test_validation():
    c = client()
    assert c.post("/api/chat", json={"session_id": "", "message": "hi"}).status_code == 422
    assert c.post("/api/chat", json={"session_id": "s", "message": "x" * 501}).status_code == 422


def test_stream_events_for_plan():
    c = client()
    c.post("/api/chat", json={"session_id": "s2", "message": "我想去台南玩"})
    c.post("/api/chat", json={"session_id": "s2", "message": "下週六出發"})
    r = c.post("/api/chat/stream", json={"session_id": "s2", "message": "兩天"})
    assert r.headers["content-type"].startswith("text/event-stream")
    evs = events(r)
    assert [e["node"] for e in evs if e["type"] == "node"] == ["nlu", "plan"]
    done = evs[-1]
    assert done["type"] == "done" and done["waiting"] is True and "第 1 天" in done["reply"]


def test_stream_tokens_from_llm_node():
    evs = events(client().post("/api/chat/stream", json={"session_id": "s3", "message": "赤崁樓是什麼"}))
    tokens = "".join(e["text"] for e in evs if e["type"] == "token")
    assert tokens == "赤崁樓是台南的古蹟。" and evs[-1]["reply"] == tokens


def test_stream_reports_errors_as_events():
    class Broken:
        def stream(self, sid, text):
            yield {"type": "node", "node": "nlu"}
            raise RuntimeError("boom")
    c = TestClient(create_app(lambda: Broken()))
    evs = events(c.post("/api/chat/stream", json={"session_id": "s", "message": "hi"}))
    assert evs[-1] == {"type": "error", "message": "RuntimeError: boom"}


@respx.mock
def test_health():
    # TestClient 不經過 httpx 的網路層，所以 respx 只攔截 check_llm 對 Ollama 的請求
    respx.get("http://localhost:11434/api/tags").mock(return_value=httpx.Response(200, json={"models": []}))
    h = client().get("/api/health").json()
    assert h["llm"]["ok"] is False and "ollama pull" in h["llm"]["detail"] and "nlu_model" in h


def test_index_page():
    r = client().get("/")
    assert r.status_code == 200 and "台灣旅遊行程助理" in r.text and "innerHTML" not in r.text
