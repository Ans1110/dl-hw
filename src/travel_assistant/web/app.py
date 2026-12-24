import json
import threading
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from travel_assistant.config import get_settings
from travel_assistant.llm import check_llm

STATIC = Path(__file__).parent / "static"


class ChatIn(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=500)


def sse(event: dict) -> str:
    """一個 SSE 事件：`data: <JSON>` 加一個空行。JSON 裡的換行已經被轉義，不會弄斷事件。"""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def create_app(make_assistant: Callable[[], object] | None = None) -> FastAPI:
    """make_assistant：建立助理的函式（測試時換成假的）。助理第一次被用到時才建立（載入模型要十幾秒）。"""
    app = FastAPI(title="台灣旅遊行程助理")
    holder: dict = {}
    lock = threading.Lock()

    def assistant():
        with lock:
            if "a" not in holder:
                if make_assistant is None:
                    from travel_assistant.agent.factory import build_assistant

                    holder["a"] = build_assistant()
                else:
                    holder["a"] = make_assistant()
            return holder["a"]

    @app.get("/api/health")
    def health():
        s = get_settings()
        llm = check_llm(s)
        return {
            "llm": llm,
            "missing_keys": s.missing_keys(),
            "nlu_model": (s.model_dir / "nlu" / "joint_bert.pt").exists(),
        }

    @app.post("/api/chat")
    def chat(body: ChatIn):
        a = assistant()
        reply = a.send(body.session_id, body.message)
        return {
            "reply": reply,
            "waiting": a.waiting(body.session_id),
            "itinerary": a.state(body.session_id).get("itinerary")
            if a.waiting(body.session_id)
            else None,
        }

    @app.post("/api/chat/stream")
    def chat_stream(body: ChatIn):
        """SSE 串流：把 Assistant.stream() 的每個事件用 sse() 包好送出（media_type="text/event-stream"）。
        串流開始後就不能再回 HTTP 500，所以例外要變成 {"type": "error", "message": "類別: 訊息"} 事件。"""

        def events():
            try:
                a = assistant()
                for ev in a.stream(body.session_id, body.message):
                    yield sse(ev)
            except Exception as e:
                yield sse({"type": "error", "message": f"{type(e).__name__}: {e}"})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/")
    def index():
        page = STATIC / "index.html"
        if not page.exists():
            raise HTTPException(404, "index.html 不存在")
        return FileResponse(page)

    return app


app = create_app()
