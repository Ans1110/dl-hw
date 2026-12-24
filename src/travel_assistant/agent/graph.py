import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Annotated, Any, Callable, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.errors import GraphInterrupt
from langgraph.types import Command, interrupt

from travel_assistant.agent.logic import (
    NEGATIVE,
    OUT_OF_SCOPE_REPLY,
    Trip,
    apply_modification,
    merge_slots,
    missing_question,
    render_itinerary,
    unsupported_destination,
)
from travel_assistant.config import SUPPORTED_CITIES
from travel_assistant.data.places import enrich_attractions
from travel_assistant.llm import TW_SYSTEM_PROMPT, to_taiwan
from travel_assistant.nlu.schema import NLUResult
from travel_assistant.planner.candidates import gather_candidates
from travel_assistant.planner.plan import TripRequest, plan_trip
from travel_assistant.planner.transport import transport_options

INFO_PROMPT = """根據下面的景點資料回答使用者的問題。
規則：只能使用資料裡寫的內容；資料沒提到的事（例如營業時間、票價、交通），要明說「資料裡沒有寫」，不可以自己補。
用台灣繁體中文，3 句以內，提到景點時用資料裡的名稱。

資料：
{docs}

問題：{question}"""

CHITCHAT_PROMPT = "你是台灣旅遊行程助理。用一兩句話友善地回應使用者，並提醒你可以幫忙規劃台灣旅遊行程。"


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    nlu: dict
    trip: dict
    itinerary: dict | None
    confirmed: dict | None


@dataclass
class Deps:
    nlu: Any  # 有 parse(text) -> NLUResult 的物件（nlu.router.NLU）
    kb: Any  # KnowledgeBase
    llm: BaseChatModel
    tdx: Any = None
    places: Any = None  # PlacesClient：補營業時間（沒有金鑰時是 None）
    today: Callable[[], date] = field(default=date.today)
    on_event: Callable[[dict], None] | None = None  # 可觀測性：每個節點的耗時、錯誤


LLM_DOWN = (
    "（本機語言模型暫時沒有回應，請確認 Ollama 正在執行：brew services start ollama）"
)


def timed(name: str, fn, deps: Deps):
    """包裝節點：記錄耗時（毫秒）與例外，交給 deps.on_event。interrupt 會以例外的形式往外傳，要原樣丟出。"""

    def node(state):
        t0 = time.perf_counter()
        status, error = "ok", None
        try:
            return fn(state)
        except GraphInterrupt:
            status = "interrupt"
            raise
        except Exception as e:
            status, error = "error", f"{type(e).__name__}: {e}"
            raise
        finally:
            if deps.on_event is not None:
                event = {
                    "node": name,
                    "status": status,
                    "ms": round((time.perf_counter() - t0) * 1000, 1),
                }
                if error:
                    event["error"] = error
                try:
                    deps.on_event(event)
                except Exception:  # 觀測失敗不可以影響對話
                    pass

    node.__name__ = name
    return node


def last_human(state: State) -> str:
    return next(
        m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)
    )


def say(text: str) -> dict:
    return {"messages": [AIMessage(to_taiwan(text))]}


def build_graph(deps: Deps, checkpointer=None):
    def nlu_node(state: State) -> dict:
        return {"nlu": deps.nlu.parse(last_human(state)).model_dump(mode="json")}

    def route(state: State) -> str:
        intent = state["nlu"]["intent"]
        return {
            "plan_trip": "plan",
            "modify_plan": "plan",
            "query_transport": "transport",
            "recommend": "info",
            "ask_info": "info",
            "chitchat": "chitchat",
        }.get(intent, "fallback")

    def plan_node(state: State) -> dict | Command:
        nlu = NLUResult.model_validate(state["nlu"])
        trip = Trip.model_validate(state.get("trip") or {})
        if (
            nlu.intent == "plan_trip"
            and nlu.slots.destination
            and trip.destination
            and nlu.slots.destination != trip.destination
        ):
            trip = Trip()  # 換了目的地 = 新的旅行，不沿用舊的日期、景點
        notes = []
        if nlu.intent == "modify_plan":
            old = {
                s["attraction"]["name"]
                for d in (state.get("itinerary") or {}).get("days", [])
                for s in d["stops"]
            }
            for name in nlu.slots.spots:
                if (
                    name not in old
                    and name not in trip.must_visit
                    and NEGATIVE.search(nlu.text)
                ):
                    notes.append(f"（「{name}」本來就不在行程裡。）")
            trip = apply_modification(trip, nlu)
        else:
            trip = merge_slots(trip, nlu)
        update: dict = {"trip": trip.model_dump(mode="json")}
        bad = unsupported_destination(nlu)
        if bad:
            return Command(
                goto=END,
                update={
                    **update,
                    **say(
                        f"抱歉，目前還不支援「{bad}」，可以選擇：{'、'.join(SUPPORTED_CITIES)}。"
                    ),
                },
            )
        q = missing_question(trip)
        if q:
            return Command(goto=END, update={**update, **say(q)})
        cands, missing = gather_candidates(
            deps.kb, trip.destination, trip.prefs, trip.must_visit
        )
        if deps.places is not None:
            cands = enrich_attractions(cands, deps.places)
        req = TripRequest(
            destination=trip.destination,
            origin=trip.origin,
            start_date=trip.start_date,
            days=min(trip.days, 7),
            people=trip.people or 1,
            budget=trip.budget,
            transport=trip.transport,
            must_visit=trip.must_visit,
            avoid=trip.avoid,
        )
        it = plan_trip(req, cands, deps.tdx)
        if missing:
            it.warnings.append(
                f"知識庫裡找不到：{'、'.join(missing)}，所以沒有排進去。"
            )
        text = (
            "".join(n + "\n" for n in notes)
            + render_itinerary(it)
            + "\n\n要這樣排嗎？可以說「確認」，或告訴我想改什麼。"
        )
        return Command(
            goto="confirm",
            update={**update, "itinerary": it.model_dump(mode="json"), **say(text)},
        )

    def confirm_node(state: State) -> Command:
        """用 interrupt() 暫停，等使用者回覆（Assistant.send 會用 Command(resume=文字) 恢復）。
        回覆的意圖是 confirm → 清空 trip 與 itinerary、把行程存進 confirmed，回覆「行程確認了」，結束；
        否則把那句話加進 messages、goto="nlu"（當成修改行程）。"""
        reply = interrupt({"itinerary": state.get("itinerary")})
        user = HumanMessage(reply)
        if deps.nlu.parse(reply).intent == "confirm":
            done = say("好的，行程確認了！祝你旅途愉快。想再規劃別的旅行，隨時告訴我。")
            return Command(
                goto=END,
                update={
                    "trip": {},
                    "itinerary": None,
                    "confirmed": state.get("itinerary"),
                    "messages": [user, *done["messages"]],
                },
            )
        return Command(goto="nlu", update={"messages": [user]})

    def transport_node(state: State) -> dict:
        nlu = NLUResult.model_validate(state["nlu"])
        trip = Trip.model_validate(state.get("trip") or {})
        origin = nlu.slots.origin or trip.origin
        dest = nlu.slots.destination or trip.destination
        if not origin or not dest:
            return say("請告訴我出發和抵達的城市，例如「台北到台南」。")
        day = (
            nlu.slots.start_date or trip.start_date or deps.today() + timedelta(days=1)
        )
        opts = transport_options(origin, dest, day, 8 * 60, deps.tdx)
        if not opts:
            return say(f"{origin}和{dest}是同一個城市，市區可以搭捷運、公車或計程車。")
        lines = [f"{origin} → {dest}（{day.isoformat()} 08:00 之後）："]
        for o in opts:
            price = f"{o.price} 元" if o.price else "票價未知"
            est = "（估計值）" if o.source == "estimate" else f"（車次 {o.train_no}）"
            lines.append(
                f"・{o.mode}{o.train_type and ' ' + o.train_type}：{o.depart} 出發，約 {o.duration_min} 分鐘，"
                f"{price}{est}"
            )
        return say("\n".join(lines))

    def info_node(state: State) -> dict:
        """回答景點問題，答案只能根據知識庫：
        1. 句子裡有景點名稱 → kb.find(名稱, 城市)；沒有 → kb.retrieve(整句, k=3, city=城市)（有守門）。
        2. 什麼都沒找到 → 直接回覆「找不到」，不呼叫 LLM。
        3. 找到了 → 把景點描述放進 INFO_PROMPT 交給 LLM；LLM 失敗時列出景點名稱 + LLM_DOWN。"""
        nlu = NLUResult.model_validate(state["nlu"])
        trip = Trip.model_validate(state.get("trip") or {})
        city = nlu.slots.destination or trip.destination
        question = last_human(state)
        if nlu.slots.spots:
            found = [
                a
                for a in (deps.kb.find(n, city) for n in nlu.slots.spots)
                if a is not None
            ]
        else:
            found = [a for a, _ in deps.kb.retrieve(question, k=3, city=city)]
        if not found:
            where = f"{city}的" if city else ""
            return say(
                f"抱歉，知識庫裡找不到{where}相關景點資料，所以沒辦法回答。可以換個說法，或問問其他景點。"
            )
        docs = "\n".join(
            f"・{a.name}（{a.city}{a.town}）：{a.description[:400] or '（沒有描述）'}"
            for a in found
        )
        try:
            reply = deps.llm.invoke(
                [
                    SystemMessage(TW_SYSTEM_PROMPT),
                    HumanMessage(INFO_PROMPT.format(docs=docs, question=question)),
                ]
            ).content
        except Exception:
            reply = (
                "找到這些相關景點："
                + "、".join(a.name for a in found)
                + "。"
                + LLM_DOWN
            )
        return say(reply)

    def chitchat_node(state: State) -> dict:
        try:
            reply = deps.llm.invoke(
                [
                    SystemMessage(TW_SYSTEM_PROMPT + CHITCHAT_PROMPT),
                    HumanMessage(last_human(state)),
                ]
            ).content
        except Exception:
            reply = "你好！我可以幫你規劃台灣旅遊行程。" + LLM_DOWN
        return say(reply)

    def fallback_node(state: State) -> dict:
        if state["nlu"]["intent"] == "confirm":
            return say("目前沒有待確認的行程喔。想去哪裡玩呢？")
        return say(OUT_OF_SCOPE_REPLY)

    g = StateGraph(State)
    for name, fn in [
        ("nlu", nlu_node),
        ("plan", plan_node),
        ("confirm", confirm_node),
        ("transport", transport_node),
        ("info", info_node),
        ("chitchat", chitchat_node),
        ("fallback", fallback_node),
    ]:
        g.add_node(name, timed(name, fn, deps))
    g.add_edge(START, "nlu")
    g.add_conditional_edges(
        "nlu", route, ["plan", "transport", "info", "chitchat", "fallback"]
    )
    for name in ("transport", "info", "chitchat", "fallback"):
        g.add_edge(name, END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


class Assistant:
    """包裝 graph：每個對話（thread_id）各自保存狀態。send() 會自動判斷要開新的一輪還是恢復 interrupt。"""

    def __init__(self, deps: Deps, checkpointer=None):
        self.deps = deps
        self.graph = build_graph(deps, checkpointer)

    def waiting(self, thread_id: str) -> bool:
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return bool(snap.interrupts)

    def send(self, thread_id: str, text: str) -> str:
        cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
        if self.waiting(thread_id):
            self.graph.invoke(Command(resume=text), cfg)
        else:
            self.graph.invoke({"messages": [HumanMessage(text)]}, cfg)
        msgs = self.graph.get_state(cfg).values["messages"]
        return msgs[-1].content if isinstance(msgs[-1], AIMessage) else ""

    def stream(self, thread_id: str, text: str):
        """和 send() 一樣，但邊執行邊產生事件（給網頁用 SSE 串流）：

        {"type": "node", "node": "plan"}        某個節點跑完了（前端顯示「排程中…」）
        {"type": "token", "text": "赤崁"}        LLM 正在產生的文字（只有 info、chitchat 節點會用 LLM）
        {"type": "done", "reply": ..., "itinerary": ..., "waiting": bool}   最後結果
        串流中的 token 還沒經過完整的 to_taiwan（子句不完整），所以 done 的 reply 才是最終版本，前端要用它取代。
        """
        cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
        inp = (
            Command(resume=text)
            if self.waiting(thread_id)
            else {"messages": [HumanMessage(text)]}
        )
        for mode, chunk in self.graph.stream(
            inp, cfg, stream_mode=["updates", "messages"]
        ):
            if mode == "updates":
                for node in chunk:
                    if not node.startswith("__"):  # __interrupt__ 不是節點
                        yield {"type": "node", "node": node}
            else:
                msg, meta = chunk
                if (
                    isinstance(msg, AIMessageChunk)
                    and msg.content
                    and meta.get("langgraph_node") in ("info", "chitchat")
                ):
                    yield {"type": "token", "text": msg.content}
        values = self.graph.get_state(cfg).values
        msgs = values.get("messages", [])
        waiting = self.waiting(thread_id)
        yield {
            "type": "done",
            "reply": msgs[-1].content
            if msgs and isinstance(msgs[-1], AIMessage)
            else "",
            "waiting": waiting,
            "itinerary": values.get("itinerary") if waiting else None,
        }

    def state(self, thread_id: str) -> dict:
        return self.graph.get_state({"configurable": {"thread_id": thread_id}}).values
