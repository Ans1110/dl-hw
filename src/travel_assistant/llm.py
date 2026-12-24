"""本機 LLM 的入口。整個專案只透過這個模組取得 chat model，之後要換模型只改這裡。"""
import re
from functools import lru_cache

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_ollama import ChatOllama

from travel_assistant.config import Settings, get_settings

TW_SYSTEM_PROMPT = "你是台灣旅遊行程助理。一律使用台灣繁體中文與台灣用語回答，不要使用簡體字。"


def get_chat_model(settings: Settings | None = None, *, temperature: float = 0.0) -> BaseChatModel:
    """回傳設定好的本機 chat model（langchain_ollama.ChatOllama）。"""
    s = settings or get_settings()
    return ChatOllama(model=s.ollama_model, base_url=s.ollama_base_url, temperature=temperature)


def check_llm(settings: Settings | None = None) -> dict:
    """檢查 Ollama 是否在運作、設定的模型是否已下載。

    回傳 {"ok": bool, "model": str, "detail": str}，不可以丟出例外。
    """
    s = settings or get_settings()
    model, base = s.ollama_model, s.ollama_base_url.rstrip("/")
    try:
        r = httpx.get(f"{base}/api/tags", timeout=3.0)
        r.raise_for_status()
    except httpx.HTTPStatusError as e:
        return {"ok": False, "model": model, "detail": f"Ollama 回應 HTTP {e.response.status_code}（{base}）"}
    except httpx.HTTPError as e:
        return {"ok": False, "model": model,
                "detail": f"連不到 Ollama（{base}）：{type(e).__name__}。請先執行 `ollama serve`"}
    try:
        names = {m["name"] for m in r.json().get("models", [])}
    except (ValueError, TypeError, KeyError, AttributeError):
        return {"ok": False, "model": model,
                "detail": f"{base} 不是 Ollama 的回應，請檢查 OLLAMA_BASE_URL"}
    wanted = {model} if ":" in model else {model, f"{model}:latest"}
    if names & wanted:
        return {"ok": True, "model": model, "detail": "ok"}
    return {"ok": False, "model": model, "detail": f"模型 {model} 還沒下載，請執行 `ollama pull {model}`"}


@lru_cache
def _converter(config: str):
    from opencc import OpenCC
    return OpenCC(config)


_KEEP = "\ue000"                            # Unicode 私用區字元，OpenCC 不會轉換它
_CLAUSE = re.compile(r"[^，。！？；、,.!?;\s]+|[，。！？；、,.!?;\s]+")


def _has_simplified(clause: str) -> bool:
    """簡轉繁（只換字、不換詞）後有變化，代表這段裡有簡體字。"""
    return _converter("s2t").convert(clause) != clause


def to_taiwan(text: str) -> str:
    """把模型輸出轉成台灣繁體與台灣用語（s2twp）。

    兩個實測過的陷阱：
    1. s2twp 會把「台」轉成「臺」：「台南」→「臺南」，城市名稱比對會壞掉 → 先把「台」換成佔位字元保護起來。
    2. s2twp 的詞彙轉換會作用在已經是繁體的文字上：「演算法」→「演演算法」（它把「算法」當成簡體詞）
       → 只轉換「含有簡體字」的子句，已經是繁體的子句原樣保留。
    """
    protected = text.replace("台", _KEEP)
    out = []
    for clause in _CLAUSE.findall(protected):
        out.append(_converter("s2twp").convert(clause) if _has_simplified(clause) else clause)
    return "".join(out).replace(_KEEP, "台")


def chat_tw(messages: list[BaseMessage], model: BaseChatModel | None = None) -> str:
    """加上台灣繁體的 system prompt 呼叫模型，輸出再經過 to_taiwan。"""
    model = model or get_chat_model()
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(TW_SYSTEM_PROMPT), *messages]
    return to_taiwan(model.invoke(messages).content)
