"""M0（Part VII 第 2 章）的驗收測試。"""
import httpx
import pytest
import respx

from travel_assistant.config import Settings
from langchain_core.messages import HumanMessage

from travel_assistant.llm import chat_tw, check_llm, get_chat_model, to_taiwan


def settings(**kw):
    return Settings(_env_file=None, **kw)


# ---------- 任務 1：get_chat_model ----------

def test_get_chat_model_uses_settings():
    model = get_chat_model(settings(ollama_model="qwen2.5:7b", ollama_base_url="http://localhost:11434"))
    assert type(model).__name__ == "ChatOllama"
    assert model.model == "qwen2.5:7b"
    assert model.base_url == "http://localhost:11434"
    assert model.temperature == 0.0


def test_get_chat_model_temperature():
    assert get_chat_model(settings(), temperature=0.7).temperature == 0.7


# ---------- 任務 2：check_llm（用 respx 模擬 Ollama，不需要真的伺服器）----------

@respx.mock
def test_check_llm_ok():
    respx.get("http://localhost:11434/api/tags").mock(return_value=httpx.Response(
        200, json={"models": [{"name": "qwen2.5:7b"}, {"name": "bge-m3:latest"}]}))
    r = check_llm(settings())
    assert r["ok"] is True and r["model"] == "qwen2.5:7b"


@respx.mock
def test_check_llm_model_not_pulled():
    respx.get("http://localhost:11434/api/tags").mock(return_value=httpx.Response(200, json={"models": []}))
    r = check_llm(settings())
    assert r["ok"] is False
    assert "ollama pull qwen2.5:7b" in r["detail"]          # 告訴使用者怎麼修


@respx.mock
def test_check_llm_server_down():
    respx.get("http://localhost:11434/api/tags").mock(side_effect=httpx.ConnectError("refused"))
    r = check_llm(settings())                                  # 不可以丟例外
    assert r["ok"] is False
    assert "ollama" in r["detail"].lower()


@respx.mock
def test_check_llm_not_json():
    respx.get("http://localhost:11434/api/tags").mock(return_value=httpx.Response(200, text="<html>hi</html>"))
    r = check_llm(settings())                                  # 連到別的服務也不可以丟例外
    assert r["ok"] is False and "OLLAMA_BASE_URL" in r["detail"]


@respx.mock
def test_check_llm_http_error():
    respx.get("http://localhost:11434/api/tags").mock(return_value=httpx.Response(500))
    assert check_llm(settings())["ok"] is False


# ---------- 任務 3：to_taiwan ----------

def test_to_taiwan_converts_simplified():
    assert to_taiwan("帮助你规划行程") == "幫助你規劃行程"
    assert to_taiwan("这个软件") == "這個軟體"                  # 台灣用語，不只是字形


def test_to_taiwan_keeps_tai():
    assert to_taiwan("后天去台南") == "後天去台南"              # 「台」不可以變成「臺」，城市名稱比對會壞掉
    assert to_taiwan("臺北101") == "臺北101"                  # 已經是繁體的不動


def test_to_taiwan_does_not_double_convert():
    assert to_taiwan("機器學習的演算法") == "機器學習的演算法"    # 不可以變成「演演算法」
    assert to_taiwan("没问题，演算法很好") == "沒問題，演算法很好"  # 只轉有簡體字的子句


# ---------- 真的連到 Ollama（需要模型已下載）：uv run pytest -m ollama ----------

@pytest.mark.ollama
def test_real_ollama_roundtrip():
    s = Settings()
    status = check_llm(s)
    if not status["ok"]:
        pytest.skip(status["detail"])
    reply = get_chat_model(s).invoke("只回答一個字：好").content
    assert isinstance(reply, str) and reply.strip()


@pytest.mark.ollama
def test_real_chat_tw():
    s = Settings()
    if not check_llm(s)["ok"]:
        pytest.skip("Ollama 未就緒")
    reply = chat_tw([HumanMessage("用一句話介紹台南。")], get_chat_model(s))
    assert reply == to_taiwan(reply)                           # 輸出裡已經沒有可轉換的簡體字
