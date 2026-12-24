"""M1 任務 1：request_json 的重試與退避。用 respx 模擬伺服器，用假的 sleep 記錄等待時間（測試不會真的等）。"""
import httpx
import pytest
import respx

from travel_assistant.data.http import DataSourceError, request_json

URL = "https://api.example.com/x"


def call(**kw):
    waits = []
    with httpx.Client() as c:
        result = request_json(c, "GET", URL, sleep=waits.append, **kw)
    return result, waits


@respx.mock
def test_success_first_try():
    respx.get(URL).mock(return_value=httpx.Response(200, json={"a": 1}))
    assert call() == ({"a": 1}, [])


@respx.mock
def test_retries_5xx_with_exponential_backoff():
    route = respx.get(URL).mock(side_effect=[httpx.Response(503), httpx.Response(502), httpx.Response(200, json=[1])])
    result, waits = call(backoff=0.5)
    assert result == [1] and route.call_count == 3
    assert waits == [0.5, 1.0]                             # 0.5 * 2**0, 0.5 * 2**1


@respx.mock
def test_retries_connection_errors():
    respx.get(URL).mock(side_effect=[httpx.ConnectTimeout("t"), httpx.Response(200, json={})])
    assert call()[0] == {}


@respx.mock
def test_429_respects_retry_after():
    respx.get(URL).mock(side_effect=[httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200, json={})])
    assert call()[1] == [7.0]


@respx.mock
def test_4xx_is_not_retried():
    route = respx.get(URL).mock(return_value=httpx.Response(401, text="Valid API Key Required"))
    with pytest.raises(DataSourceError, match="401"):
        call()
    assert route.call_count == 1                           # 金鑰錯誤重試也沒用


@respx.mock
def test_gives_up_after_retries():
    route = respx.get(URL).mock(return_value=httpx.Response(500))
    with pytest.raises(DataSourceError, match="500"):
        call(retries=2)
    assert route.call_count == 3                           # 第一次 + 重試 2 次
