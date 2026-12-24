"""所有外部 API 呼叫共用的 HTTP 工具：逾時、重試、退避。"""
import time
from typing import Callable

import httpx

RETRY_STATUS = {429, 500, 502, 503, 504}


class DataSourceError(RuntimeError):
    """外部資料來源在重試後仍然失敗。上層收到這個例外時應該降級（用快取或估計值），而不是讓整個對話壞掉。"""


def request_json(client: httpx.Client, method: str, url: str, *, retries: int = 3, backoff: float = 0.5,
                 sleep: Callable[[float], None] = time.sleep, **kwargs):
    """送出請求並回傳解析後的 JSON。

    - 連線錯誤、逾時、429、5xx：等待 backoff * 2**第幾次重試 秒後重試，最多 retries 次；
      429 若有 Retry-After 標頭（秒數），改等那麼久。
    - 其他 4xx（例如 401 金鑰錯誤、404）：不重試，直接丟 DataSourceError。
    - 全部失敗：丟 DataSourceError，訊息包含最後一次的原因。
    """
    last = ""
    for attempt in range(retries + 1):
        wait = backoff * 2 ** attempt
        try:
            r = client.request(method, url, **kwargs)
        except (httpx.TransportError, httpx.TimeoutException) as e:
            last = f"{type(e).__name__}: {e}"
        else:
            if r.status_code < 400:
                try:
                    return r.json()
                except ValueError as e:
                    raise DataSourceError(f"{method} {url} 回應不是 JSON：{e}") from e
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code not in RETRY_STATUS:
                raise DataSourceError(f"{method} {url} 失敗：{last}")
            if r.status_code == 429:
                try:
                    wait = float(r.headers["Retry-After"])
                except (KeyError, ValueError):
                    pass
        if attempt < retries:
            sleep(wait)
    raise DataSourceError(f"{method} {url} 重試 {retries} 次後仍失敗：{last}")
