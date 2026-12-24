"""腳本化對話評估：一段段預先寫好的對話 + 每一輪的期望，跑真正的助理，統計通過率與延遲。

期望的寫法（每一輪可以有多個，全部滿足才算通過）：
  "contains": ["第 1 天"]          回覆要包含這些字
  "not_contains": ["林百貨"]       回覆不可以包含這些字
  "waiting": true                  回覆後是否停在「等確認」
  "intent": "plan_trip"            NLU 判斷的意圖
"""
import json
import math
import statistics
import time
from pathlib import Path

SCENARIOS = Path("data/eval/conversations.json")


def check(turn: dict, reply: str, waiting: bool, intent: str | None) -> list[str]:
    """回傳沒通過的期望（空 = 通過）。"""
    fails = [f"缺少「{w}」" for w in turn.get("contains", []) if w not in reply]
    fails += [f"不應出現「{w}」" for w in turn.get("not_contains", []) if w in reply]
    if "waiting" in turn and turn["waiting"] != waiting:
        fails.append(f"waiting 應為 {turn['waiting']}，實際 {waiting}")
    if "intent" in turn and turn["intent"] != intent:
        fails.append(f"意圖應為 {turn['intent']}，實際 {intent}")
    return fails


def run(assistant, scenarios: list[dict]) -> dict:
    turns, latencies = [], []
    for sc in scenarios:
        tid = f"eval-{sc['name']}"
        for turn in sc["turns"]:
            t0 = time.perf_counter()
            reply = assistant.send(tid, turn["user"])
            ms = (time.perf_counter() - t0) * 1000
            latencies.append(ms)
            intent = assistant.state(tid).get("nlu", {}).get("intent")
            fails = check(turn, reply, assistant.waiting(tid), intent)
            turns.append({"scenario": sc["name"], "user": turn["user"], "ms": round(ms), "fails": fails,
                          "reply": reply[:120]})
    passed = sum(not t["fails"] for t in turns)
    return {"turns": turns, "pass_rate": passed / len(turns), "passed": passed, "total": len(turns),
            "p50_ms": round(statistics.median(latencies)), "p95_ms": round(percentile(latencies, 95))}


def percentile(xs: list[float], p: float) -> float:
    """最近秩法：排序後取第 ceil(p/100 × n) 個（不做內插，樣本少時比較直觀）。"""
    if not xs:
        raise ValueError("percentile() 需要至少一個值")
    s = sorted(xs)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def load(path: str | Path = SCENARIOS) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
