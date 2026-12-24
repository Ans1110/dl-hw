"""用真正的助理（BERT + 知識庫 + qwen2.5:7b）跑腳本化對話評估。

uv run python scripts/eval_conversations.py
"""
from collections import defaultdict

from travel_assistant.agent.factory import build_assistant
from travel_assistant.evaluation.conversations import load, percentile, run


def main():
    node_ms = defaultdict(list)
    a = build_assistant()
    a.deps.on_event = lambda e: node_ms[e["node"]].append(e["ms"])     # 收集每個節點的耗時
    a.send("warmup", "你好")                          # 第一次呼叫 Ollama 要載入模型，不算進延遲
    node_ms.clear()
    r = run(a, load())
    for t in r["turns"]:
        mark = "✓" if not t["fails"] else "✗ " + "；".join(t["fails"])
        print(f"[{t['scenario']}] {t['user']}  ({t['ms']} ms)  {mark}")
    print(f"\n通過 {r['passed']}/{r['total']}（{r['pass_rate']:.0%}）  延遲 p50 {r['p50_ms']} ms  p95 {r['p95_ms']} ms")
    print("各節點耗時（ms）：")
    for node, xs in sorted(node_ms.items(), key=lambda kv: -max(kv[1])):
        print(f"  {node:10s} n={len(xs):2d}  p50 {percentile(xs, 50):7.0f}  max {max(xs):7.0f}")


if __name__ == "__main__":
    main()
