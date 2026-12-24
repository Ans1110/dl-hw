"""建立景點知識庫並評估檢索（第一次會下載 bge-small-zh 與 bge-reranker-base）。

uv run python scripts/eval_kb.py
"""
import sys
import time

from travel_assistant.config import get_settings
from travel_assistant.data.attractions import load_jsonl
from travel_assistant.kb.evaluate import best_threshold, load_eval, rank_of, retrieval_metrics
from travel_assistant.kb.index import CANDIDATES, KnowledgeBase, load_models


def main():
    embedder, reranker = load_models()
    chunk = int(sys.argv[1]) if len(sys.argv) > 1 else None          # 例如 150：切段
    folder = get_settings().model_dir / (f"kb_chunk{chunk}" if chunk else "kb")
    t0 = time.time()
    if (folder / "vectors.npy").exists():
        kb = KnowledgeBase.load(folder, embedder, reranker)
    else:
        kb = KnowledgeBase.build(load_jsonl(), embedder, reranker=reranker, chunk_chars=chunk)
        kb.save(folder)
    print(f"知識庫 {len(kb.items)} 個景點，向量 {kb.vectors.shape}（{time.time() - t0:.0f}s）")

    rows = load_eval()
    answerable = [r for r in rows if r["gold"]]
    setups = [("向量、不過濾城市", False, kb.search, False), ("向量 + 城市過濾", True, kb.search, False),
              ("BM25 + 城市過濾", True, kb.keyword_search, False), ("混合 + 城市過濾", True, kb.hybrid_search, False),
              ("向量 + 城市 + rerank", True, kb.search, True), ("混合 + 城市 + rerank", True, kb.hybrid_search, True)]
    for name, use_city, search, use_rerank in setups:
        t0, ranks = time.time(), []
        for r in answerable:
            city = r["city"] if use_city else None
            hits = kb.rerank(r["query"], search(r["query"], CANDIDATES, city), 5) if use_rerank \
                else search(r["query"], 5, city)
            ranks.append(rank_of([a.name for a, _ in hits], r["gold"]))
        m = retrieval_metrics(ranks)
        ms = (time.time() - t0) / len(answerable) * 1000
        print(f"{name:18s} recall@1 {m['recall@1']:.2f}  recall@5 {m['recall@5']:.2f}  MRR {m['mrr']:.2f}"
              f"  （每題 {ms:.0f} ms）")
        if use_rerank and search == kb.hybrid_search:
            for r, rk in zip(answerable, ranks):
                if rk != 1:
                    top = kb.rerank(r["query"], kb.hybrid_search(r["query"], CANDIDATES, r["city"]), 1)
                    print(f"    沒排第一：{r['query']}（{r['city']}）→ 第 {rk} 名，第一名是「{top[0][0].name}」")

    top_score = lambda r: kb.rerank(r["query"], kb.hybrid_search(r["query"], CANDIDATES, r["city"]), 1)[0][1]
    pos = [top_score(r) for r in answerable]
    neg = [top_score(r) for r in rows if not r["gold"]]
    print("該回答的最高分：", " ".join(f"{s:.2f}" for s in sorted(pos)))
    print("不該回答的最高分：", " ".join(f"{s:.2f}" for s in sorted(neg)))
    t, acc = best_threshold(pos, neg)
    print(f"建議門檻 {t:.2f}（守門正確率 {acc:.2f}）")


if __name__ == "__main__":
    main()
