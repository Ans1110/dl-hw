"""檢索評估：recall@k、MRR，以及守門門檻的選擇。"""
from pathlib import Path

EVAL_PATH = Path("data/kb/eval_queries.tsv")


def load_eval(path: str | Path = EVAL_PATH) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        q, city, gold = line.split("\t")
        rows.append({"query": q, "city": None if city == "-" else city,
                     "gold": None if gold == "answerable=no" else set(gold.split("|"))})
    return rows


def rank_of(names: list[str], gold: set[str]) -> int | None:
    """第一個正確答案的名次（從 1 開始）；沒有就 None。"""
    return next((i + 1 for i, n in enumerate(names) if n in gold), None)


def retrieval_metrics(ranks: list[int | None], k: int = 5) -> dict:
    n = len(ranks)
    return {"recall@1": sum(r == 1 for r in ranks) / n,
            f"recall@{k}": sum(r is not None and r <= k for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks if r) / n}


def best_threshold(pos: list[float], neg: list[float]) -> tuple[float, float]:
    """在「該回答的」最高分 pos 和「不該回答的」最高分 neg 之間找門檻，最大化正確率。
    回傳 (門檻, 正確率)。同分時取比較低的門檻（寧可多回答，搭配「依據資料回答」的提示）。"""
    n = len(pos) + len(neg)
    if n == 0:
        return 0.0, 0.0
    best = (0.0, -1.0)
    for t in sorted(set(pos) | set(neg)):                     # 由低到高：同分時保留先找到的（比較低的）門檻
        acc = (sum(p >= t for p in pos) + sum(x < t for x in neg)) / n
        if acc > best[1]:
            best = (t, acc)
    return best
