"""從知識庫挑候選景點：使用者指定的景點 + 每個偏好各查幾個 + 一般熱門查詢補足。"""
from travel_assistant.kb.index import KnowledgeBase, retrieve_many
from travel_assistant.models import Attraction

GENERAL_QUERIES = ["必去的知名景點", "古蹟與歷史建築", "在地老街與小吃", "博物館與展館", "自然風景與公園"]


def gather_candidates(kb: KnowledgeBase, city: str, prefs: list[str], must_visit: list[str],
                      per_query: int = 5) -> tuple[list[Attraction], list[str]]:
    """回傳 (候選景點（相關度高的在前，不重複）, 找不到的指定景點)。"""
    out: list[Attraction] = []
    missing = []
    for name in must_visit:
        a = kb.find(name, city)
        if a is None:
            missing.append(name)
        elif a not in out:
            out.append(a)
    queries = [f"適合{p}的景點" for p in prefs] + GENERAL_QUERIES
    results = retrieve_many(kb, queries, k=per_query, city=city) if getattr(kb, "reranker", None) is not None \
        else [kb.retrieve(q, k=per_query, city=city) for q in queries]
    for hits in results:
        for a, _ in hits:
            if a not in out:
                out.append(a)
    return out, missing
