"""景點知識庫：bge-small-zh 向量檢索 + 城市/類型過濾 + bge-reranker 重排與守門。"""
from pathlib import Path

import numpy as np

from travel_assistant.models import Attraction

EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
QUERY_PROMPT = "為這個句子生成表示以用於檢索相關文章："      # bge 中文模型：查詢要加這段指令，文件不用
GATE = 0.08        # rerank 分數門檻：scripts/eval_kb.py 在評估集上選出（守門正確率 0.98）
CANDIDATES = 10    # 送進 reranker 的候選數：實測 10 和 20 的召回率一樣，延遲少一半


def doc_text(a: Attraction, max_desc: int = 300) -> str:
    """一個景點 → 要被向量化的文字：名稱、地點、類型放前面（最重要的訊號），描述截斷。"""
    where = f"{a.city}{a.town}"
    kinds = "、".join(a.classes)
    return f"{a.name}。{where}。{kinds}。{a.description[:max_desc]}"


def doc_chunks(a: Attraction, chunk_chars: int = 150) -> list[str]:
    """長描述切成多段，每段前面都加上名稱與地點（不然「翠玉白菜」那段不知道是哪個景點）。
    依句號切，累積到 chunk_chars 字就成為一段。"""
    head = f"{a.name}。{a.city}{a.town}。{'、'.join(a.classes)}。"
    sentences = [x + "。" for x in a.description.split("。") if x.strip()]
    chunks, cur = [], ""
    for sent in sentences:
        if cur and len(cur) + len(sent) > chunk_chars:
            chunks.append(cur)
            cur = ""
        cur += sent
    if cur:
        chunks.append(cur)
    return [head + c for c in chunks] or [head]


def bigrams(text: str) -> list[str]:
    """中文 BM25 的簡單斷詞：字元 bigram（「翠玉白菜」→ 翠玉、玉白、白菜）。不需要斷詞詞典，專有名詞也切得到。"""
    t = "".join(ch for ch in text if ch.isalnum())
    return [t] if len(t) == 1 else [t[i:i + 2] for i in range(len(t) - 1)]


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion：每個列表裡第 r 名得 1/(k+r) 分，加總後排序。"""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for r, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + r)
    return sorted(scores, key=lambda i: -scores[i])          # sorted 是穩定排序：同分時先出現的在前


class KnowledgeBase:
    """vectors[i] 屬於 items[owners[i]]。不切段時一個景點一個向量（owners = 0..n-1）；
    切段時一個景點有多個向量，景點的分數取它所有段落的最高分。"""

    def __init__(self, items: list[Attraction], vectors: np.ndarray, embedder=None, reranker=None,
                 owners: np.ndarray | None = None):
        self.owners = np.arange(len(items)) if owners is None else np.asarray(owners)
        assert len(self.owners) == len(vectors)
        self.items, self.vectors = items, vectors.astype(np.float32)
        self.embedder, self.reranker = embedder, reranker
        self._bm25 = None

    # ---------- 建立與存檔 ----------

    @classmethod
    def build(cls, items: list[Attraction], embedder, batch_size: int = 64, reranker=None,
              chunk_chars: int | None = None) -> "KnowledgeBase":
        if chunk_chars is None:
            texts, owners = [doc_text(a) for a in items], list(range(len(items)))
        else:
            texts, owners = [], []
            for i, a in enumerate(items):
                for c in doc_chunks(a, chunk_chars):
                    texts.append(c)
                    owners.append(i)
        vecs = embedder.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        return cls(items, np.asarray(vecs), embedder, reranker, np.asarray(owners))

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        np.save(folder / "owners.npy", self.owners)
        (folder / "items.jsonl").write_text("\n".join(a.model_dump_json() for a in self.items), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path, embedder=None, reranker=None) -> "KnowledgeBase":
        folder = Path(folder)
        items = [Attraction.model_validate_json(l)
                 for l in (folder / "items.jsonl").read_text(encoding="utf-8").splitlines() if l]
        owners = np.load(folder / "owners.npy") if (folder / "owners.npy").exists() else None
        return cls(items, np.load(folder / "vectors.npy"), embedder, reranker, owners)

    # ---------- 檢索 ----------

    def embed_query(self, query: str) -> np.ndarray:
        return np.asarray(self.embedder.encode([QUERY_PROMPT + query], normalize_embeddings=True))[0]

    def search(self, query: str, k: int = 10, city: str | None = None,
               classes: list[str] | None = None) -> list[tuple[Attraction, float]]:
        """向量檢索。過濾條件在取 top-k「之前」套用（先過濾再排序）：
        如果先取全庫 top-10 再過濾城市，很可能一個都不剩。"""
        if not self.items:
            return []
        sims = self.vectors @ self.embed_query(query)
        scores = np.full(len(self.items), -np.inf)
        np.maximum.at(scores, self.owners, sims)                  # 切段時：景點分數 = 最佳段落
        want = set(classes or [])
        keep = np.array([(city is None or a.city == city) and (not want or bool(want & set(a.classes)))
                         for a in self.items])
        scores = np.where(keep, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [(self.items[i], float(scores[i])) for i in top if np.isfinite(scores[i])]

    def find(self, name: str, city: str | None = None) -> Attraction | None:
        """用名稱找景點（使用者說「赤崁樓」「故宮」）：完全相同 → 名稱包含 → 檢索第一名且分數過門檻。"""
        pool = [a for a in self.items if city is None or a.city == city]
        exact = [a for a in pool if a.name == name]
        if exact:
            return exact[0]
        part = sorted((a for a in pool if name in a.name), key=lambda a: len(a.name))
        if part:
            return part[0]
        hits = self.retrieve(name, k=1, city=city) if self.reranker is not None else []
        return hits[0][0] if hits else None

    def keyword_search(self, query: str, k: int = 10, city: str | None = None) -> list[tuple[Attraction, float]]:
        """BM25（字元 bigram）：補向量檢索的弱點——罕見的專有名詞（翠玉白菜、悲情城市）。"""
        from rank_bm25 import BM25Okapi
        if self._bm25 is None:
            self._bm25 = BM25Okapi([bigrams(doc_text(a, 1000)) for a in self.items])
        scores = self._bm25.get_scores(bigrams(query))
        if city:
            scores = np.where([a.city == city for a in self.items], scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [(self.items[i], float(scores[i])) for i in top if np.isfinite(scores[i]) and scores[i] > 0]

    def hybrid_search(self, query: str, k: int = 10, city: str | None = None,
                      classes: list[str] | None = None) -> list[tuple[Attraction, float]]:
        """向量 + BM25，用 RRF 合併名次（兩種分數的尺度不同，不能直接相加）。"""
        dense = self.search(query, k * 2, city, classes)
        sparse = self.keyword_search(query, k * 2, city)
        if classes:
            want = set(classes)
            sparse = [h for h in sparse if want & set(h[0].classes)]
        pos = {id(a): a for a, _ in dense + sparse}
        fused = rrf([[id(a) for a, _ in dense], [id(a) for a, _ in sparse]])[:k]
        return [(pos[i], 0.0) for i in fused]

    def rerank(self, query: str, hits: list[tuple[Attraction, float]], k: int = 5) -> list[tuple[Attraction, float]]:
        """cross-encoder 重排：查詢和每個景點文字一起進模型，分數比向量相似度準，但慢（每對都要跑一次）。
        回傳的分數是 sigmoid 後的 0～1，可以拿來設門檻。"""
        if not hits:
            return []
        pairs = [(query, doc_text(a)) for a, _ in hits]
        scores = np.asarray(self.reranker.predict(pairs, show_progress_bar=False), dtype=float)
        if scores.min() < 0 or scores.max() > 1:                     # 有些版本回傳 logit
            scores = 1 / (1 + np.exp(-scores))
        order = np.argsort(-scores)[:k]
        return [(hits[i][0], float(scores[i])) for i in order]

    def retrieve(self, query: str, k: int = 5, city: str | None = None, classes: list[str] | None = None,
                 candidates: int = CANDIDATES, threshold: float | None = GATE) -> list[tuple[Attraction, float]]:
        """完整流程：過濾 + 混合檢索取 candidates 筆 → rerank 取 k 筆 → 低於門檻的丟掉。
        全部低於門檻時回傳 []，上層就該回答「知識庫裡沒有相關資料」，而不是硬湊答案。"""
        hits = self.hybrid_search(query, candidates, city, classes)
        if self.reranker is None:
            return hits[:k]
        ranked = self.rerank(query, hits, k)
        return ranked if threshold is None else [(a, s) for a, s in ranked if s >= threshold]


def retrieve_many(kb: "KnowledgeBase", queries: list[str], k: int = 5, city: str | None = None,
                  candidates: int = CANDIDATES, threshold: float | None = GATE) -> list[list[tuple[Attraction, float]]]:
    """retrieve() 的批次版：所有查詢的 (查詢, 景點) 配對一次送進 reranker。
    配對數一樣，但一次大批次比分好幾次小批次快（GPU/MPS 每次呼叫都有固定開銷）。"""
    cands = [kb.hybrid_search(q, candidates, city) for q in queries]
    pairs = [(q, doc_text(a)) for q, hits in zip(queries, cands) for a, _ in hits]
    flat = np.asarray(kb.reranker.predict(pairs, show_progress_bar=False), dtype=float) if pairs else np.array([])
    out, pos = [], 0
    for hits in cands:
        scores = flat[pos:pos + len(hits)]
        pos += len(hits)
        if len(scores) and (scores.min() < 0 or scores.max() > 1):    # 和 rerank() 一樣：logit → sigmoid
            scores = 1 / (1 + np.exp(-scores))
        ranked = [(hits[i][0], float(scores[i])) for i in np.argsort(-scores)[:k]]
        out.append(ranked if threshold is None else [(a, s) for a, s in ranked if s >= threshold])
    return out


def load_models(device: str | None = None):
    """(embedder, reranker)。第一次執行會下載（約 100 MB + 1.1 GB）。"""
    from sentence_transformers import CrossEncoder, SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device=device), CrossEncoder(RERANK_MODEL, device=device)
