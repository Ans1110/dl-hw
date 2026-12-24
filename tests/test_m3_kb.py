"""M3 任務 2～5：知識庫。用假的 embedder（關鍵字 → 固定向量）測試過濾、合併、守門邏輯，不需要下載模型。"""
import numpy as np
import pytest

from travel_assistant.kb.evaluate import best_threshold, rank_of, retrieval_metrics
from travel_assistant.kb.index import KnowledgeBase, bigrams, doc_chunks, doc_text, rrf
from travel_assistant.models import Attraction

KEYS = ["古蹟", "夜市", "博物館", "海"]


class FakeEmbedder:
    """文字裡出現哪些關鍵字，向量的那幾維就是 1（再正規化）。"""
    def encode(self, texts, normalize_embeddings=True, **_):
        out = []
        for t in texts:
            v = np.array([1.0 if k in t else 0.0 for k in KEYS] + [0.01])
            out.append(v / np.linalg.norm(v))
        return np.array(out)


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores

    def predict(self, pairs, **_):
        return [self.scores.get(doc.split("。")[0], 0.0) for _, doc in pairs]


def A(name, city, desc, classes=()):
    return Attraction(id=name, name=name, city=city, lat=0, lon=0, description=desc, classes=list(classes))


ITEMS = [A("赤崁樓", "台南", "古蹟", ["文化資產類"]), A("花園夜市", "台南", "夜市", ["商圈商店類"]),
         A("故宮", "台北", "博物館", ["藝文場館類"]), A("士林夜市", "台北", "夜市", ["商圈商店類"]),
         A("七星潭", "花蓮", "海")]


def kb(**kw):
    return KnowledgeBase.build(ITEMS, FakeEmbedder(), **kw)


def test_doc_text_puts_name_and_place_first():
    t = doc_text(A("赤崁樓", "台南", "很長的描述" * 100, ["文化資產類"]))
    assert t.startswith("赤崁樓。台南。文化資產類。") and len(t) < 330


def test_doc_chunks_repeat_the_name():
    a = A("故宮", "台北", "第一句很長很長。" * 10 + "翠玉白菜在這裡。")
    chunks = doc_chunks(a, chunk_chars=30)
    assert len(chunks) > 2 and all(c.startswith("故宮。台北") for c in chunks)
    assert any("翠玉白菜" in c for c in chunks)


def test_filter_before_topk():
    hits = kb().search("夜市", k=1, city="台南")
    assert [a.name for a, _ in hits] == ["花園夜市"]          # 先過濾城市才取 top-1
    assert kb().search("夜市", k=3, city="高雄") == []


def test_class_filter():
    assert [a.name for a, _ in kb().search("夜市", k=5, classes=["藝文場館類"])] == ["故宮"]


def test_chunked_index_scores_by_best_chunk():
    items = [A("故宮", "台北", "宮殿建築。" * 20 + "博物館展品。"), A("士林夜市", "台北", "夜市")]
    k = KnowledgeBase.build(items, FakeEmbedder(), chunk_chars=30)
    assert len(k.vectors) > len(items)
    assert k.search("博物館", k=1)[0][0].name == "故宮"


def test_save_load(tmp_path):
    k = kb(chunk_chars=30)
    k.save(tmp_path)
    k2 = KnowledgeBase.load(tmp_path, FakeEmbedder())
    assert [a.name for a in k2.items] == [a.name for a in ITEMS] and (k2.owners == k.owners).all()


def test_bigrams_and_rrf():
    assert bigrams("翠玉 白菜!") == ["翠玉", "玉白", "白菜"]
    assert rrf([[1, 2, 3], [3, 1]]) == [1, 3, 2]


def test_retrieve_gate():
    k = kb()
    k.reranker = FakeReranker({"花園夜市": 0.9, "赤崁樓": 0.05})
    assert [a.name for a, _ in k.retrieve("夜市", city="台南", threshold=0.1)] == ["花園夜市"]
    k.reranker = FakeReranker({})                              # 全部低於門檻
    assert k.retrieve("滑雪場", city="台南", threshold=0.1) == []


def test_metrics_and_threshold():
    assert rank_of(["a", "b", "c"], {"c", "x"}) == 3 and rank_of(["a"], {"z"}) is None
    m = retrieval_metrics([1, 3, None, 2], k=2)
    assert m["recall@1"] == 0.25 and m["recall@2"] == 0.5 and round(m["mrr"], 3) == round((1 + 1 / 3 + 1 / 2) / 4, 3)
    assert best_threshold([0.9, 0.8, 0.3], [0.1, 0.35]) == (0.3, 0.8)    # 0.3 和 0.8 都是 4/5 對：同分取低的


@pytest.mark.slow
def test_real_kb_finds_jade_cabbage():
    """需要 scripts/build_attractions.py 產生的資料，並下載 bge 模型。"""
    from travel_assistant.data.attractions import load_jsonl
    from travel_assistant.kb.index import load_models
    emb, rr = load_models()
    k = KnowledgeBase.build([a for a in load_jsonl() if a.city == "台北"], emb, reranker=rr)
    hits = k.retrieve("看翠玉白菜", city="台北")
    assert hits and hits[0][0].name == "國立故宮博物院"
    assert k.retrieve("可以滑雪的雪場", city="台北") == []


class CountingReranker(FakeReranker):
    def __init__(self, scores):
        super().__init__(scores)
        self.calls = 0

    def predict(self, pairs, **kw):
        self.calls += 1
        return super().predict(pairs, **kw)


def test_retrieve_many_matches_retrieve_with_one_call():
    from travel_assistant.kb.index import retrieve_many
    k = kb()
    k.reranker = CountingReranker({"花園夜市": 0.9, "赤崁樓": 0.6, "士林夜市": 0.8, "故宮": 0.05})
    queries = ["夜市", "古蹟", "博物館"]
    one_by_one = [k.retrieve(q, k=2, city=None, threshold=0.1) for q in queries]
    k.reranker.calls = 0
    batched = retrieve_many(k, queries, k=2, city=None, threshold=0.1)
    assert k.reranker.calls == 1
    assert [[a.name for a, _ in r] for r in batched] == [[a.name for a, _ in r] for r in one_by_one]
