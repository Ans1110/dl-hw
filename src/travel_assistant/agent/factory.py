from travel_assistant.agent.graph import Assistant, Deps
from travel_assistant.config import Settings, get_settings
from travel_assistant.data.cache import SQLiteCache
from travel_assistant.data.http import DataSourceError
from travel_assistant.llm import get_chat_model


def build_assistant(settings: Settings | None = None) -> Assistant:
    from travel_assistant.data.attractions import load_jsonl
    from travel_assistant.data.places import PlacesClient
    from travel_assistant.data.tdx import TDXClient
    from travel_assistant.kb.index import KnowledgeBase, load_models
    from travel_assistant.nlu.model import NLUModel
    from travel_assistant.nlu.router import NLU

    s = settings or get_settings()
    nlu_dir, kb_dir = s.model_dir / "nlu", s.model_dir / "kb"
    if not (nlu_dir / "joint_bert.pt").exists():
        raise FileNotFoundError(
            f"找不到 NLU 模型 {nlu_dir}，請先執行 uv run python scripts/train_nlu.py"
        )
    llm = get_chat_model(s)
    embedder, reranker = load_models()
    if (kb_dir / "vectors.npy").exists():
        kb = KnowledgeBase.load(kb_dir, embedder, reranker)
    else:
        kb = KnowledgeBase.build(load_jsonl(), embedder, reranker=reranker)
        kb.save(kb_dir)
    cache = SQLiteCache(s.cache_path)
    try:
        tdx = TDXClient(s, cache)
    except DataSourceError:
        tdx = None  # 沒有金鑰：交通用估計值
    try:
        places = PlacesClient(s, cache)
    except DataSourceError:
        places = None  # 沒有金鑰：營業時間用估計值
    return Assistant(
        Deps(
            nlu=NLU(NLUModel.load(nlu_dir), llm), kb=kb, llm=llm, tdx=tdx, places=places
        )
    )
