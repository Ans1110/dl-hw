"""用本機 LLM 擴充 NLU 訓練資料，輸出候選檔給人工檢查。

uv run python scripts/augment_nlu.py          # 約 5～8 分鐘（qwen2.5:7b）
→ data/nlu/llm_candidates.json：檢查後刪掉不合格的，存成 data/nlu/llm_augmented.json
"""
import json
import time
from pathlib import Path

from travel_assistant.llm import get_chat_model
from travel_assistant.nlu.generate import TEMPLATES
from travel_assistant.nlu.paraphrase import expand_no_slot, paraphrase_template

NO_SLOT = ("chitchat", "confirm", "out_of_scope")


def main():
    model = get_chat_model(temperature=0.8)        # 要多樣性，所以溫度 > 0
    t0, out = time.time(), {"templates": {}, "no_slot": {}}
    for intent, temps in TEMPLATES.items():
        if intent in NO_SLOT:
            got: list[str] = []
            for _ in range(3):                     # 問三次，每次 20 句
                got += [s for s in expand_no_slot(model, intent, temps + got[-10:], k=20) if s not in got]
            out["no_slot"][intent] = got
        else:
            out["templates"][intent] = [p for t in temps for p in paraphrase_template(model, t, k=5)]
        n = len(out["no_slot"].get(intent) or out["templates"].get(intent))
        print(f"{intent:16s} {n:4d} 句候選  ({time.time() - t0:.0f}s)", flush=True)
    path = Path("data/nlu/llm_candidates.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("寫入", path)


if __name__ == "__main__":
    main()
