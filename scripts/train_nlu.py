"""訓練 NLU 聯合模型並用人工測試集評估。

uv run python scripts/train_nlu.py                   # 模板 + LLM 擴充資料 → models/nlu
uv run python scripts/train_nlu.py --templates-only  # 只用模板（比較用）→ models/nlu_templates_only
"""
import argparse
import json
import time

from travel_assistant.nlu.evaluate import evaluate, load_human_test
from travel_assistant.nlu.generate import generate, load_extra
from travel_assistant.nlu.model import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--n-per-intent", type=int, default=300)
    args = ap.parse_args()

    extra_t, extra_n = ({}, {}) if args.templates_only else load_extra("data/nlu/llm_augmented.json")
    data = generate(args.n_per_intent, seed=0, extra_templates=extra_t, extra_no_slot=extra_n)
    from travel_assistant.config import get_settings
    out = get_settings().model_dir / ("nlu_templates_only" if args.templates_only else "nlu")
    print(f"訓練資料 {len(data)} 句（其中 LLM 擴充 {sum(e.source == 'paraphrase' for e in data)} 句）")

    t0 = time.time()
    model = train(data, out, epochs=args.epochs)
    print(f"訓練 {time.time() - t0:.0f} 秒，存到 {out}")

    r = evaluate(model.predict, load_human_test())
    print(f"人工測試集：意圖 accuracy {r['intent_acc']:.3f}  macro-F1 {r['intent_macro_f1']:.3f}  "
          f"槽位 F1 {r['slots']['f1']:.3f}（P {r['slots']['precision']:.3f} / R {r['slots']['recall']:.3f}）")
    print("沒抽到的槽位：", r["slots"]["missed_by_label"])
    print("意圖錯誤：")
    for text, gold, pred, conf in r["intent_errors"]:
        print(f"  {text}  正確={gold}  預測={pred}（{conf}）")
    (__import__("pathlib").Path(out) / "eval.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
