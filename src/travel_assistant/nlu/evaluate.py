"""用人工撰寫的測試集評估 NLU：意圖（accuracy、macro-F1）+ 槽位（span 完全相同才算對的 F1）。"""
from collections import Counter
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from travel_assistant.nlu.schema import INTENTS, Example, parse_annotated

TEST_PATH = Path("data/nlu/test_human.tsv")


def load_human_test(path: str | Path = TEST_PATH) -> list[Example]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            intent, ann = line.split("\t", 1)
            rows.append(parse_annotated(ann.strip(), intent, source="human"))
    return rows


def span_f1(gold: list[list[tuple]], pred: list[list[tuple]]) -> dict:
    """span 級的 precision / recall / F1：(開始, 結束, 標籤) 三者都相同才算對（和 seqeval 的嚴格模式相同）。"""
    tp = fp = fn = 0
    per = Counter()
    for g, p in zip(gold, pred):
        g, p = set(map(tuple, g)), set(map(tuple, p))
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
        for s in g - p:
            per[s[2]] += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "missed_by_label": dict(per.most_common())}


def evaluate(predict, examples: list[Example]) -> dict:
    """predict(texts) → [(intent, confidence, spans)]（NLUModel.predict 的格式）。"""
    preds = predict([e.text for e in examples])
    gold_i = [e.intent for e in examples]
    pred_i = [p[0] for p in preds]
    errors = [(e.text, e.intent, p[0], round(p[1], 2)) for e, p in zip(examples, preds) if e.intent != p[0]]
    return {"intent_acc": accuracy_score(gold_i, pred_i),
            "intent_macro_f1": f1_score(gold_i, pred_i, labels=INTENTS, average="macro", zero_division=0),
            "slots": span_f1([e.spans for e in examples], [p[2] for p in preds]),
            "intent_errors": errors}
