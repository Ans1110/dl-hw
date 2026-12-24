"""M2 任務 2：訓練資料（模板、LLM 改寫的檢查）與 token 標籤對齊。"""
from transformers import AutoTokenizer

from travel_assistant.nlu.evaluate import load_human_test, span_f1
from travel_assistant.nlu.generate import generate
from travel_assistant.nlu.model import BASE_MODEL, align_tags, prep, tags_to_spans
from travel_assistant.nlu.paraphrase import valid_template
from travel_assistant.nlu.schema import INTENTS, TAGS, char_bio, parse_annotated


def test_parse_annotated_and_bio():
    ex = parse_annotated("從[台北](FROM)去[台南](TO)玩", "plan_trip")
    assert ex.text == "從台北去台南玩" and ex.spans == [(1, 3, "FROM"), (4, 6, "TO")]
    assert char_bio(ex) == ["O", "B-FROM", "I-FROM", "O", "B-TO", "I-TO", "O"]


def test_generate_is_deterministic_and_covers_all_intents():
    a, b = generate(50, seed=1), generate(50, seed=1)
    assert [e.text for e in a] == [e.text for e in b]
    assert {e.intent for e in a} == set(INTENTS)
    for e in a:                                       # 每個 span 都在句子範圍內
        assert all(0 <= s < t <= len(e.text) for s, t, _ in e.spans)


def test_human_test_set_has_no_template_overlap():
    train = {e.text for e in generate(200)}
    test = load_human_test()
    assert len(test) >= 100
    overlap = [e.text for e in test if e.text in train]
    assert len(overlap) <= 8, overlap                 # 極短的句子（「你好」）難免重複，句型句不可以


def test_valid_template():
    o = "{DATE}想從{FROM}去{TO}玩{DUR}"
    assert valid_template(o, "想在{DATE}從{FROM}去{TO}玩{DUR}")
    assert not valid_template(o, o)                                  # 沒改
    assert not valid_template(o, "{DATE}從{FROM}去{TO}")              # 少了佔位符
    assert not valid_template(o, "{DATE}去{TO}玩{DUR}，{DATE}出發{FROM}")   # 重複
    assert not valid_template(o, "{DATE}從{FROM}去{TO}玩{DUR}天")     # 「三天兩夜天」
    assert not valid_template("推薦{TO}的{PREF}", "推薦給你{TO}的{PREF}")   # 助理口吻


def test_alignment_with_digits_and_english():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    for ann in ["[1/20](DATE)開始，[台南](TO)[五天四夜](DUR)", "預算[3000元](BUDGET)去[台北101](SPOT)",
                "[OK](X)沒問題".replace("[OK](X)", "OK")]:
        ex = parse_annotated(ann, "plan_trip")
        enc = tok(prep(ex.text), return_offsets_mapping=True)
        assert tok.unk_token_id not in enc["input_ids"]                # OK 不可以變成 [UNK]
        ids = align_tags(ex, enc["offset_mapping"])
        assert ids[0] == -100 and ids[-1] == -100                     # [CLS]、[SEP]
        assert tags_to_spans(ex.text, enc["offset_mapping"], [max(i, 0) for i in ids]) == ex.spans


def test_tags_to_spans_tolerates_bad_bio():
    offs = [(0, 0), (0, 1), (1, 2), (2, 3), (0, 0)]
    ids = [0, TAGS.index("I-TO"), TAGS.index("I-TO"), TAGS.index("B-DATE"), 0]   # I- 開頭也要能接受
    assert tags_to_spans("台南今", offs, ids) == [(0, 2, "TO"), (2, 3, "DATE")]


def test_span_f1():
    r = span_f1([[(0, 2, "TO")], [(1, 3, "FROM")]], [[(0, 2, "TO")], [(1, 2, "FROM")]])
    assert round(r["f1"], 3) == 0.5 and r["missed_by_label"] == {"FROM": 1}
