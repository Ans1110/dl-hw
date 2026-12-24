"""意圖 + 槽位的聯合模型：一個 BERT 編碼器、兩個輸出頭。

- 意圖頭：[CLS] 向量 → 8 類
- 槽位頭：每個 token 的向量 → BIO 標籤（19 類）
一次前向傳播同時得到兩個結果，比兩個獨立模型快一倍（對話系統每一句都要跑）。
"""
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
import transformers
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from travel_assistant.nlu.schema import INTENTS, TAGS, Example, char_bio

transformers.logging.set_verbosity_error()      # 載入 BertModel 時的「UNEXPECTED keys」報告：預訓練頭沒用到，正常
transformers.utils.logging.disable_progress_bar()

BASE_MODEL = "bert-base-chinese"
MAX_LEN = 64


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class JointBert(nn.Module):
    def __init__(self, base: str = BASE_MODEL, n_intents: int = len(INTENTS), n_tags: int = len(TAGS),
                 dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base)
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(h, n_intents)
        self.slot_head = nn.Linear(h, n_tags)

    def forward(self, input_ids, attention_mask, intent_labels=None, tag_labels=None, slot_weight: float = 1.0):
        hidden = self.dropout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        intent_logits = self.intent_head(hidden[:, 0])          # [CLS]
        tag_logits = self.slot_head(hidden)
        loss = None
        if intent_labels is not None:
            loss = F.cross_entropy(intent_logits, intent_labels)
        if tag_labels is not None:
            slot_loss = F.cross_entropy(tag_logits.reshape(-1, tag_logits.size(-1)), tag_labels.reshape(-1),
                                        ignore_index=-100)
            loss = slot_weight * slot_loss if loss is None else loss + slot_weight * slot_loss
        return loss, intent_logits, tag_logits


def align_tags(ex: Example, offsets: list[tuple[int, int]]) -> list[int]:
    """字元級 BIO → token 級標籤 id。

    bert-base-chinese 大多一個中文字一個 token，但數字、英文會合併（「2026」可能是一個 token），
    所以用 offset_mapping：每個 token 取它「第一個字元」的標籤。特殊 token（[CLS]、[SEP]、padding）
    的 offset 是 (0, 0)，標成 -100（計算 loss 時忽略）。
    """
    bio = char_bio(ex)
    return [-100 if s == e else TAGS.index(bio[s]) for s, e in offsets]


def tags_to_spans(text: str, offsets: list[tuple[int, int]], tag_ids: list[int]) -> list[tuple[int, int, str]]:
    """token 級預測 → 字元級 (開始, 結束, 標籤)。I- 接在不同標籤後面時當成新的開始（容錯）。"""
    spans: list[list] = []
    cur = None
    for (s, e), tid in zip(offsets, tag_ids):
        if s == e:                                  # [CLS]、[SEP]、padding
            continue
        tag = TAGS[tid]
        if tag == "O":
            cur = None
            continue
        prefix, lab = tag.split("-", 1)
        if prefix == "I" and cur is not None and cur[2] == lab:
            cur[1] = e
        else:
            cur = [s, e, lab]
            spans.append(cur)
    return [tuple(x) for x in spans]


def prep(text: str) -> str:
    """bert-base-chinese 的詞表是小寫，但 transformers 5 載入的 tokenizer 不會自動轉小寫：
    「OK」「iPhone」會變成 [UNK]。先轉小寫（ASCII 轉小寫長度不變，offset 仍然對得上原句）。"""
    return text.lower()


class Encoded:
    def __init__(self, tok, examples: list[Example]):
        enc = tok([prep(e.text) for e in examples], truncation=True, max_length=MAX_LEN, padding=True,
                  return_offsets_mapping=True, return_tensors="pt")
        self.input_ids, self.attention_mask = enc["input_ids"], enc["attention_mask"]
        offsets = enc["offset_mapping"].tolist()
        self.intents = torch.tensor([INTENTS.index(e.intent) for e in examples])
        self.tags = torch.tensor([align_tags(e, [tuple(o) for o in off]) for e, off in zip(examples, offsets)])

    def __len__(self):
        return len(self.intents)


def train(examples: list[Example], out_dir: str | Path, *, epochs: int = 4, lr: float = 5e-5, batch_size: int = 32,
          seed: int = 0, device: torch.device | None = None, log=print) -> "NLUModel":
    random.seed(seed)
    torch.manual_seed(seed)
    device = device or get_device()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = JointBert().to(device)
    data = Encoded(tok, examples)
    steps = epochs * math.ceil(len(data) / batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm, total = torch.randperm(len(data)), 0.0
        for i in range(0, len(data), batch_size):
            idx = perm[i:i + batch_size]
            loss, *_ = model(data.input_ids[idx].to(device), data.attention_mask[idx].to(device),
                             data.intents[idx].to(device), data.tags[idx].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        log(f"epoch {ep + 1}/{epochs}  loss {total / len(data):.4f}  ({time.time() - t0:.0f}s)")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "joint_bert.pt")
    tok.save_pretrained(out)
    (out / "labels.json").write_text(json.dumps({"intents": INTENTS, "tags": TAGS, "base": BASE_MODEL},
                                                ensure_ascii=False), encoding="utf-8")
    return NLUModel(model.eval(), tok, device)


class NLUModel:
    """推論用：predict(texts) → [(意圖, 信心, 槽位 spans)]。"""

    def __init__(self, model: JointBert, tok, device: torch.device):
        self.model, self.tok, self.device = model, tok, device

    @classmethod
    def load(cls, path: str | Path, device: torch.device | None = None) -> "NLUModel":
        path = Path(path)
        labels = json.loads((path / "labels.json").read_text(encoding="utf-8"))
        assert labels["intents"] == INTENTS and labels["tags"] == TAGS, "標籤和程式不一致，請重新訓練"
        device = device or get_device()
        model = JointBert(labels["base"])
        model.load_state_dict(torch.load(path / "joint_bert.pt", map_location="cpu"))
        return cls(model.to(device).eval(), AutoTokenizer.from_pretrained(path), device)

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[tuple[str, float, list[tuple[int, int, str]]]]:
        enc = self.tok([prep(t) for t in texts], truncation=True, max_length=MAX_LEN, padding=True, return_offsets_mapping=True,
                       return_tensors="pt")
        _, il, tl = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
        probs = il.softmax(-1).cpu()
        tag_ids = tl.argmax(-1).cpu().tolist()
        out = []
        for i, text in enumerate(texts):
            conf, k = probs[i].max(0)
            offs = [tuple(o) for o in enc["offset_mapping"][i].tolist()]
            out.append((INTENTS[k], float(conf), tags_to_spans(text, offs, tag_ids[i])))
        return out
