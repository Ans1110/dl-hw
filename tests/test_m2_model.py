"""M2 任務 5：JointBert 的前向傳播與 loss。用一個隨機初始化的迷你 BERT（不用下載），只檢查形狀與 loss 的定義。"""
import torch
import torch.nn.functional as F
from transformers import BertConfig, BertModel

from travel_assistant.nlu.model import JointBert


def tiny_bert(tmp_path):
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=32)
    BertModel(cfg).save_pretrained(tmp_path)
    return JointBert(str(tmp_path), n_intents=3, n_tags=5, dropout=0.0)


def test_shapes(tmp_path):
    m = tiny_bert(tmp_path)
    ids = torch.randint(1, 50, (2, 7))
    loss, il, tl = m(ids, torch.ones_like(ids))
    assert loss is None and il.shape == (2, 3) and tl.shape == (2, 7, 5)


def test_loss_is_sum_of_two_cross_entropies(tmp_path):
    m = tiny_bert(tmp_path)
    ids = torch.randint(1, 50, (2, 4))
    intents = torch.tensor([0, 2])
    tags = torch.tensor([[-100, 1, 2, -100], [-100, 0, 4, -100]])          # -100：[CLS]、[SEP] 不算
    loss, il, tl = m(ids, torch.ones_like(ids), intents, tags)
    expected = F.cross_entropy(il, intents) + F.cross_entropy(tl.reshape(-1, 5), tags.reshape(-1), ignore_index=-100)
    assert torch.allclose(loss, expected)
    loss2, *_ = m(ids, torch.ones_like(ids), intents, tags, slot_weight=0.0)
    assert torch.allclose(loss2, F.cross_entropy(il, intents))


def test_intent_uses_cls_token(tmp_path):
    m = tiny_bert(tmp_path)
    ids = torch.randint(1, 50, (1, 6))
    _, il, _ = m(ids, torch.ones_like(ids))
    hidden = m.encoder(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
    assert torch.allclose(il, m.intent_head(hidden[:, 0]))
