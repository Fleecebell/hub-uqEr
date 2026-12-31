"""week6 BERT 标题分类的独立推理适配器。"""
from __future__ import annotations

import threading
from functools import lru_cache

import torch
import torch.nn as nn
import config

LABELS = ["故事", "文化", "娱乐", "体育", "财经", "房产", "汽车", "教育", "科技",
          "军事", "旅游", "国际", "证券", "农业", "电竞"]
GROUP_MAP = {
    "财经": "金融", "证券": "金融", "房产": "金融",
    "科技": "产业", "汽车": "产业", "农业": "产业",
    "国际": "宏观", "军事": "宏观",
    "教育": "噪音", "娱乐": "噪音", "体育": "噪音", "电竞": "噪音",
    "文化": "噪音", "故事": "噪音", "旅游": "噪音",
}
RELEVANT_GROUPS = {"金融", "产业"}


class BertTitleClassifier(nn.Module):
    def __init__(self, model_dir: str, num_labels: int = 15, pool: str = "cls", dropout: float = 0.1):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(model_dir)
        self.pool = pool
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        hs = out.last_hidden_state
        if self.pool == "cls":
            vec = hs[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).float()
            if self.pool == "mean":
                vec = (hs * m).sum(1) / m.sum(1).clamp(min=1e-9)
            else:
                vec = hs.masked_fill(m == 0, -1e9).max(1).values
        return self.classifier(self.dropout(vec))


class TitleClassifier:
    def __init__(self, ckpt=config.W6_CKPT, bert_dir=config.W6_BERT_DIR):
        ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        self.pool = ck.get("pool", "cls")
        self.val_acc = ck.get("val_acc")
        self.val_macro_f1 = ck.get("val_macro_f1")
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(bert_dir))
        self.model = BertTitleClassifier(str(bert_dir), num_labels=len(LABELS), pool=self.pool)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.lock = threading.Lock()

    def classify(self, title: str, conf_threshold: float = 0.8) -> dict:
        title = (title or "").strip()
        if not title:
            raise ValueError("title 不能为空")
        with self.lock, torch.inference_mode():
            enc = self.tok(title, truncation=True, max_length=64, padding=True, return_tensors="pt")
            logits = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            prob = torch.softmax(logits.float(), dim=-1)[0].numpy()
        idx = int(prob.argmax())
        label = LABELS[idx]
        group = GROUP_MAP[label]
        relevant = group in RELEVANT_GROUPS
        conf = float(prob[idx])
        queue = "drop" if not relevant else ("review" if conf < conf_threshold else "research")
        return {"topic": group, "sub_topic": label, "relevant": relevant,
                "confidence": round(conf, 4), "queue": queue,
                "model": "week6-bert-cls", "backend": "bert", "threshold": conf_threshold}


@lru_cache(maxsize=1)
def get_classifier() -> TitleClassifier:
    return TitleClassifier()


def classify_title(title: str, conf_threshold: float = 0.8) -> dict:
    return get_classifier().classify(title, conf_threshold=conf_threshold)
