# -*- coding: utf-8 -*-
"""W8 作业极简验证：1000 条 + CPU + batch=16，确认端到端能跑通"""
import os, sys, time, random, glob
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/Users/really/Downloads/八斗学院资料/week8-文本匹配/code")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score

from common.data import PairDataset, load_jsonl
from common.model import BiEncoder, CrossEncoder

random.seed(42); np.random.seed(42); torch.manual_seed(42)

# 用 CPU 避免 MPS 内存问题
device = torch.device("cpu")
print(f"设备: {device}")

# rbt3 模型
rbt3 = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--hfl--rbt3/snapshots/*"))[0]
print(f"模型: {rbt3}")

# 极小数据 + CPU + batch=8，确保 5 分钟内完成
train_rows = load_jsonl("/Users/really/Downloads/八斗学院资料/week8-文本匹配/code/data/afqmc/train.jsonl")[:500]
eval_rows = load_jsonl("/Users/really/Downloads/八斗学院资料/week8-文本匹配/code/data/afqmc/validation.jsonl")[:300]
print(f"train: {len(train_rows)} | eval: {len(eval_rows)}", flush=True)

tokenizer = BertTokenizer.from_pretrained(rbt3)
train_ds = PairDataset(None, tokenizer, 32, rows=train_rows)
eval_ds = PairDataset(None, tokenizer, 32, rows=eval_rows)
train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
eval_loader = DataLoader(eval_ds, batch_size=8, shuffle=False, num_workers=0)

# BiEncoder
model = BiEncoder(rbt3, pool="mean", dropout=0.1, num_hidden_layers=3).to(device)
print(f"BiEncoder 参数量: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
total_steps = len(train_loader) * 1
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps*0.1), num_training_steps=total_steps)

# 训练 1 epoch，每 10 步打印进度
model.train()
t0 = time.time()
total_loss, n = 0, 0
for step, batch in enumerate(train_loader, 1):
    batch_a = {"input_ids": batch["input_ids_a"], "attention_mask": batch["attention_mask_a"], "token_type_ids": batch["token_type_ids_a"]}
    batch_b = {"input_ids": batch["input_ids_b"], "attention_mask": batch["attention_mask_b"], "token_type_ids": batch["token_type_ids_b"]}
    labels = batch["label"]
    emb_a, emb_b = model(batch_a, batch_b)
    cos_target = labels.float() * 2 - 1
    loss = F.cosine_embedding_loss(emb_a, emb_b, cos_target, margin=0.3)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step(); scheduler.step(); optimizer.zero_grad()
    total_loss += loss.item() * labels.size(0)
    n += labels.size(0)
    if step % 5 == 0 or step == len(train_loader):
        print(f"  step {step}/{len(train_loader)} loss={total_loss/n:.4f} elapsed={time.time()-t0:.0f}s", flush=True)

print(f"训练完成: loss={total_loss/n:.4f} 耗时={time.time()-t0:.0f}s")

# 评测
model.eval()
all_sims, all_labels = [], []
with torch.no_grad():
    for batch in eval_loader:
        batch_a = {"input_ids": batch["input_ids_a"], "attention_mask": batch["attention_mask_a"], "token_type_ids": batch["token_type_ids_a"]}
        batch_b = {"input_ids": batch["input_ids_b"], "attention_mask": batch["attention_mask_b"], "token_type_ids": batch["token_type_ids_b"]}
        emb_a = model.encode(**batch_a)
        emb_b = model.encode(**batch_b)
        sims = (emb_a * emb_b).sum(dim=-1).numpy()
        all_sims.extend(sims)
        all_labels.extend(batch["label"].numpy())

all_sims = np.array(all_sims)
all_labels = np.array(all_labels)
best_f1, best_thr = 0, 0.5
for thr in np.linspace(0, 1, 101):
    preds = (all_sims >= thr).astype(int)
    f1p = f1_score(all_labels, preds, pos_label=1, zero_division=0)
    if f1p > best_f1:
        best_f1 = f1p; best_thr = thr
preds = (all_sims >= best_thr).astype(int)
acc = accuracy_score(all_labels, preds)
f1w = f1_score(all_labels, preds, average="weighted", zero_division=0)
print(f"BiEncoder 评测: Acc={acc:.4f} F1w={f1w:.4f} F1正例={best_f1:.4f} 阈值={best_thr:.2f}")
print("✓ BiEncoder 端到端验证通过")
