import torch 
from torch.utils.data import DataLoader,Dataset
import json
import random
from collections import defaultdict
from pathlib import Path

def load_data(path):
    rows = []
    with open(path,"r",encoding="utf-8")as f:
        for line in f:
            newline= line.strip()
            if newline:
                rows.append(json.loads(newline))
    return rows

def encode_single(text,tokenizer,max_len):
    encode = tokenizer(text,max_length = max_len,truncation = True,padding = "max_length",return_tensors = "pt")
    return {
        "input_ids": encode["input_ids"].squeeze(0),
        "attention_mask": encode["attention_mask"].squeeze(0),

        "token_type_ids": encode["token_type_ids"].squeeze(0),

    }


class CosineEmbeddingDataset(Dataset):

    def __init__(self,data_path,tokenizer,max_len=64):
        '''maxlen = 64 基本全部覆盖，需要截取的很少'''
        super().__init__()
        self.data_path = data_path
        self.rows = load_data(data_path)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        #两句话分别转为token序列
        encode_a = encode_single(row["sentence1"],self.tokenizer,self.max_len)
        encode_b = encode_single(row["sentence2"],self.tokenizer,self.max_len)



        return {
            "input_ids_a":      encode_a["input_ids"],
            "attention_mask_a": encode_a["attention_mask"],
            "token_type_ids_a": encode_a["token_type_ids"],
            "input_ids_b":      encode_b["input_ids"],
            "attention_mask_b": encode_b["attention_mask"],
            "token_type_ids_b": encode_b["token_type_ids"],
            "label": torch.tensor(row["label"], dtype=torch.long),
        }

class TripletDataset(Dataset):
    def __init__(self,data_path,tokenizer,max_len = 64):
        super().__init__()
        self.data_path = data_path
        self.rows = load_data(data_path)
        self.tokenizer = tokenizer
        self.max_len= max_len
        self.triples = self._build_triplets(self.rows)

    def _build_triplets(self, rows):
            # 为每个句子建立"其负样本列表"索引
            neg_by_sent = defaultdict(list)
            # 再建一份"其正样本集合"索引: 同一句可能出现在多组正例句对里,
            # 从全局池抽负样本时要把这些同义句一起排除, 否则会抽成假负样本
            pos_by_sent = defaultdict(set)
            all_sents   = set()
            for r in rows:
                all_sents.add(r["sentence1"])
                all_sents.add(r["sentence2"])
                if r["label"] == 0:
                    neg_by_sent[r["sentence1"]].append(r["sentence2"])
                    neg_by_sent[r["sentence2"]].append(r["sentence1"])
                if r["label"] == 1:
                    pos_by_sent[r["sentence1"]].add(r["sentence2"])
                    pos_by_sent[r["sentence2"]].add(r["sentence1"])

            global_pool = list(all_sents)

            triplets = []
            for r in rows:
                if r["label"] != 1:
                    #负例样本不要，因为不知道正样本
                    continue
                anchor   = r["sentence1"]
                positive = r["sentence2"]

                negs = neg_by_sent.get(anchor, [])
                if negs:
                    negative = random.choice(negs)
                else:
                    # anchor 没有自身的负样本 → 从全局随机选;
                    # 排除 anchor 自己、当前 positive, 以及 anchor 在别的正例句对里的伙伴(也是正样本)
                    banned = pos_by_sent.get(anchor, set()) | {anchor, positive}
                    negative = random.choice(global_pool)
                    while negative in banned:
                        negative = random.choice(global_pool)

                triplets.append((anchor, positive, negative))

            print(f"  TripletDataset: 构建 {len(triplets):,} 个三元组")
            return triplets

    def __len__(self):
        return len(self.triples)
    def __getitem__(self, index):
        anchor , positive,negative = self.triples[index]
        encode_a = encode_single(anchor,self.tokenizer,self.max_len)
        encode_p = encode_single(positive,self.tokenizer,self.max_len)
        encode_n = encode_single(negative,self.tokenizer,self.max_len)

        return {
        "input_ids_a":      encode_a["input_ids"],
        "attention_mask_a": encode_a["attention_mask"],
        "token_type_ids_a": encode_a["token_type_ids"],
        "input_ids_p":      encode_p["input_ids"],
        "attention_mask_p": encode_p["attention_mask"],
        "token_type_ids_p": encode_p["token_type_ids"],
        "input_ids_n":      encode_n["input_ids"],
        "attention_mask_n": encode_n["attention_mask"],
        "token_type_ids_n": encode_n["token_type_ids"],
    }





    



def build_cosine_loaders(data_dir, tokenizer, max_length=64, batch_size=32):
    """
    为 BiEncoder（CosineEmbeddingLoss / 评估）构建 train/val/test DataLoader。
    注意：AFQMC test 集无正样本标签，实际评估用 val。
    """
    data_dir = Path(data_dir)
    train_ds = CosineEmbeddingDataset(data_dir / "train.jsonl",      tokenizer, max_length)
    val_ds   = CosineEmbeddingDataset(data_dir / "validation.jsonl", tokenizer, max_length)
    test_ds  = CosineEmbeddingDataset(data_dir / "test.jsonl",       tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"  train : {len(train_ds):>7,} 条, {len(train_loader):>5} batch")
    print(f"  val   : {len(val_ds):>7,} 条, {len(val_loader):>5} batch")
    print(f"  test  : {len(test_ds):>7,} 条, {len(test_loader):>5} batch  ")
    return train_loader, val_loader, test_loader

def build_triplet_loaders(data_dir, tokenizer, max_length=64, batch_size=32):

    data_dir = Path(data_dir)
    train_ds = TripletDataset(data_dir / "train.jsonl", tokenizer, max_length)
    val_ds   = CosineEmbeddingDataset(data_dir / "validation.jsonl", tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"  triplet train : {len(train_ds):>7,} 三元组, {len(train_loader):>5} batch")
    print(f"  val (pair)    : {len(val_ds):>7,} 对,     {len(val_loader):>5} batch")
    return train_loader, val_loader


# ── 交互型（CrossEncoder）文本匹配数据集 ────────────────────────────────────

class CrossEncoderDataset(Dataset):
    """交互型文本匹配：两句话拼成一条序列一起送进 BERT。

    与表示型（CosineEmbeddingDataset）的核心差异：
      - 表示型：两句话各自过一遍 BERT，得到两个句向量，最后才算相似度，
        交互只发生在最后的余弦计算里；
      - 交互型：拼成 [CLS] 句1 [SEP] 句2 [SEP] 一次前向，
        self-attention 从第一层起就让两句话的每个 token 互相看见。

    因此 token_type_ids 在这里才真正起作用（句1 = 0，句2 = 1）；
    表示型因为是两次独立编码，两条序列的 segment id 都是 0，标记不出差异。
    """

    def __init__(self, data_path, tokenizer, max_len=128, max_samples=None):
        '''max_len = 128 是一次容纳两句的总长：本项目实测句对 token 数
        中位数 23、p95 = 39、最大 72，所以实际上几乎不会触发截断。

        max_samples：只随机抽这么多条（快速跑通用），None/0 = 全量。
        用随机抽而不是取前 N 条，避免 jsonl 里正负样本有排序时抽偏。'''
        super().__init__()
        self.data_path = data_path
        self.rows = load_data(data_path)
        if max_samples and max_samples < len(self.rows):
            n_all = len(self.rows)
            self.rows = random.sample(self.rows, max_samples)
            print(f"  CrossEncoderDataset: 随机抽样 {max_samples:,} / {n_all:,} 条")
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        # 句对一次编码：tokenizer 自动插入 [CLS]/[SEP]，并按片段切好 token_type_ids
        # 这里不做 padding —— 交给 collate_fn 按 batch 内最长动态补齐
        encode = self.tokenizer(
            row["sentence1"], row["sentence2"],
            max_length=self.max_len, truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids":      encode["input_ids"].squeeze(0),
            "attention_mask": encode["attention_mask"].squeeze(0),
            "token_type_ids": encode["token_type_ids"].squeeze(0),
            "label": torch.tensor(row["label"], dtype=torch.long),
        }


def collate_crossencoder(tokenizer, pad_to_multiple_of=8):
    """动态 padding 的 collate_fn：把每个 batch 补齐到批内最长。

    为什么必须自带：DataLoader 默认的 collate 只会 torch.stack，
    变长序列会直接报 "stack expects each tensor to be equal size"。
    用了动态 padding，batch 形状就随数据浮动（实测均值约 32，而不是固定 128），
    attention 的计算量按序列长度平方算，省下来的很可观。

    pad_to_multiple_of=8 让补齐后的长度是 8 的倍数，形状更规整。
    """
    def _collate(features):
        batch = tokenizer.pad(
            [
                {
                    "input_ids":      f["input_ids"].tolist(),
                    "attention_mask": f["attention_mask"].tolist(),
                    "token_type_ids": f["token_type_ids"].tolist(),
                }
                for f in features
            ],
            padding="longest",
            pad_to_multiple_of=pad_to_multiple_of,
            return_tensors="pt",
        )
        # label 单独堆叠：不受 padding 影响，而且保持 key 叫 "label"
        # （现成的 DataCollatorWithPadding 会把它改名成 "labels"，
        #   与本项目 evaluate.py 里 batch["label"] 的约定对不上）
        batch["label"] = torch.stack([f["label"] for f in features])
        return batch

    return _collate


def build_crossencoder_loaders(data_dir, tokenizer, max_len=128, batch_size=32,
                               max_train_samples=None, max_val_samples=None):
    """
    为 CrossEncoder（交互型 / 评估）构建 train/val/test DataLoader。
    与 build_cosine_loaders 结构一致，区别只是多了动态 padding 的 collate_fn。

    max_train_samples / max_val_samples：只随机抽这么多条，None/0 = 全量。
    """
    data_dir = Path(data_dir)
    collate  = collate_crossencoder(tokenizer)

    train_ds = CrossEncoderDataset(data_dir / "train.jsonl",      tokenizer, max_len, max_train_samples)
    val_ds   = CrossEncoderDataset(data_dir / "validation.jsonl", tokenizer, max_len, max_val_samples)
    test_ds  = CrossEncoderDataset(data_dir / "test.jsonl",       tokenizer, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, collate_fn=collate)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0, collate_fn=collate)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=0, collate_fn=collate)

    print(f"  train : {len(train_ds):>7,} 条, {len(train_loader):>5} batch")
    print(f"  val   : {len(val_ds):>7,} 条, {len(val_loader):>5} batch")
    print(f"  test  : {len(test_ds):>7,} 条, {len(test_loader):>5} batch  ")
    return train_loader, val_loader, test_loader