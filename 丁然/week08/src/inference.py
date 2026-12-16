"""BiEncoder 推理：先把知识库编码成向量（建库），再命令行输入 query 查

用法：
  python inference.py                      # 默认用 test.jsonl 建库
  python inference.py --kb ../data/validation.jsonl
  python inference.py --topk 10

退出：输入 q 或直接回车
"""
import argparse
import time
from pathlib import Path

import torch
from transformers import BertTokenizer

from dataset import load_data
from model import build_biencoder

ROOT      = Path(__file__).parent.parent
BERT_PATH = "/Users/dingran/Downloads/模型/bert/bert-base-chinese"
CKPT_PATH = ROOT / "outputs" / "checkpoints" / "biencoder_cosine_best.pt"


@torch.no_grad()
def encode_texts(texts, tokenizer, model, device, max_len=64, batch_size=128):
    """把一批文本编码成句向量 [N, 768]（model.encode 内部已做 L2 归一化）"""
    vecs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        # 推理时按批内最长 padding 即可（不像训练要保证形状固定）：
        # 本数据真实句长均值只有 12.9 token，padding 到 64 等于白算 5 倍
        enc = tokenizer(chunk, max_length=max_len, truncation=True,
                        padding=True, pad_to_multiple_of=8, return_tensors="pt")
        v = model.encode(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
            enc["token_type_ids"].to(device),
        )
        vecs.append(v.cpu())
    return torch.cat(vecs, dim=0)


def build_kb(kb_path):
    """建库：把句对的左右两侧合并、去重，得到知识库句子列表"""
    rows = load_data(kb_path)
    sents, seen = [], set()
    for r in rows:
        for s in (r["sentence1"], r["sentence2"]):
            if s not in seen:
                seen.add(s)
                sents.append(s)
    return sents


def main():
    args = parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")

    # ── 模型：和 evaluate.py 一个套路，用 checkpoint 里存的 pool 重建结构 ──
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    saved_args = ckpt.get("args", {})
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    model = build_biencoder(bert_path=args.bert_path,
                            pool=saved_args.get("pool", "mean")).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()   # 必须！否则 dropout 会让同一条 query 每次算出不同向量
    threshold = ckpt.get("threshold", 0.5)
    print(f"已加载 checkpoint: epoch={ckpt.get('epoch')} val_f1={ckpt.get('val_f1')} "
          f"阈值={threshold:.2f}")

    # ── 阶段 1：建库（离线编码，只做一次）──
    kb_path = Path(args.kb)
    print(f"\n建库中，读取 {kb_path} ...")
    t0 = time.time()
    sents = build_kb(kb_path)
    kb_vecs = encode_texts(sents, tokenizer, model, device,
                           max_len=args.max_len, batch_size=args.batch_size)
    build_s = time.time() - t0
    print(f"知识库 {len(sents):,} 条句子 → 向量矩阵 {tuple(kb_vecs.shape)}，耗时 {build_s:.1f}s")

    # ── 阶段 2：查询 ──
    print(f"\n输入 query 查相似问题（top{args.topk}），输入 q 退出")
    while True:
        try:
            query = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query in ("", "q", "quit", "exit"):
            break

        t0 = time.time()
        qvec = encode_texts([query], tokenizer, model, device,
                            max_len=args.max_len, batch_size=1)
        # 两边都归一化过 → 点积就是余弦相似度
        sims = (kb_vecs @ qvec.t()).squeeze(1)
        top_sims, top_idx = torch.topk(sims, k=min(args.topk, len(sents)))
        query_ms = (time.time() - t0) * 1000

        for rank, (score, idx) in enumerate(zip(top_sims.tolist(), top_idx.tolist()), 1):
            flag = "✓过阈" if score >= threshold else "✗低于阈值"
            print(f"  {rank}. {score:.4f}  {flag}  {sents[idx]}")

        print(f"  [建库 {build_s:.1f}s | 单次查询 {query_ms:.0f}ms（库 {len(sents):,} 条）]")


def parse_args():
    parser = argparse.ArgumentParser(description="BiEncoder 推理：建库 + 命令行查询")
    parser.add_argument("--ckpt",       default=str(CKPT_PATH), type=str)
    parser.add_argument("--kb",         default=str(ROOT / "data" / "test.jsonl"), type=str,
                        help="知识库来源 jsonl（默认 test.jsonl，最小最快）")
    parser.add_argument("--bert_path",  default=BERT_PATH, type=str)
    parser.add_argument("--topk",       default=5,   type=int)
    parser.add_argument("--max_len",    default=64,  type=int, help="必须和训练时一致")
    parser.add_argument("--batch_size", default=128, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    main()
