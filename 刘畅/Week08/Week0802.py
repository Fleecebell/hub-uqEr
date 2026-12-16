"""作业一：独立编码两个句子，用余弦损失训练共享的文本编码器。"""

from _training import prepare_run, train, training_parser


def main():
    parser = training_parser("训练 Bi-Encoder（共享编码器 + 余弦损失）", max_length=64)
    parser.add_argument("--pool", choices=("mean", "cls", "max"), default="mean")
    parser.add_argument("--margin", type=float, default=0.3, help="负例允许的余弦相似度上限")
    args = parser.parse_args()
    if not -1.0 <= args.margin <= 1.0:
        parser.error("--margin 必须在 -1 和 1 之间")
    device, tokenizer = prepare_run(args)

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    encoder = AutoModel.from_pretrained(args.model)
    loss_fn = torch.nn.CosineEmbeddingLoss(margin=args.margin)

    def collate(rows):
        left = [row["sentence1"] for row in rows]
        right = [row["sentence2"] for row in rows]
        # 沿 batch 维合并。每一行仍只含一个句子，两个句子之间没有注意力交互。
        inputs = tokenizer(left + right, padding=True, truncation=True,
                           max_length=args.max_length, return_tensors="pt")
        return inputs, torch.tensor([row["label"] for row in rows], dtype=torch.long)

    def loss_and_scores(model, inputs, labels):
        hidden = model(**inputs, return_dict=True).last_hidden_state
        mask = inputs["attention_mask"].bool().unsqueeze(-1)
        if args.pool == "cls":
            # 找第一枚有效 token，兼容 tokenizer 使用左侧 padding 的情况。
            first = inputs["attention_mask"].argmax(dim=1)
            pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), first]
        elif args.pool == "max":
            pooled = hidden.masked_fill(~mask, torch.finfo(hidden.dtype).min).amax(dim=1)
        else:
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        left, right = F.normalize(pooled, dim=-1).chunk(2, dim=0)
        # PyTorch 余弦损失的标签为 +1（相似）和 -1（不相似）。
        targets = (2 * labels - 1).to(dtype=left.dtype)
        return loss_fn(left, right, targets), F.cosine_similarity(left, right, dim=-1)

    train(args, "biencoder", device, tokenizer, encoder, collate, loss_and_scores, calibrate=True)


if __name__ == "__main__":
    main()
