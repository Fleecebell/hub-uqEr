"""作业二：联合编码一对句子，用交叉熵训练二分类器。"""

from _training import prepare_run, train, training_parser


def main():
    parser = training_parser("训练 Cross-Encoder（句对联合编码 + 二分类交叉熵）", max_length=128)
    args = parser.parse_args()
    device, tokenizer = prepare_run(args)

    import torch
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    loss_fn = torch.nn.CrossEntropyLoss()

    def collate(rows):
        # 将两句交给 tokenizer 的句对接口，按基模格式添加分隔符。
        inputs = tokenizer([row["sentence1"] for row in rows],
                           [row["sentence2"] for row in rows],
                           padding=True, truncation=True, max_length=args.max_length,
                           return_tensors="pt")
        return inputs, torch.tensor([row["label"] for row in rows], dtype=torch.long)

    def loss_and_scores(classifier, inputs, labels):
        logits = classifier(**inputs, return_dict=True).logits
        return loss_fn(logits, labels), logits.argmax(dim=-1)

    train(args, "crossencoder", device, tokenizer, model, collate, loss_and_scores)


if __name__ == "__main__":
    main()
