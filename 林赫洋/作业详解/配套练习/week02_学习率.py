r"""用法：D:\Miniconda3\envs\py312\python.exe -B "D:\AI Program\hub-uqEr\林赫洋\作业详解\配套练习\week02_学习率.py"
用相同初始化和相同数据比较 Adam 学习率。加 --monster 可检查已训练怪物分类器的错题。
"""
import argparse
from pathlib import Path
import runpy

try:
    import numpy as np
    import torch
except ImportError as error:
    raise SystemExit(r"请用 D:\Miniconda3\envs\py312\python.exe 运行 week02_学习率.py") from error

REPOSITORY = Path(__file__).resolve().parents[3]
ANSWER = REPOSITORY / "林赫洋/week02/作业答案/week2/multiClassificationDemo.py"


def inspect_monsters():
    folder = REPOSITORY / "林赫洋/week02/作业"
    lab = runpy.run_path(str(folder / "MonsterClassifier.py"))
    np.random.seed(42)
    torch.manual_seed(42)
    x, y = lab["build_dataset"](6000)
    model = lab["TorchModel"](5, 4)
    lab["load_model"](model, folder / "monster_model.json")
    model.eval()
    with torch.inference_mode():
        predicted = model(x).argmax(dim=1).numpy()

    # 在已知生成规则下，统计同一组属性能由几种怪物产生。
    bounds = np.array(lab["MONSTER_RANGES"])
    features = x.numpy()[:, None, :]
    compatible = ((features >= bounds[:, :, 0]) & (features <= bounds[:, :, 1])).all(axis=2)
    gold = y.numpy()
    for name, mask in (("只符合一类", compatible.sum(axis=1) == 1),
                       ("同时符合多类", compatible.sum(axis=1) > 1)):
        print(f"{name}：{mask.sum()} 条，答错 {(predicted[mask] != gold[mask]).sum()} 条")
    for label, name in enumerate(lab["CLASS_NAMES"]):
        mask = gold == label
        print(f"{name}：召回 {(predicted[mask] == label).sum()}/{mask.sum()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr", type=float, nargs="+", default=[0.0005, 0.005])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--monster", action="store_true", help="复核已有怪物分类器和属性重叠")
    args = parser.parse_args()
    if args.monster:
        inspect_monsters()
        return
    if args.epochs <= 0 or args.batch <= 0 or any(not np.isfinite(lr) or lr <= 0 for lr in args.lr):
        parser.error("epochs、batch 和学习率都须为正数")

    teacher = runpy.run_path(str(ANSWER))
    torch.set_num_threads(1)
    np.random.seed(42)
    train_x, train_y = teacher["build_dataset"](5000)
    np.random.seed(43)
    val_x, val_y = teacher["build_dataset"](1000)
    largest = val_x.topk(2, dim=1).values
    close = largest[:, 0] - largest[:, 1] < 0.05
    for lr in args.lr:
        torch.manual_seed(42)
        model = teacher["MultiClassficationModel"](5)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        print(f"\n学习率 {lr} | 批量 {args.batch} | 训练 5000 | 固定评估 1000")
        print("轮次\t训练交叉熵\t评估答对数")
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = 0.0
            for start in range(0, len(train_x), args.batch):
                x = train_x[start:start + args.batch]
                y = train_y[start:start + args.batch]
                optimizer.zero_grad()
                loss = model(x, y)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(y)
            model.eval()
            with torch.inference_mode():
                predicted = model(val_x).argmax(dim=1)
            correct = predicted == val_y
            print(f"{epoch}\t{loss_sum / len(train_y):.4f}\t{correct.sum().item()}/1000")
        for title, mask in (("前两名之差 < 0.05", close), ("前两名之差 ≥ 0.05", ~close)):
            print(f"{title}：答对 {correct[mask].sum().item()}/{mask.sum().item()}")
        errors = (~correct).nonzero().flatten()
        if len(errors):
            pos = errors[0].item()
            print("第一道错题（显示四位小数）", [round(value, 4) for value in val_x[pos].tolist()])
            print(f"正确下标 {val_y[pos].item()}，模型下标 {predicted[pos].item()}")


if __name__ == "__main__":
    main()
