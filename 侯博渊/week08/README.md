# week08/ —— 跨域迁移作业（方法全景版）

> 一句话：把交付包里**没进过训练的两个数据集**（LCQMC 通用域、BQ 银行域）拉进训练，
> 连同课件方法清单上的**所有方法**，统一回到固定的 **AFQMC validation** 上评测。
>
> **结果与结论见 [REPORT.md](REPORT.md)。**

## 一、作业在验什么

课程主实验（`biencoder/` `crossencoder/` `baseline/`）全部只用过 `data/afqmc/`。
本作业换 **训练集**，不动 **评测集**，于是所有差异都只能来自「训练域」和「方法」：

| 维度 | 取值 |
|---|---|
| 源域（训练/拟合） | AFQMC（域内基线）/ LCQMC（通用）/ BQ（银行） |
| 方法 | BiEncoder-Cosine、BiEncoder-Triplet、CrossEncoder、BM25、编辑距离、字符 Jaccard、TF-IDF+SVM、级联 L5 |
| 目标域（评测） | `data/afqmc/validation.jsonl`，4,316 条，正例 31.0% |

每臂 6,000 对（分层采样，正负比例保持各数据集原样）、188 步、4 层 `bert-base-chinese`、seed 42。

## 二、三个设计决定

### 1. 等预算：只换"域"和"方法"，其余全锁死

层数(4) / 池化(mean) / lr(2e-5) / batch(32) / margin(0.3) / seed(42) / max_length(32) / epoch(1)
全部一致。词面方法不需要训练，但它们"拟合"的训练集与 BERT 臂**是同一次分层采样**。

> 为什么压到 6,000×1 而不是课程主表的 34,334×3：本机只有 CPU（无 GPU），实测约 8 对/秒，
> 按课程预算一条臂要 2.9 小时。**这是课程预算的约 6%，结论只做相对比较，不当绝对值。**

### 2. checkpoint 与阈值都不许看目标域

课程主表的做法是「在 AFQMC val 上每 epoch 选点 + 搜阈值 + 报指标」，三件事同一个集合，
数字天然偏乐观。跨域实验照搬会系统性高估迁移能力，所以：

| 口径 | 阈值从哪来 | 用了目标域什么信息 |
|---|---|---|
| **A 干净** | 源域 dev（LCQMC/BQ 用各自 validation；AFQMC 用**训练集补集** hold-out） | 无 |
| **B 上界** | 在 AFQMC val 上重搜 101 点 | 全部逐条标签 |
| **C 先验** | 把目标分数按「正例率 31%」切分位点 | 只有正例比例 |

> AFQMC 臂的源域 dev 就是目标集，所以它单独用训练集补集（34,334 里没训过的 28,334 条中抽 2,000 条）
> 当 hold-out 搜阈值，见 `eval_holdout.py`。

### 3. AUC 才是跨域主指标

Acc / F1 都依赖阈值，而阈值是跨域时最不稳的东西。AUC 只看排序、不含阈值，
能干净回答「表示学得好不好」。所有表都把 AUC 单列。

## 三、怎么跑

```bash
cd code

# 0) 本地模型（交付包不含权重；课程给过就跳过）
python week08/fetch_bert.py --check-only

# 1) 词面三基线（21 秒跑完三源域 × 4 方法）
python week08/baselines_transfer.py

# 2) BiEncoder 三源域 × 两种损失
python week08/train_transfer.py --src afqmc --loss cosine  --limit_train 6000 --epochs 1 --max_length 32 --torch_threads 3
python week08/train_transfer.py --src lcqmc --loss cosine  --limit_train 6000 --epochs 1 --max_length 32 --torch_threads 3
python week08/train_transfer.py --src bq    --loss cosine  --limit_train 6000 --epochs 1 --max_length 32 --torch_threads 3
python week08/train_transfer.py --src afqmc --loss triplet --tag triplet --limit_train 6000 --epochs 1 --max_length 32 --torch_threads 3
python week08/train_transfer.py --src lcqmc --loss triplet --tag triplet --limit_train 6000 --epochs 1 --max_length 32 --torch_threads 3
python week08/train_transfer.py --src bq    --loss triplet --tag triplet --limit_train 6000 --epochs 1 --max_length 32 --torch_threads 3

# 3) CrossEncoder 三源域
python week08/train_transfer_ce.py --src afqmc --limit_train 6000 --epochs 1 --max_length 128 --torch_threads 3
python week08/train_transfer_ce.py --src lcqmc --limit_train 6000 --epochs 1 --max_length 128 --torch_threads 3
python week08/train_transfer_ce.py --src bq    --limit_train 6000 --epochs 1 --max_length 128 --torch_threads 3

# 4) 两条 AFQMC 臂补干净阈值
python week08/eval_holdout.py --src afqmc --limit_train 6000
python week08/eval_holdout.py --src afqmc --tag triplet --limit_train 6000

# 5) L5 级联（Bi 召回 Top-10 → CE 精排）
python week08/cascade_demo.py --n_queries 100 --topk 10

# 6) 汇总：两张表 + 两张图 + 错例
python week08/report.py
```

一键（纯 Python，不受 PowerShell 执行策略限制）：`python week08/run_all.py`
（只覆盖余弦三臂 + 汇总；其余命令见上）

## 四、文件

| 文件 | 职责 |
|---|---|
| `fetch_bert.py` | 从镜像拉 `bert-base-chinese` 到 `pretrain_models/`（断点续传 + 结构校验） |
| `train_transfer.py` | 表示型：BiEncoder（Cosine / Triplet）+ AFQMC 跨域评测（三种阈值口径） |
| `train_transfer_ce.py` | 交互型：CrossEncoder 同口径跨域评测 |
| `baselines_transfer.py` | 词面组：BM25 / 编辑距离 / 字符 Jaccard / TF-IDF+SVM 的跨域版（秒级） |
| `cascade_demo.py` | L5 级联：Bi 召回 → Cross 精排，看 Hit@1/Hit@5/MRR |
| `eval_holdout.py` | 用训练集补集给 AFQMC 臂重算干净阈值（支持 `--tag triplet/ce`） |
| `report.py` | 读所有 `homework_*_eval.json` → 两张表 + 两张图 + 错例 + `homework_summary.json` |
| `run_all.py` | 纯 Python 一键（余弦三臂 + 汇总） |
| `run_homework.ps1` | 等价的 PowerShell 版（受执行策略限制时需 Bypass） |
| `REPORT.md` | 作业报告 |

## 五、产物

| 路径 | 内容 |
|---|---|
| `outputs/checkpoints/homework_<src>[_triplet/_ce]_best.pt` | 9 个 BERT checkpoint |
| `outputs/logs/homework_<src>[_triplet/_ce]_train.json` / `_steps.jsonl` / `_console.log` | 训练日志三件套（与课程其它方法同口径） |
| `outputs/logs/homework_<src>[_triplet/_ce]_eval.json` | 跨域评测：三口径 + 阈值漂移 + 曲线 |
| `outputs/logs/homework_baselines_eval.json` | 词面组：3 源域 × 4 方法 × 3 口径 |
| `outputs/logs/homework_cascade_eval.json` | 级联：召回 vs 精排后的 Hit@1/@5/MRR |
| `outputs/logs/homework_summary.json` / `homework_badcases.json` | 全量汇总 / 典型错例 |
| `outputs/figures/homework_auc_f1pos.png` | 方法 × 源域：AUC 与 F1(正例) |
| `outputs/figures/homework_threshold_shift.png` | 余弦臂在 AFQMC 上的分数分布 + 两个阈值 |
| `outputs/figures/homework_<src>[_triplet/_ce]_target_sim_dist.png` | 单臂分布图 |

## 六、和课程主实验的差异（如实交代）

| 项 | 课程主表 | 本作业 | 原因 |
|---|---|---|---|
| 训练量 | 34,334 × 3 epoch | 6,000 × 1 epoch | CPU-only，等预算 |
| max_length | 64（Bi）/ 128（Cross） | 32（Bi）/ 128（CE，动态 padding） | 单句 token p95 ≈ 19~25 |
| 设备 | RTX 4060 Laptop | CPU（i5-1155G7） | 本机无 GPU |
| 决策 | 阈值在 val 上搜 | 源域 / 先验 / 目标域上界 三种都报 | 不让目标标签泄漏进选点 |

> 结论只用于相对比较，不要拿绝对值去和课程主表的 0.6685 并列。

## 七、工程细节（两处 CPU 适配，不改数学结果）

1. **一次性 tokenize + 缓存**：`PairRows` / `CrossRows` 在构造时把句对全部编码成 id 列表，
   避免每个 epoch 重复分词。
2. **动态 padding**：collate 时按 batch 内最长补齐。因为 `encode()` 用 **masked mean pooling**，
   pad 位不参与池化 —— 实测两条管线在 128 条样本上 `max|Δcos| = 6e-8`（float32 噪声级），
   即**数学等价**，只是少算 3~4 倍无效 token。
