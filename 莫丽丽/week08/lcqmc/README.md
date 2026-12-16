# LCQMC（通用中文句对）文本匹配实验

本目录为 `LCQMC（通用中文句对）` 独立实验入口：**BiEncoder 负责语义表示与召回，CrossEncoder 负责句对交互判定与精排**。两种模型使用同一份训练/验证/测试句对数据，但输入组织和训练目标不同。

通用领域中文语义匹配数据，适合作为通用语义匹配基准，并与 BQ 的金融 FAQ 域对比。

## 1. 数据

数据文件位于上级 `data/lcqmc/`，字段与课件中的 AFQMC 成对数据一致：

```json
{"sentence1": "句子 A", "sentence2": "句子 B", "label": 1}
```

| 文件                     |   条数 | 用途                          |
| ------------------------ | -----: | ----------------------------- |
| `train_sample_30k.jsonl` | 30,000 | 训练集（项目提供的采样版本）  |
| `validation.jsonl`       |  8,802 | 每轮验证、选择最优 checkpoint |
| `test.jsonl`             | 12,500 | 训练完成后的独立测试评估      |

`label=1` 表示语义相似，`label=0` 表示不相似。该数据集的验证集和测试集均带有 0/1 标签。训练默认只使用打包的采样训练文件，不会自动下载未打包的完整训练集。

训练时会自动检查训练集与 validation/test 是否含有完全相同的句对（A/B 反序也视为重复），并把重复项从训练部分排除；验证集和测试集原样保留。这样可以减少样本采样造成的数据泄漏。当前数据中实际从训练集排除 50 条，默认实际参与训练 29,950 条。

## 2. 环境与基模

在项目 `code/` 目录下安装依赖：

```bash
pip install -r requirements.txt
```

默认优先使用项目可发现的本地 `bert-base-chinese`；如未找到，则将 `bert-base-chinese` 作为 Hugging Face 模型名交给 Transformers 加载。也可以替换为其他兼容 `AutoTokenizer` / `AutoModel` 的中文 Encoder，例如：

- `hfl/chinese-roberta-wwm-ext`
- `BAAI/bge-small-zh-v1.5`
- `moka-ai/m3e-base`

模型可以是 Hugging Face 模型 ID，也可以是本地模型目录。模型权重和 tokenizer 文件不随本项目压缩包分发；使用模型 ID 时需要本机缓存或能够访问 Hugging Face。更换基模后，BiEncoder 的相似度分布和最优阈值会变化，必须重新训练并在对应验证集上重新标定；不要沿用其他模型或数据集的阈值。若自定义模型仓库确实需要远程代码，可加 `--trust_remote_code`。

说明：这里的实现面向 Encoder 类模型；`--num_hidden_layers 4` 默认截取前 4 层加速课堂实验，设为 `0` 使用模型全部层。若模型配置不支持层数截取，请设置 `--num_hidden_layers 0`。

## 3. 一键训练与测试

在本目录运行：

```bash
python run_all.py
```

默认流程：

1. 使用 `train_sample_30k.jsonl` 训练 BiEncoder（CosineEmbeddingLoss，3 epoch）；
2. 使用同一训练集训练 CrossEncoder（CrossEntropyLoss，3 epoch）；
3. 在 `test.jsonl` 上分别评估两个最优 checkpoint。

使用其他基模：

```bash
python run_all.py --model_name_or_path hfl/chinese-roberta-wwm-ext
```

BiEncoder 与 CrossEncoder 也可以使用不同基模：

```bash
python run_all.py \
  --biencoder_model_name_or_path BAAI/bge-small-zh-v1.5 \
  --crossencoder_model_name_or_path hfl/chinese-roberta-wwm-ext \
  --tag bge_roberta
```

使用完整层数、较小 batch：

```bash
python run_all.py --num_hidden_layers 0 --batch_size 16 --epochs 3
```

把 BiEncoder 损失换为 TripletLoss：

```bash
python run_all.py --loss triplet
```

如需只训练其中一个模型，可以使用 `--skip_biencoder` 或 `--skip_crossencoder`（会复用已有 checkpoint；对应 checkpoint 必须已存在）。通过 `--tag` 区分不同基模/超参实验，避免覆盖 checkpoint 和日志。评测集可通过 `--eval_split validation` 改为验证集，默认是独立测试集。

## 4. 分步运行

### BiEncoder

```bash
python train_biencoder.py --loss cosine --epochs 3 --batch_size 32 --num_hidden_layers 4
# 或者
python train_biencoder.py --loss triplet --epochs 3 --batch_size 32 --num_hidden_layers 4
```

常用参数：

| 参数                   |                             默认值 | 说明                            |
| ---------------------- | ---------------------------------: | ------------------------------- |
| `--model_name_or_path` | `bert-base-chinese` 或本地课程模型 | Encoder 基模                    |
| `--loss`               |                           `cosine` | `cosine` 或 `triplet`           |
| `--pool`               |                             `mean` | `mean` / `cls` / `max` 池化     |
| `--num_hidden_layers`  |                                `4` | 使用的 Encoder 层数；`0`=全部层 |
| `--max_length`         |                               `64` | 单句最大 token 数               |
| `--balance_train`      |                                `0` | 大于 0 时按正负各半采样指定总量 |
| `--select_metric`      |                      `weighted_f1` | `weighted_f1` 或 `pos_f1`       |

BiEncoder 每轮在 validation 上搜索余弦阈值并保存到 checkpoint。独立测试时默认读取该阈值，避免在 test 上调阈值导致结果偏乐观。

### CrossEncoder

```bash
python train_crossencoder.py --epochs 3 --batch_size 32 --num_hidden_layers 4
```

CrossEncoder 将句子对拼接为一个输入序列，使用二分类交叉熵训练，预测时 `argmax` 决策，不做余弦阈值搜索。默认 `--max_length 128` 是句对拼接后的总长度。

### 统一评估

```bash
python evaluate.py --model_type biencoder --ckpt outputs/checkpoints/biencoder_cosine_best.pt --split test
python evaluate.py --model_type crossencoder --ckpt outputs/checkpoints/crossencoder_best.pt --split test
```

BiEncoder 输出 `Acc / F1(weighted) / F1(正例) / AUC / threshold`；CrossEncoder 输出 `Acc / F1(weighted) / F1(正例)`。两种范式的阈值口径不同，不应把 CrossEncoder 的 argmax 与 BiEncoder 的 cosine threshold 混为一谈。

## 5. 输出目录

```text
lcqmc/
├── train_biencoder.py
├── train_crossencoder.py
├── evaluate.py
├── run_all.py
├── README.md
└── outputs/
    ├── checkpoints/
    │   ├── biencoder_cosine_best.pt  # 或 biencoder_triplet_best.pt
    │   └── crossencoder_best.pt
    ├── logs/
    │   ├── *_train.json
    │   ├── *_steps.jsonl
    │   └── *_console.log
    └── eval/
        ├── biencoder_cosine_best_test.json
        └── crossencoder_best_test.json
```

训练日志记录超参数、环境、每轮 loss/验证集指标；评测 JSON 保留测试指标和阈值来源。BQ 与 LCQMC 的输出完全隔离，不会覆盖 AFQMC 原项目或另一份数据集的结果。

## 6. 实验建议

1. 固定数据切分、随机种子和训练轮数，先比较 BiEncoder 的 Cosine 与 Triplet，再比较 CrossEncoder。
2. 在同一数据集上比较不同基模时，保持 max length、epoch、batch size 与评价集一致。
3. BQ 与 LCQMC 的样本领域及训练集规模不同，跨数据集比较时要明确训练数据量，不要简单把分数差异归因于模型结构。
4. 先使用 validation 选 checkpoint/阈值，再只在 test 上做最终报告。建议同时记录 Acc、F1(weighted)、F1(正例)，避免类别比例掩盖正例识别效果。
