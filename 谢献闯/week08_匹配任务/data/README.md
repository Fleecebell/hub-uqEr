# data/ 说明（第八周作业：三数据集统一格式）

作业把课程原本只有 AFQMC 一条主线的数据，扩成**三个数据集 × 统一三段命名**。
每个目录下都是 `train.jsonl / validation.jsonl / test.jsonl`，字段统一为
`{"sentence1", "sentence2", "label"}`（label=1 相似 / 0 不相似），
于是 `biencoder/`、`crossencoder/`、`baseline/`、`exp/` 里的脚本换数据集只是换 `--data_dir`。

| 数据集 | train | validation | test | 正例比例（train / test） | 说明 |
|---|---:|---:|---:|---|---|
| `afqmc/` | 34,334 | 4,316 | 3,861 | 30.8% / 无标签 | 蚂蚁金融语义相似度；**test 是 CLUE 官方无标签版（label=-1）**，只能评 validation |
| `lcqmc/` | 30,000 | 8,802 | 12,500 | 58.4% / 50.0% | 哈工大通用域问句匹配；课程只提供 30k 训练采样（全量 238,766），验证/测试是全量 |
| `bq_corpus/` | 10,000 | 8,620 | 8,620 | 49.9% / 50.8% | 银行客服问句匹配；课程提供 10k 训练采样（全量 68,960） |

## 文件来源

| 文件 | 来源 |
|---|---|
| `afqmc/*.jsonl` | 课程原始文件（只做了字段清洗：去首尾空白、label 转 int） |
| `lcqmc/train.jsonl` | 由 `lcqmc/train_sample_30k.jsonl` 落成统一命名（原文件保留） |
| `lcqmc/validation.jsonl`、`lcqmc/test.jsonl` | 课程原始文件（全量） |
| `bq_corpus/train.jsonl` | 由 `bq_corpus/train_sample_10k.jsonl` 落成统一命名（原文件保留） |
| `bq_corpus/validation.jsonl`、`bq_corpus/test.jsonl` | 课程原始文件（全量） |

以上整理由 `exp/prep_data.py` 自动完成，同时产出数据体检报告
`outputs/exp/data_stats.json`（正负比、字符长度分位、三段之间的完全重复句对）。

## 三条口径（和课程一致）

1. **训练/评测分离**：train 训练，validation 选阈值/选 epoch，test 只评一次；
   AFQMC 的 test 无标签，其最终指标一律报 validation，并在表里标注。
2. **不均衡任务必须同时报 Acc / F1(weighted) / F1(正例)**：AFQMC 负例占 69%，
   全判「不相似」就有 0.69 的 Acc。
3. **阈值随数据集漂移**：BiEncoder 的阈值在 validation 上搜出后写进 checkpoint，
   换数据集要重标，不能沿用（见报告第五节）。

## 数据质量备注

- 三个数据集的 test 与 train 的完全重复句对都低于 0.2%，不需要像第六周的
  ChnSentiCorp（27.6% 重复）那样先去重。
- `bq_corpus` 的 validation / test 里各有 1~2 条超长句（最长 43,885 字符，
  疑似整段工单粘连）。tokenizer 会按 `max_length` 截断，不影响训练，
  但真实业务应先做长度过滤。
- `lcqmc` 的 30k 训练采样正例 58.4%，而它的验证/测试是精确 50%，
  训练集采样本身有偏；这也是它比 AFQMC 好训的原因之一。
