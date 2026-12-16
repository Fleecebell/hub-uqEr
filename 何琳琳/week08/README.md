# week8 文本匹配作业 · 跨域对比与失效分析

课程作业：用 LCQMC（开放域问句）与 BQ（银行客服问句）分别训练双塔与交互两类模型，统一在 **AFQMC 金融语义相似度验证集（4,316 对）**上评测，量化跨域迁移损失，并分析失效的机制。

## 一、结论速览

| 模型 | 训练域 | 域内正例 F1 | 跨域正例 F1 | 域内 AUC | 跨域 AUC | 失效性质 |
|---|---|---|---:|---:|---:|---|
| 双塔 · 余弦 | LCQMC | 0.7540 | 0.3377 | 0.8249 | 0.5798 | 表示失效 |
| 双塔 · 余弦 | BQ | 0.7121 | 0.4091 | 0.8450 | 0.6276 | 排序尚存 |
| 交互 · 二分类 | BQ | 0.7145 | 0.4999（塌缩虚高） | 0.8336 | 0.6209 | 边界失效 |
| 交互 · 二分类 | LCQMC | 0.7798 | 0.3333 | 0.8541 | 0.5850 | 表示失效 |

词面基线（正例 F1）：BM25 0.3739、TF-IDF+SVM 0.3404、编辑距离 0.2786、字符 Jaccard 0.3536。

三点核心判断：

1. **跨域失败有两种，处置成本差一个数量级。** BQ 线是边界失效——AUC 仍在 0.62，重标阈值到 0.75 准确率回到 0.6402；LCQMC 线是表示失效——AUC 0.5850，扫遍 19 档阈值正例 F1 最高仅 0.4735，只能补目标域数据。
2. **失效与模型结构无关，与训练域有关。** 同一条训练线上，双塔与交互的跨域 AUC 差不到 0.006（0.5798 / 0.5850，0.6276 / 0.6209）。
3. **不能拿准确率或 F1 单指标判断模型死活。** AFQMC 负例占 69%，全判"不相似"准确率就有 0.690，高于全部跨域模型的实测值；全判正例时正例 F1 能到 0.47–0.50，高于正常工作的双塔（0.4091）。跨域评估第一步应固定为算 AUC。

## 二、目录

| 路径 | 说明 |
|---|---|
| `week8_文本匹配_实验报告.docx` | 提交给老师的实验报告（10 张表，含表注与口径说明） |
| `实验报告.md` | 报告源文件；docx 由 `build_docs.py` 由此生成 |
| `实验台账.md` | 全部运行记录：9 组基线、逐 epoch 曲线、报错与踩坑、报告引用索引 |
| `build_docs.py` | md → docx 生成脚本（python-docx），报告 docx 由它重建 |
| `code/` | 代码：`baseline/`、`biencoder/`、`crossencoder/`、`eval/`、`service/`、`common/` |
| `code/outputs/logs/` | 全部实验日志（训练 json、逐步 jsonl、控制台 log、探针 json） |
| `code/outputs/teacher_results/` | 课件基准日志备份（仅作参照，不并入报告表格） |

## 三、复现

环境：Python 3.12 / PyTorch 2.6.0（CPU）/ transformers / scikit-learn；AMD Ryzen 7 4800U、13.9 GB、无独显。训练统一 4 层 BERT、3 轮、1 万对。

```bash
cd code

# 1) 词面基线（秒级）
python baseline/bm25.py --data_dir data/lcqmc2afqmc
python baseline/tfidf_svm.py --data_dir data/lcqmc2afqmc
python baseline/edit_distance.py --data_dir data/lcqmc2afqmc

# 2) 双塔：两条训练域（各约 74 分钟）
python biencoder/train.py --data_dir data/lcqmc2afqmc --epochs 3 --balance_train 10000 --batch_size 32 --max_length 64 --num_hidden_layers 4 --seed 42 --tag lcqmc
python biencoder/train.py --data_dir data/bq2afqmc   --epochs 3 --balance_train 10000 --batch_size 32 --max_length 64 --num_hidden_layers 4 --seed 42 --tag bq

# 3) 交互模型：两条训练域（各约 79 分钟）
python crossencoder/train.py --data_dir data/bq2afqmc   --epochs 3 --balance_train 10000 --batch_size 32 --max_length 128 --num_hidden_layers 4 --seed 42 --tag bq
python crossencoder/train.py --data_dir data/lcqmc2afqmc --epochs 3 --balance_train 10000 --batch_size 32 --max_length 128 --num_hidden_layers 4 --seed 42 --tag lcqmc10k

# 4) 域内对照（同一权重换评测集）
python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_lcqmc10k_best.pt --data_dir data/lcqmc --split validation --tag lcqmc10k_self

# 5) 失效诊断：AUC + 分布 + 19 档阈值扫描
python eval/crossencoder_threshold_probe.py --ckpt outputs/checkpoints/crossencoder_lcqmc10k_best.pt --data_dir data/lcqmc2afqmc --tag lcqmc10k
```

跨域的实现方式：`common/data.py` 固定读 `train/validation/test.jsonl` 三个文件名，故新建 `data/lcqmc2afqmc`、`data/bq2afqmc` 两个目录，训练文件取源域、验证与测试取 AFQMC。附带收益是训练脚本每轮在验证集上搜阈值，阈值因此标定在目标域——这一点对双塔跨域能否"救回来"起决定作用。

## 四、数据与不入库内容

- 数据来自公开研究语料：AFQMC（金融语义相似度）、LCQMC（开放域问句匹配）、BQ Corpus（银行客服问句），仅用于课程作业，版权归原发布方。
- `code/pretrain_models/`（bert-base-chinese，86 个文件、约 2.75 GB）与 `code/outputs/checkpoints/`（6 个检查点，单个 173.9 MB、合计 1.02 GB）**未纳入提交包**：网页端单文件上限 25 MiB、单次最多 100 个文件，二者都超限；且都由公开资源或脚本可重新生成——权重按 `code/README.md` 用 `snapshot_download` 拉取，检查点由 `biencoder/train.py`、`crossencoder/train.py` 重跑得到（CPU 上单条约 74–79 分钟）。
- `code/common/__pycache__/` 为 Python 编译缓存，随环境生成，不入包。
- 课件原始日志在 `code/outputs/teacher_results/logs/`，报告中只引用其数字并标注 TEACHER 来源，不与本次结果同表排名（层数与超参相同，唯一差异是训练样本量 34,334 对 vs 10,000 对）。
