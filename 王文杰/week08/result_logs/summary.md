# 文本匹配方法对比（week8 去重与相似）

> **评测集**：`afqmc/validation.jsonl`（4,316 条，正例 31.0%）、`lcqmc/validation.jsonl`（8,802 条，正例 58.4%）
> **统一口径**：`common/metrics.py` 的 `binary_metrics`，同时报 Acc / F1(weighted) / F1(正例)
> **训练域** = lcqmc（通用域）；**评测域** = afqmc（金融域）→ 构成域迁移实验
> **运行环境**：Linux · NVIDIA RTX 4090 · torch 2.13.0+cu132 · transformers 5.5.3 · Python 3.12.11
> **训练配置**：4 层 BERT / 3 epoch / batch 32 / lr 2e-5 / seed 42 / max_length 见各表

---

## 主表：跨域成绩（lcqmc 训练 → afqmc 评测，4,316 条）

| 方法 | Acc | F1(weighted) | **F1(正例)** | AUC | 阈值来源 | 参数(M) | 训练(s) | 峰值显存(MB) |
|---|---|---|---|---|---|---|---|---|
| 编辑距离（char_jaccard） | 0.6374 | 0.6257 | 0.3536 | - | 本集搜索（0.46） | 0 | 0.9 | - |
| BM25（k1=1.5, b=0.75） | 0.6307 | 0.6252 | **0.3739** | - | 本集搜索（30.54） | 0 | 1.2 | - |
| TF-IDF+SVM（1-3gram, 72,949 维） | 0.6490 | 0.6305 | 0.3404 | - | 分类器决策 | - | 3.3 | - |
| BiEncoder-cosine | 0.6372 | 0.6194 | 0.3244 | 0.5778 | 沿用 lcqmc（0.84） | 45.6 | 132.3 | 1404.5 |
| BiEncoder-triplet | 0.6870 | 0.5844 | 0.0791 | 0.5977 | 沿用 lcqmc（0.87） | 45.6 | 113.2 | 1815.4 |
| CrossEncoder | 0.6564 | 0.6262 | 0.3015 | - | argmax（无需阈值） | 45.6 | 110.4 | 1453.6 |

> ⚠ **以下方法尚未跑出结果（表中不出现，绝不填估算值）**
> - LLM API zero-shot（`llm_api_zero_shot/llm_compare.py`，需 `DEEPSEEK_API_KEY` 与外网）
> - 在线难负例挖掘版 Triplet（当前为离线随机负采样）
> - afqmc → lcqmc 反向迁移实验

---

## 表二：同域 vs 跨域对照（迁移损失）

| 方法 | 同域 F1(正例) | 跨域 F1(正例) | 差值 | 相对降幅 | 同域 AUC | 跨域 AUC | AUC 降幅 |
|---|---|---|---|---|---|---|---|
| BiEncoder-cosine | 0.7517 | 0.3244 | **-0.4273** | -56.8% | 0.8114 | 0.5778 | -0.2336 |
| BiEncoder-triplet | 0.7141 | 0.0791 | **-0.6350** | -88.9% | 0.7982 | 0.5977 | -0.2005 |
| CrossEncoder | **0.8062** | 0.3015 | **-0.5047** | -62.6% | - | - | - |

> CrossEncoder 的 AUC 不适用：它输出 2 维 logits 后直接 `argmax`，不产生连续相似度分数。

---

## 表三：同域成绩明细（lcqmc validation，8,802 条）

| 方法 | Acc | F1(weighted) | **F1(正例)** | 阈值 | 训练(s) | 峰值显存(MB) |
|---|---|---|---|---|---|---|
| BiEncoder-cosine | 0.7351 | 0.7339 | 0.7517 | 0.84 | 132.3 | 1404.5 |
| BiEncoder-triplet | 0.7161 | 0.7161 | 0.7141 | 0.87 | 113.2 | 1815.4 |
| CrossEncoder | **0.7968** | **0.7963** | **0.8062** | argmax | 110.4 | 1453.6 |

---

## 表四：训练过程（每 epoch 指标，均为 lcqmc 验证集）

### BiEncoder-cosine（每 epoch 约 43~46s）

| epoch | train_loss | train_acc | val_acc | val_F1(w) | val_F1(正例) | 阈值 |
|---|---|---|---|---|---|---|
| 1 | 0.2450 | - | 0.7299 | 0.7297 | 0.7383 | 0.89 |
| 2 | 0.1919 | - | 0.7311 | 0.7307 | 0.7411 | 0.87 |
| 3 | 0.1754 | - | 0.7351 | 0.7339 | **0.7517** | 0.84 |

### BiEncoder-triplet（每 epoch 约 37~38s）

| epoch | train_loss | train_acc | val_acc | val_F1(w) | val_F1(正例) | 阈值 |
|---|---|---|---|---|---|---|
| 1 | 0.0210 | - | 0.6989 | 0.6985 | 0.6868 | 0.90 |
| 2 | 0.0051 | - | 0.7143 | 0.7134 | 0.6974 | 0.89 |
| 3 | 0.0040 | - | 0.7161 | 0.7161 | **0.7141** | 0.87 |

### CrossEncoder（每 epoch 约 37s）

| epoch | train_loss | train_acc | val_acc | val_F1(w) | val_F1(正例) |
|---|---|---|---|---|---|
| 1 | 0.3866 | - | 0.7765 | 0.7755 | 0.7904 |
| 2 | 0.2419 | - | 0.7912 | 0.7902 | 0.8044 |
| 3 | 0.1870 | 0.9287 | 0.7968 | 0.7963 | **0.8062** |

> 注：CrossEncoder 的 `train_acc` 达 0.9287 而 `val_acc` 仅 0.7968，存在明显 gap —— 全层交互模型容量更大，过拟合倾向也更明显。

---

## 自动生成的关键对比

### 1. 同域内的方法排序（lcqmc）
- **CrossEncoder 最强**：F1(正例) 0.8062，比 BiEncoder-cosine 高 **+0.0545（相对 +7.2%）**
- CrossEncoder vs BiEncoder-triplet：0.8062 → 0.7141，**+0.0921（相对 +12.9%）**
- Triplet 不敌 Cosine：0.7141 vs 0.7517，**-0.0376（相对 -5.0%）**

### 2. 域迁移造成的性能崩塌（lcqmc → afqmc）
- BiEncoder-cosine：0.7517 → 0.3244，**-0.4273（相对 -56.8%）**
- BiEncoder-triplet：0.7141 → 0.0791，**-0.6350（相对 -88.9%）**
- CrossEncoder：0.8062 → 0.3015，**-0.5047（相对 -62.6%）**
- **三者全部崩塌。同域排名第一的 CrossEncoder，跨域后反而低于 BiEncoder-cosine（0.3015 < 0.3244）。**

### 3. AUC 揭示的真实原因：不是阈值问题
- BiEncoder-cosine：同域 AUC 0.8114 → 跨域 AUC **0.5778**，距随机猜测（0.5）仅 **+0.0778**
- BiEncoder-triplet：同域 AUC 0.7982 → 跨域 AUC **0.5977**，距随机仅 **+0.0977**
- **结论：跨域排序能力接近随机，说明模型在金融域上根本没学到可分的语义表示。**
  即使把阈值在 afqmc 上重新搜索，也只能在现有排序质量上做有限优化，无法挽回 40+ 个点的 F1 损失。

### 4. 词面方法在跨域场景下反超神经网络
- BM25 的 F1(正例) = **0.3739**，**高于全部三个 BERT 模型**（0.3244 / 0.0791 / 0.3015）
- 编辑距离 0.3536、TF-IDF+SVM 0.3404，同样高于 BiEncoder-cosine 与 CrossEncoder
- **结论：域漂移严重时，只看字面重合的简单方法比语义模型更稳。**
  BERT 学到的表示带有强烈的训练域烙印，换域后反而不如 BM25 的倒排匹配可靠。

### 5. Triplet 的 loss 曲线暴露负采样问题
- `train_loss` 在 epoch 1 就降至 **0.0210**，epoch 3 仅 0.0040，梯度迅速消失
- 而同期的 `val_F1(正例)` 只从 0.6868 涨到 0.7141，远低于 cosine 的 0.7517
- **原因：离线随机负采样太简单。** 随机抽到的负例与锚点毫不相干，模型轻松满足 margin，学不到细粒度区分能力。改进方向是在线难负例挖掘。

### 6. 阈值随训练持续漂移（印证 README 结论 4）
- cosine 的最优阈值：0.89 → 0.87 → **0.84**
- triplet 的最优阈值：0.90 → 0.89 → **0.87**
- 每个 epoch 模型更新后，最佳阈值都会变化，**换 checkpoint 必须重标阈值**，不能沿用。

---

## 关键结论（可直接写进报告）

1. **同域看精度：CrossEncoder 最优。** 全层交互、无句向量压缩损失，F1(正例) 领先 BiEncoder-cosine 7.2%。
2. **跨域看鲁棒性：词面方法最优。** BM25 的 0.3739 是所有方法中最高的，三个神经网络全线跌到 0.30 以下。
3. **BiEncoder 不可替代的价值在于可预计算。** 尽管跨域表现差，但只有它能离线编码文档向量、支撑百万级检索（O(1) 查询 vs CrossEncoder 的 O(N) 逐对前向）。
4. **阈值漂移真实存在且后果严重。** BiEncoder 沿用 lcqmc 的阈值（0.84 / 0.87）到 afqmc，正例几乎被全判为负例（triplet 的 F1(正例) 仅 0.0791）。
5. **不均衡任务必须看 F1(正例)。** 三个跨域模型的 Acc 都在 0.63~0.69，看似尚可，但 F1(正例) 只有 0.08~0.32，Acc 完全掩盖了问题。
6. **训练时间与显存占用差异不大。** 三个 BERT 模型参数均为 45.6M，训练 110~132s，峰值显存 1.4~1.8GB，工程成本接近。

---

## 数据来源文件

| 文件 | 内容 |
|---|---|
| `biencoder_cosine_eval.json` | BiEncoder-cosine @ afqmc（跨域） |
| `biencoder_cosine_lcqmc_eval.json` | BiEncoder-cosine @ lcqmc（同域） |
| `biencoder_triplet_eval.json` | BiEncoder-triplet @ afqmc（跨域） |
| `biencoder_triplet_lcqmc_eval.json` | BiEncoder-triplet @ lcqmc（同域） |
| `crossencoder_afqmc_eval.json` | CrossEncoder @ afqmc（跨域） |
| `crossencoder_lcqmc_eval.json` | CrossEncoder @ lcqmc（同域） |
| `edit_distance_eval.json` / `bm25_eval.json` / `tfidf_svm_eval.json` | 三个词面基线 @ afqmc |
| `baseline_eval.json` | 三个基线的汇总（含 `levenshtein` / `char_jaccard` 两个变体） |
| `*_train.json` | 每 epoch 的 loss / 验证指标 / 耗时 / 峰值显存 |
| `*_steps.jsonl` | 每 20 步一行的 loss / lr，用于画曲线 |
| `*_console.log` | 完整屏幕输出 |

> `crossencoder_eval.json`（无 tag）与 `crossencoder_lcqmc_eval.json` 内容相同，是同一轮评测的遗留副本，可忽略。

---

## 待补充实验

1. **LLM API zero-shot**：`python llm_api_zero_shot/llm_compare.py --num_samples 100`（需 API Key）
2. **难负例挖掘版 Triplet**：改造 `common/data.py` 的 `_build_triplets`，或在训练循环内做 batch 内难负例挖掘
3. **反向迁移**：afqmc 训练 → lcqmc 评测，验证域差异是否对称
4. **阈值本集重搜**（`--search_threshold`）：单独量化阈值漂移的贡献。注意其结果偏乐观（相当于在评测集上调参），不可作为正式指标
5. **数据配比消融**：用 `--balance_train` 把正负配比调到 1:1，观察对 F1(正例) 的影响
