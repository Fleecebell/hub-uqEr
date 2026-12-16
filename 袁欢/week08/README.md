# BQ 六种方法：代码与结果提交包

本包对应：BiEncoder+Cosine、BiEncoder+Triplet、CrossEncoder、BM25、编辑距离/字符Jaccard、TF-IDF+线性分类器。
六组方法已全部执行BQ验证和测试；编辑距离组中的两个变体均有独立结果。

**不含任何模型文件。** 本包保留实验代码、BQ课程数据、训练/评估日志、指标、逐条预测、典型错误及图表。

## 先看哪些文件

- `docs/BQ六种方法实验报告.md`：主报告，包含六组验证/测试指标、两个规则变体、配置和结论。
- `results/current_run/six_methods_summary.csv`：六组方法×验证/测试，共12行，UTF-8 BOM，可用Excel打开。
- `results/current_run/six_methods_summary.json`：同一份主表的JSON。
- `results/current_run/six_methods_comparison.png`：方法对比图。
- `results/current_run/test_confusion_matrices.png`：六组测试混淆矩阵。
- `results/current_run/<方法>/`：详细指标、逐条预测、典型错误；编辑距离组再分两个变体目录。
- `results/training_and_previous_evaluations/`：2026-11-30三种BERT的原始训练日志及当时评估记录。
- `docs/执行核对记录.json`：逐条预测复算结果与文件检查。
- `FILE_MANIFEST.json`、`SHA256SUMS.txt`：包内文件清单与SHA-256。

## 执行范围和时间

三种BERT已在2026-11-30分别用BQ的10,000条训练采样训练3轮，本次复用这些权重，重新执行六种方法的评估。
本次运行：2026-12-02 14:17:47至2026-12-02 14:21:23（北京时间），约3.6分钟。
本次三种基线已重新执行，其中SVM重新拟合；全部测试指标均使用验证阶段确定的配置和阈值。
LLM API zero-shot和级联系统未列入图中的六个已跑方法，本包范围对应这六组。

## 目录

```text
code/                         与六种方法相关的源代码及依赖
  common/                     数据、模型、阈值、指标、日志
  biencoder/                  Cosine/Triplet训练与评估
  crossencoder/               CrossEncoder训练与评估
  baseline/                   BM25、编辑距离/Jaccard、TF-IDF+SVM
  tools/run_bq_six_methods.py  本次统一执行入口
data/bq_corpus/               10,000训练采样、8,620验证、8,620测试
results/current_run/          本次六组完整评估结果
results/training_and_previous_evaluations/  三种BERT的既有运行证据
docs/                        报告、数据说明、核对记录
```

## 环境与依赖

本次实测：Python 3.10.11，PyTorch 2.6.0+cu118，Transformers 4.51.3，
scikit-learn 1.5.1，NumPy 2.2.6，Matplotlib 3.9.2；显卡NVIDIA GeForce GTX 1660 Ti。
包内不包含虚拟环境，也不依赖原机 `.runtime` 目录；在自己的Python环境中安装 `code/requirements.txt`。
下列命令中的 `python` 需指向准备好的环境，中文路径建议启用UTF-8。

```powershell
python -m pip install -r "code/requirements.txt"
```

使用NVIDIA CUDA 11.8环境时，可先按官方PyTorch安装方式安装对应构建，再安装其余依赖：

```powershell
python -m pip install "torch==2.6.0" --index-url "https://download.pytorch.org/whl/cu118"
python -m pip install -r "code/requirements.txt"
```

以上是复现指导，提交包没有再次安装依赖或更改系统环境。

## 复现：三个字面/机器学习基线

在本提交文件夹下运行，不需要BERT权重。旧课程baseline脚本默认会在当前评估集找阈值并写共享日志，
本次提交请使用统一入口，才能得到验证集标定、测试集固定阈值和独立输出目录。

```powershell
$env:PYTHONUTF8="1"
python -u "code/tools/run_bq_six_methods.py" --data_dir "data/bq_corpus" --methods bm25 edit_distance tfidf_svm --output_dir "results/reproduce_baselines"
```

该入口复用课程baseline中的打分函数和特征逻辑，统一处理阈值、记录和输出；不会覆盖课程原来的共享baseline_eval.json。
每次复现请使用尚无run_state.json的新输出目录。

## 复现：六组方法

由于按要求未附模型，BERT评估需自行提供中文预训练BERT和对应微调checkpoint；
也可从预训练BERT重新训练3轮。支持CPU，但耗时会增加。

### 已有本项目微调权重

`--checkpoint_dir`应指向包含以下三个文件的目录：

```text
biencoder_cosine_bq_corpus_10k_20261130_best.pt
biencoder_triplet_bq_corpus_10k_20261130_best.pt
crossencoder_bq_corpus_10k_20261130_best.pt
```

把下面两个示例路径换成自己的实际路径后运行：

```powershell
$env:PYTHONUTF8="1"
python -u "code/tools/run_bq_six_methods.py" --data_dir "data/bq_corpus" --bert_path "D:/models/bert-base-chinese" --checkpoint_dir "D:/models/bq_checkpoints" --checkpoint_tag "bq_corpus_10k_20261130" --output_dir "results/reproduce_six"
```

### 仅有预训练BERT，先训练再评估

使用 `--train_missing`，微调权重会在本地运行时新生成到code/outputs/checkpoints（它们不在本提交包内）。
此模式保留默认checkpoint目录，使用新的tag；训练会产生三份模型和训练日志。

```powershell
$env:PYTHONUTF8="1"
python -u "code/tools/run_bq_six_methods.py" --data_dir "data/bq_corpus" --bert_path "D:/models/bert-base-chinese" --checkpoint_tag "bq_reproduction" --train_missing --output_dir "results/reproduce_six_trained"
```

不同机器、依赖和随机性可能导致重训指标不同；已有权重本次复评与先前指标一致。
本次原机完整命令见results/current_run/run_state.json中的argv，环境与每组耗时也在该文件中。

## 数据与文件说明

数据为现有课程快照，沿用原样文件；不是BQ完整训练集，未重新划分。
SHA-256、样本数、正负例数量见results/current_run/dataset_manifest.json；来源说明见docs/数据说明.md。
预测文件row_id从0开始，映射到data/bq_corpus中对应validation/test文件的JSONL行。
训练日志和评估JSON保留执行时绝对路径，便于追溯；路径记录不代表包内包含权重。

本提交包不含AFQMC、LCQMC结果、不含API密钥、不含运行环境、不含任何预训练/微调模型或SVM序列化模型。
