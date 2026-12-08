# week8 · 去重与相似（投研工作台第 3 周）

> 上课：2026-11-29（周日）
> 主线：**一个底座，三种用法** —— 去重 / 相似召回 / RAG 检索，共用「BiEncoder 召回 + CrossEncoder 精排 + 阈值」。
> 叙事：先合讲 Bi/Cross + O(1)/O(N) → 再分别讲两个模型的数据组织与训练目标 → BM25 作补充 → LLM API 只作介绍 → 前面扩应用场景。

## 一、本目录内容

| 路径 | 说明 |
|---|---|
| `week8_去重与相似.pptx` | 水印版课件（可直接讲课） |
| `code/` | 教学项目快照：`common/` + 每方法一个文件夹 + `service/` + `eval/` + `data/` + `outputs/logs/` |
| `README.md` | 本文件 |

## 二、内容结构

| 段 | 内容 |
|---|---|
| 00 开场 | 产品稿三连 → 能力拆解 → 六级阶梯 → 方法清单（Bi/Cross 在前）→ 验收 |
| 01 应用场景与任务定义 | 应用场景全景 → 三种输出/形态 → 数据 → 评测口径 |
| 02 两大范式 | 双塔 vs 交互 → **O(1) vs O(N)** → 精度/效率取舍 → 两阶段 → 选型/术语 |
| 03 BiEncoder 的训练 | 数据组织 → 难负例 → Cosine → Triplet → 池化 → 实测 → 训练工程 |
| 04 CrossEncoder 的训练 | 数据组织（同一份数据换读法）→ 二分类 CE → 退化 → 实测/badcase |
| 05 补充：词面方法 | 编辑距离/TF-IDF/BM25 → **BM25 对 TF-IDF 的公式改进** → BM25 的定位 → BM25 vs Bi vs Cross |
| 06 大模型：只作介绍 | zero-shot 三个硬伤 → LLM 当标注器 → 结论（生产形态是 Bi+Cross） |
| 07 L5 系统组合 | 一个底座三种用法 → 去重/相似/RAG → 年报检索实测 → 级联/接口/demo |
| 08 评测、难点、简历、收口 | 评测 → 难点 → 成本选型 → 简历 ×2 → 总结 → 作业 |

## 三、代码怎么跑

```bash
cd code
python biencoder/train.py   --loss cosine  --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
python biencoder/train.py   --loss triplet --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
python crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
python service/demo.py
```

- 训练日志三件套在 `code/outputs/logs/`：`<method>_train.json` / `_steps.jsonl` / `_console.log`。
- 学生课后画 loss 曲线：`pandas.read_json("outputs/logs/biencoder_cosine_steps.jsonl", lines=True)`。
- 数据说明见 `code/data/README.md`；`code/README.md` 有完整命令清单与目录说明。

## 四、本周的四个关键结论

1. **BiEncoder 训的是「embedding model」**：训练时成对、推理时分开；文档可预计算，所以能检索百万级。
2. **CrossEncoder 就是 reranker**：全层交互更准，但只能对 Top-100 精排，不能全库召回。
3. **不均衡任务必须看 F1(正例)**：AFQMC 负例占 69%，全判「不相似」也有 0.69 Acc。
4. **阈值随模型/域漂移**：换 checkpoint / 换数据都要重标；不同负例策略也会让阈值漂移。

## 五、与上一版的关系

上一版（纯方法课）保留「表示型 vs 交互型」骨架与实测数字；
本版换成产品主线讲法，并重排为「先合讲、再分讲、BM25 后置、LLM 只介绍」。

## 六、交付说明

- 课件由教师统一打水印、加密后上传网盘；本目录不含压缩包与密码。
- 课程提供的 `bert-base-chinese` 模型权重不随包分发，按 `code/README.md` 的说明放到 `pretrain_models/` 下即可。
- 训练产物（checkpoints）由学生自己跑出来，不随包分发。
