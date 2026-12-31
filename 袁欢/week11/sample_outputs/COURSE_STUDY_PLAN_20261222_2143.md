# AI 与大模型全栈课程 · 整体学习计划

> 生成时间：2026-12-22 21:43 | 自动扫描覆盖：课前预习 (4 个) + Week 2 ~ Week 11

---

## 一、全课程阶段总览与目录映射

```mermaid
flowchart LR
    S0["阶段0: Python 预习<br/>数据结构/HTTP/爬虫"] --> S1["阶段1: 底层原理 (W2-W5)<br/>梯度/LSTM/Transformer/SFT"]
    S1 --> S2["阶段2: NLP 工程 (W6-W8)<br/>分类/抽取/匹配 L0-L5"]
    S2 --> S3["阶段3: Agent 全栈 (W9-W11)<br/>工具协议/RAG图谱/记忆与技能"]
    S3 --> S4["阶段4: 进阶实战 (W12+)<br/>多Agent/对齐/部署/垂直项目"]
```

| 周次 | 项目目录 | 所属阶段 | 核心复习目标 |
|---|---|---|---|
| Week 2 | `week2-深度学习基本原理` | 阶段 1 · 底层原理 | 反向传播、损失函数、梯度下降与 PyTorch 训练闭环 |
| Week 3 | `week3-深度学习处理文本` | 阶段 1 · 底层原理 | Adam / Embedding / CNN / BiLSTM / Pooling / LayerNorm / Dropout |
| Week 4 | `week4-语言模型` | 阶段 1 · 底层原理 | N-gram → LSTM 语言模型 → Transformer 自注意力与 BERT |
| Week 5 | `week5-大模型初探` | 阶段 1 · 底层原理 | Causal Mask、KV Cache、SFT Loss Mask (-100)、LoRA 与 API 断路器 |
| Week 6 | `week6` | 阶段 2 · NLP 工程 | L0-L5 技术选型阶梯、短文本分类微调旋钮与 LoRA 实测 |
| Week 7 | `week7-信息抽取` | 阶段 2 · NLP 工程 | 事件抽取 BIO/CRF/硬约束、生成式五道校验与业务域迁移 |
| Week 7 | `week7-安全公告证据抽取` | 阶段 2 · NLP 工程 | 事件抽取 BIO/CRF/硬约束、生成式五道校验与业务域迁移 |
| Week 8 | `week8-文本匹配` | 阶段 2 · NLP 工程 | BiEncoder O(1) 召回 + CrossEncoder O(N) 精排 + BM25 语义底座 |
| Week 9 | `week9-Agent与工具` | 阶段 3 · Agent 全栈 | Agent = Model + Harness、ReAct、FC/CLI/MCP 与返回即提示词 |
| Week 10 | `week10` | 阶段 3 · Agent 全栈 | PDF 保表解析、混合 RAG + RRF、GraphRAG 否证与 2x2 归因评测 |
| Week 11 | `week11-记忆与技能` | 阶段 3 · Agent 全栈 | 上下文窗口进出管理、三层渐进式 Skill、MD+SQLite 记忆与无损/有损压缩 |

---

## 二、Week 11 专项 3 天精学打卡计划

| 天数 | 核心专题 | 动手任务 | 学会验收标准 |
|---|---|---|---|
| **Day 1** | Skill 三层渐进式披露 | 精读 `skills/registry.py`，运行 `test_registry.py`，并设计/验证一个自定义 Skill | 能算清索引层 vs 正文层 token 省了多少；能解释为何 `triggers` 与 `when_to_use` 必须分离 |
| **Day 2** | 长期记忆与写入闸门 | 精读 `memory/md_store.py`、`store.py`、`read.py`、`write.py` 并跑通 `selftest.py` | 能讲清 MD 真相源与 SQLite 派生视图的分工，及为何偏好不能走相似度检索 |
| **Day 3** | 上下文压缩与框架对照 | 精读 `harness/context.py` 与 `eval/compare_strategies.py`，对照阅读 `补充上节课_langchain_rag/` | 能对比无损外置换句柄与有损摘要的利弊，说出压缩后消息序列合法性的两条铁律 |

---

## 三、全课程 2 周融会贯通复习与进阶路线

- **第 1 周（原理 + NLP 底座串联）**：
  - Day 1–2：重温 W2–W5 的 5 种 Mask 演进（Padding / MLM / Causal / SFT `-100` / 约束解码）与手写模型。
  - Day 3–4：重温 W6–W8 的 L0–L5 选型阶梯，复盘分类、抽取、匹配三者的真实评测口径与混淆矩阵。
  - Day 5：重温 W9–W10，打通 ReAct 工具循环 + 混合 RAG + GraphRAG 完整链路。
- **第 2 周（Week 11 落地 + 垂直业务融合）**：
  - Day 1–3：完成上述 Week 11 三天专项精学与自定义 Skill 独立作业打包。
  - Day 4–5：将 W6–W11 组件融合进自己的垂直业务场景（如安全运营/投研助手），把高频 SOP 写成 `SKILL.md`。
  - 后续扩展（W12+）：多 Agent 协作编排、后训练对齐（DPO/GRPO）、vLLM 量化部署与线上可观测性评测。

---

## 四、阶段验收自检清单

- [ ] 能不看笔记画出从 Week 2 神经网络到 Week 11 Agent 记忆与技能的完整知识演进链
- [ ] 能独立为一个业务任务做出 L0–L5 选型决策，并给出对应的主指标与避坑方案
- [ ] 能用三层渐进式披露规范独立编写一个新的 `SKILL.md` 并通过注册表触发与加载测试
- [ ] 能在脱离原工程大目录的情况下，将每周作业精简打包进 `homework/` 并独立运行通过
