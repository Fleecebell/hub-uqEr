# Week 11（记忆与技能）代码学习路径精读指南

> 第 3 层参考文件：仅在生成或精修「Week 11 代码学习路径」时按需读取。

---

## 1. 先看全景：Week 11 目录里的三大独立板块

Week 11 目录通常包含三个清晰分离的部分，阅读时**切忌混在一起乱翻**：

| 板块 | 目录位置（相对 `week11` 根） | 核心定位 | 建议阅读优先级 |
|---|---|---|---|
| **板块 A · 记忆与技能主工程** | `code/` | 在 Week 9–10 投研 Agent 底座上，增量加入「上下文窗口预算与压缩 + MD/SQLite 长期记忆 + 三层渐进式 Skill」 | **P0（最核心）** |
| **板块 B · Playbook Skill 范本** | `skills/` | 两套完整工程级三层 Skill 样本（`teaching_deck_playbook` / `teaching_project_playbook`），展示如何用顺序+红线+验收固化 AI 工作流 | **P1（模仿写自己 Skill 的最佳范本）** |
| **板块 C · LangChain 1.x RAG 对照** | `补充上节课_langchain_rag/` | 独立用 LangChain 1.x 重写 Week 10 手写 RAG，对比框架省了什么、替不了什么及 3 个默认坑 | **P2（学完主线后横向对照）** |

---

## 2. 板块 A（`code/`）核心阅读路线：只盯本周新增的 4 条主线

`code/` 中约有 60+ 个 `.py` 文件，但其中 `knowledge/`、`tools/`、`modes/` 大多沿用自 Week 9–10。**初学者应直接跳过旧模块，按以下 4 步直击 Week 11 新增心脏**：

### 第 1 站：技能注册与渐进式披露（最轻最快，先建立成就感）
1. `code/skills/company_compare/SKILL.md` → 看懂一份规范 `SKILL.md` 的 `frontmatter`（`name/description/when_to_use/triggers`）和正文结构。
2. `code/skills/registry.py` → 精读 `list_skills()`、`index_block()`（第 1 层常驻索引）、`triggers_of()` & `match()`（规则匹配为何必须把 `triggers` 与 `when_to_use` 分开）、`load()`（第 2 层按需加载正文）、`propose()`（防同名覆盖膨胀）。
3. `code/skills/test_registry.py` → 跑一遍不联网自测，亲眼看索引层 vs 正文层的真实 token 节省对比。

### 第 2 站：长期记忆的双轨存储与写入闸门
1. `code/memory/schemas.py` + `code/memory/md_store.py` → 理解「Markdown 为人类可读可 diff 的真相源」。
2. `code/memory/store.py` → 理解「SQLite 为派生视图（状态、检索、审计）」，以及为何小规模不用向量库/FTS5（trigram 不支持 2 字中文词）。
3. `code/memory/read.py` → 精读 `recall()`：**为什么用户偏好（如“金额用万元”）必须无条件注入而绝不走相似度检索**。
4. `code/memory/write.py` → 精读 `MemoryWriter.gate()` 与 `extract()`（写入前审核闸门，防脏记忆污染）。
5. `code/memory/selftest.py` / `test_read.py` / `test_write.py` → 运行单元测试验证记忆闭环。

### 第 3 站：上下文窗口进出管理与五种压缩策略（本周最硬核！）
1. `code/harness/context.py` → **逐段精读**：
   - `TokenCounter`（真实 tokenizer 与估算式双口径）
   - `Block` & `Ledger`（上下文账本：精确记账每块花掉多少 token）
   - `ResultStore` & `_handle_turn()`（**无损外置核心**：把几千 token 工具长输出落盘，窗口仅留一行可读句柄 `[r_xxxx]`）
   - `ContextManager.build()` & `_compact()`（五种策略 `none / window / truncate / summary / externalize`，以及**`tool_call` 与 `tool_result` 同进同退**的合法消息序列约束）
2. `code/harness/react.py` → 看 `ContextManager`、长期记忆与技能加载如何无缝嵌入 ReAct 主循环。
3. `code/harness/test_context.py` & `code/eval/compare_strategies.py` → 看 5 种策略在同一条 16 轮录制轨迹上的累计 token 实测对比。

### 第 4 站：行为探针与对照模块（进阶巩固）
- `code/_probe_memory/probe.py`（指代消解 `p1_coref`、偏好遵循 `p2_pref`、污染防护 `p3_pollution` 三组实验）。
- 板块 B：`skills/README.md` → `skills/teaching_project_playbook/SKILL.md` → `references/pitfalls.md`。
- 板块 C：`补充上节课_langchain_rag/README.md` → `common/retrievers.py` → `rag_chain.py`（对比 `build_lcel_chain` vs `build_classic_chain`）。

---

## 3. 初学者可先跳过的目录/文件

- 复用旧模块：`code/knowledge/*`（除需回看 RAG 衔接外）、`code/tools/{market,news,download_*}.py`、`code/modes/*`
- 重产物与缓存：`data/` 原始年报与索引、`outputs/` 历史评测 JSON、`__pycache__/`
