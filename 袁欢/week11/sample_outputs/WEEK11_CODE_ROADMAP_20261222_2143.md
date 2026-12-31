# Week 11（记忆与技能）代码学习路径导读

> 生成时间：2026-12-22 21:43 | 扫描目标：`week11-记忆与技能/week11-记忆与技能`
> 核心思想：**窗口是固定大小的缓冲区，记忆系统就是它的进出管理；技能系统把「怎么做」做成三层渐进式披露的文件。**

---

## 一、目录三大板块与阅读优先级

| 优先级 | 板块 | 包含核心脚本数 | 应该学什么 |
|---|---|---:|---|
| **P0** | `code/` 本周新增核心（`skills/`、`memory/`、`harness/`、`_probe_memory/`） | 17 | 渐进式 Skill 注册、MD+SQLite 长期记忆、上下文预算记账与 5 种压缩策略 |
| **P1** | `code/eval/` 压缩与评测模块 | 6 | 同一录制轨迹下 5 种压缩策略的累计 token 与合法性对比 |
| **P1** | `skills/` Playbook 范本（共 5 份 `SKILL.md`） | 1 | 如何把流程顺序、红线与自动验收脚本写进可复用 Skill |
| **P2** | `补充上节课_langchain_rag/` 框架对照 | 8 | 用 LangChain 1.x 重写手写 RAG，看清框架能省什么、替不了什么 |
| **可跳过** | `code/` 复用自 Week 9–10 的底座（`tools/`、`knowledge/`、`modes/`、`service/`） | 33 | 与前两周高度一致，初读 Week 11 时不必从头重看 |

---

## 二、推荐 4 步源码精读顺序（附真实文件与核心类/函数）

### 第 1 步：技能注册表与三层渐进式披露（最轻最快）
- 先读 `code/skills/company_compare/SKILL.md` 熟悉 frontmatter（`name / description / when_to_use / triggers`）。
- 再精读 `code/skills/registry.py`（`list_skills` / `index_block` / `match` / `load` / `propose`）并运行 `test_registry.py` 验证索引层 vs 正文层 token 节省。

### 第 2 步：长期记忆（Markdown 真相源 + SQLite 派生视图）
- 按顺序读：`memory/schemas.py` → `memory/md_store.py` → `memory/store.py` → `memory/read.py`（重点看偏好为何无条件注入）→ `memory/write.py`（写入审核闸门 `gate()`）。

### 第 3 步：上下文窗口进出管理与压缩策略（本周最硬核）
- 逐段精读 `harness/context.py`（`TokenCounter`、`Ledger`、`ResultStore` 无损外置句柄、`ContextManager.build` 五种压缩策略与 `tool_call/tool_result` 配对约束）。
- 再读 `harness/react.py` 看 `ContextManager` 如何嵌入 Agent 循环，最后看 `eval/compare_strategies.py` 实测数据。

### 第 4 步：横向对照与 Playbook 迁移
- 阅读 `skills/README.md` 与 `teaching_project_playbook/SKILL.md`，对照自己设计的 Skill 检查三层结构。
- 阅读 `补充上节课_langchain_rag/README.md` 与 `rag_chain.py`，梳理 LangChain 1.x 的三大边界坑。

---

## 三、扫描到的 Week 11 核心文件索引

### 1. `code/` 本周新增核心模块（P0 必读）

| 文件路径 | 行数 | 核心类 / 函数 |
|---|---:|---|
| `week11-记忆与技能/week11-记忆与技能/code/main.py` | 114 | `def make_printer(), def main()` |
| `week11-记忆与技能/week11-记忆与技能/code/_probe_memory/probe.py` | 232 | `def call(), def p1_coref(), def p2_pref(), def p3_pollution(), def main()` |
| `week11-记忆与技能/week11-记忆与技能/code/harness/context.py` | 513 | `class TokenCounter(__init__, exact, count, count_json), class Turn(to_message), class Block(), class Ledger(add, to_dict), class ResultStore(__init__, put, get, __len__)` |
| `week11-记忆与技能/week11-记忆与技能/code/harness/react.py` | 265 | `class ToolProvider(openai_tools, call), def _noop(), def default_system_prompt(), def run_agent(), def _dump_turns()` |
| `week11-记忆与技能/week11-记忆与技能/code/harness/test_context.py` | 292 | `def check(), class CharCounter(__init__, count, count_json), def question(), def call_group(), def two_turns()` |
| `week11-记忆与技能/week11-记忆与技能/code/harness/test_react.py` | 199 | `def check(), class FakeProvider(__init__, openai_tools, call), def tool_call(), def make_chat(), def main()` |
| `week11-记忆与技能/week11-记忆与技能/code/memory/md_store.py` | 130 | `def ensure_file(), def append(), def load(), def path_for(), def reset()` |
| `week11-记忆与技能/week11-记忆与技能/code/memory/read.py` | 73 | `def recall()` |
| `week11-记忆与技能/week11-记忆与技能/code/memory/schemas.py` | 75 | `def now_iso(), class Candidate(), class MemoryEntry(brief), def is_valid_kind()` |
| `week11-记忆与技能/week11-记忆与技能/code/memory/seed_demo.py` | 55 | `def ensure_demo_entries()` |
| `week11-记忆与技能/week11-记忆与技能/code/memory/selftest.py` | 98 | `def check(), def main()` |
| `week11-记忆与技能/week11-记忆与技能/code/memory/store.py` | 437 | `class MemoryStore(__init__, _connect, _init_db, new_session), def _split_terms(), def _search_terms(), def _recency_factor()` |
| `week11-记忆与技能/week11-记忆与技能/code/memory/test_read.py` | 102 | `def check(), class CharCounter(__init__, count), def main()` |
| `week11-记忆与技能/week11-记忆与技能/code/memory/test_write.py` | 104 | `def check(), def main()` |
| `week11-记忆与技能/week11-记忆与技能/code/memory/write.py` | 201 | `class GateResult(to_audit), class MemoryWriter(__init__, gate, write, _audit), def _parse_json_array()` |
| `week11-记忆与技能/week11-记忆与技能/code/skills/registry.py` | 138 | `def _parse(), def list_skills(), def index_block(), def _terms(), def triggers_of()` |
| `week11-记忆与技能/week11-记忆与技能/code/skills/test_registry.py` | 92 | `def check(), def main()` |

### 2. `补充上节课_langchain_rag/` 框架对照模块（P2 对照）

| 文件路径 | 行数 | 核心类 / 函数 |
|---|---:|---|
| `week11-记忆与技能/week11-记忆与技能/补充上节课_langchain_rag/build_index.py` | 209 | `def parse_args(), def build(), def main()` |
| `week11-记忆与技能/week11-记忆与技能/补充上节课_langchain_rag/rag_chain.py` | 432 | `def build_llm(), def build_prepare_chain(), def build_lcel_chain(), def build_classic_chain(), def print_citations()` |
| `week11-记忆与技能/week11-记忆与技能/补充上节课_langchain_rag/retrieve_demo.py` | 202 | `def parse_args(), def show_docs(), def main()` |
| `week11-记忆与技能/week11-记忆与技能/补充上节课_langchain_rag/common/config.py` | 197 | `def _is_model_dir(), def find_model_dir(), def index_dir_for(), class LLMConfigError(), def llm_settings()` |
| `week11-记忆与技能/week11-记忆与技能/补充上节课_langchain_rag/common/documents.py` | 266 | `def load_chunks_as_documents(), def load_pdf_documents(), def format_docs(), def brief(), def main()` |
| `week11-记忆与技能/week11-记忆与技能/补充上节课_langchain_rag/common/embeddings.py` | 258 | `class LocalEmbeddings(__init__, _auto_device, model, _encode), def get_embeddings(), def main()` |
| `week11-记忆与技能/week11-记忆与技能/补充上节课_langchain_rag/common/prompts.py` | 63 | `def build_chat_prompt(), def build_classic_prompt()` |
| `week11-记忆与技能/week11-记忆与技能/补充上节课_langchain_rag/common/retrievers.py` | 432 | `def jieba_preprocess(), def load_index_documents(), def load_vectorstore(), def filter_documents(), def build_filter_dict()` |

### 3. Week 11 内所有 `SKILL.md` 清单

- `week11-记忆与技能/week11-记忆与技能/code/skills/annual_report_check/SKILL.md`
- `week11-记忆与技能/week11-记忆与技能/code/skills/company_compare/SKILL.md`
- `week11-记忆与技能/week11-记忆与技能/code/skills/risk_scan/SKILL.md`
- `week11-记忆与技能/week11-记忆与技能/skills/teaching_deck_playbook/SKILL.md`
- `week11-记忆与技能/week11-记忆与技能/skills/teaching_project_playbook/SKILL.md`
