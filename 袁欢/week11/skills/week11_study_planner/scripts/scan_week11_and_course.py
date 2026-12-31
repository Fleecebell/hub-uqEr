#!/usr/bin/env python3
"""
scan_week11_and_course.py — Week 11 目录与全课程结构扫描及文档草案生成脚本
（供 week11_study_planner Skill 调用，零第三方依赖，零硬编码个人路径）

用法：
  # 仅扫描并打印摘要（自动向上探测项目根目录与 week11 目录）
  python scan_week11_and_course.py

  # 指定根目录扫描并生成两份结构化 Markdown 文档（保留旧版自动加时间戳）
  python scan_week11_and_course.py --root "<PROJECT_ROOT>" --generate --out-dir "<OUT_DIR>"
"""

import argparse
import ast
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

SKIP_DIRS = {
    ".venv", ".venv310", ".idea", ".git", "__pycache__", ".runtime",
    "portable_build", "pretrain_models", "models", "node_modules", "xxp",
    ".agents", ".cache", ".doc_backups", "homework",
}


def infer_default_root() -> Path:
    here = Path(__file__).resolve()
    parts = here.parts
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] in (".agents", ".agent", "_agents", "_agent", "homework") and i > 0:
            return Path(*parts[:i])
    return Path.cwd()


def parse_week_num(name: str):
    m = re.match(r"^week[\s_-]*(\d+)", name, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def find_week11_root(project_root: Path, explicit: str = "") -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = project_root / p
        if p.exists():
            return unwrap_nested_week11(p)
        return None
    for entry in sorted(project_root.iterdir()):
        if entry.is_dir() and parse_week_num(entry.name) == 11:
            return unwrap_nested_week11(entry)
    return None


def unwrap_nested_week11(p: Path) -> Path:
    """兼容 week11-记忆与技能/week11-记忆与技能/ 的双层解压目录。"""
    if (p / "code").is_dir():
        return p
    nested = p / p.name
    if nested.is_dir() and (nested / "code").is_dir():
        return nested
    for child in sorted(p.iterdir()):
        if child.is_dir() and (child / "code").is_dir():
            return child
    return p


def ast_summary(py_file: Path) -> dict:
    try:
        src = py_file.read_text(encoding="utf-8", errors="replace")
        lines = len(src.splitlines())
        tree = ast.parse(src)
        syms = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods = [
                    n.name for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                syms.append(f"class {node.name}({', '.join(methods[:4])})")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                syms.append(f"def {node.name}()")
        return {"lines": lines, "symbols": syms[:8]}
    except Exception as exc:
        return {"lines": 0, "symbols": [f"[ERR: {exc}]"]}


def scan_week11(week11_root: Path, project_root: Path) -> dict:
    blocks = {
        "code_core_new": [],      # skills/, memory/, harness/, _probe_memory/, main.py
        "code_eval": [],          # eval/
        "code_reused": [],        # common/, knowledge/, modes/, tools/, service/
        "playbook_skills": [],    # skills/ (outside code/)
        "langchain_rag": [],      # 补充上节课_langchain_rag/
    }
    pptx_files = []
    skill_mds = []

    for cur_str, dirs, files in os.walk(week11_root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and d not in ("data", "outputs"))
        cur = Path(cur_str)
        rel_cur = cur.relative_to(week11_root).as_posix()
        for fn in sorted(files):
            fp = cur / fn
            try:
                rel_from_proj = fp.relative_to(project_root).as_posix()
            except ValueError:
                rel_from_proj = fp.relative_to(week11_root).as_posix()
            rel_w11 = fp.relative_to(week11_root).as_posix()

            if fn.lower().endswith(".pptx"):
                pptx_files.append(rel_from_proj)
            if fn == "SKILL.md":
                skill_mds.append(rel_from_proj)

            if not fn.endswith(".py") or fn == "__init__.py":
                continue

            entry = {"path": rel_from_proj, "rel_w11": rel_w11, **ast_summary(fp)}
            if rel_w11.startswith("补充上节课_langchain_rag/"):
                blocks["langchain_rag"].append(entry)
            elif rel_w11.startswith("skills/"):
                blocks["playbook_skills"].append(entry)
            elif rel_w11.startswith("code/eval/"):
                blocks["code_eval"].append(entry)
            elif (
                rel_w11 in ("code/main.py",)
                or rel_w11.startswith("code/skills/")
                or rel_w11.startswith("code/memory/")
                or rel_w11.startswith("code/harness/")
                or rel_w11.startswith("code/_probe_memory/")
            ):
                blocks["code_core_new"].append(entry)
            elif rel_w11.startswith("code/"):
                blocks["code_reused"].append(entry)

    return {
        "week11_root_rel": (
            week11_root.relative_to(project_root).as_posix()
            if project_root in week11_root.parents or week11_root == project_root
            else week11_root.name
        ),
        "pptx_files": pptx_files,
        "skill_mds": skill_mds,
        "blocks": blocks,
    }


def scan_all_weeks(project_root: Path) -> dict:
    pre = []
    weeks = []
    for entry in sorted(project_root.iterdir()):
        if not entry.is_dir() or entry.name in SKIP_DIRS:
            continue
        wn = parse_week_num(entry.name)
        if wn is not None:
            weeks.append({"week": wn, "dir_name": entry.name})
        elif entry.name.startswith("课前预习"):
            pre.append(entry.name)
    weeks.sort(key=lambda x: (x["week"], x["dir_name"]))
    return {"pre_course": pre, "weeks": weeks}


def pick_output_path(out_dir: Path, base_name: str, force_timestamp: bool = False) -> Path:
    plain = out_dir / f"{base_name}.md"
    if not plain.exists() and not force_timestamp:
        return plain
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    candidate = out_dir / f"{base_name}_{ts}.md"
    idx = 2
    while candidate.exists():
        candidate = out_dir / f"{base_name}_{ts}_{idx}.md"
        idx += 1
    return candidate


def render_week11_roadmap_md(w11_info: dict, generated_at: str) -> str:
    b = w11_info["blocks"]
    lines = [
        "# Week 11（记忆与技能）代码学习路径导读",
        "",
        f"> 生成时间：{generated_at} | 扫描目标：`{w11_info['week11_root_rel']}`",
        "> 核心思想：**窗口是固定大小的缓冲区，记忆系统就是它的进出管理；技能系统把「怎么做」做成三层渐进式披露的文件。**",
        "",
        "---",
        "",
        "## 一、目录三大板块与阅读优先级",
        "",
        "| 优先级 | 板块 | 包含核心脚本数 | 应该学什么 |",
        "|---|---|---:|---|",
        f"| **P0** | `code/` 本周新增核心（`skills/`、`memory/`、`harness/`、`_probe_memory/`） | {len(b['code_core_new'])} | 渐进式 Skill 注册、MD+SQLite 长期记忆、上下文预算记账与 5 种压缩策略 |",
        f"| **P1** | `code/eval/` 压缩与评测模块 | {len(b['code_eval'])} | 同一录制轨迹下 5 种压缩策略的累计 token 与合法性对比 |",
        f"| **P1** | `skills/` Playbook 范本（共 {len(w11_info['skill_mds'])} 份 `SKILL.md`） | {len(b['playbook_skills'])} | 如何把流程顺序、红线与自动验收脚本写进可复用 Skill |",
        f"| **P2** | `补充上节课_langchain_rag/` 框架对照 | {len(b['langchain_rag'])} | 用 LangChain 1.x 重写手写 RAG，看清框架能省什么、替不了什么 |",
        f"| **可跳过** | `code/` 复用自 Week 9–10 的底座（`tools/`、`knowledge/`、`modes/`、`service/`） | {len(b['code_reused'])} | 与前两周高度一致，初读 Week 11 时不必从头重看 |",
        "",
        "---",
        "",
        "## 二、推荐 4 步源码精读顺序（附真实文件与核心类/函数）",
        "",
        "### 第 1 步：技能注册表与三层渐进式披露（最轻最快）",
        "- 先读 `code/skills/company_compare/SKILL.md` 熟悉 frontmatter（`name / description / when_to_use / triggers`）。",
        "- 再精读 `code/skills/registry.py`（`list_skills` / `index_block` / `match` / `load` / `propose`）并运行 `test_registry.py` 验证索引层 vs 正文层 token 节省。",
        "",
        "### 第 2 步：长期记忆（Markdown 真相源 + SQLite 派生视图）",
        "- 按顺序读：`memory/schemas.py` → `memory/md_store.py` → `memory/store.py` → `memory/read.py`（重点看偏好为何无条件注入）→ `memory/write.py`（写入审核闸门 `gate()`）。",
        "",
        "### 第 3 步：上下文窗口进出管理与压缩策略（本周最硬核）",
        "- 逐段精读 `harness/context.py`（`TokenCounter`、`Ledger`、`ResultStore` 无损外置句柄、`ContextManager.build` 五种压缩策略与 `tool_call/tool_result` 配对约束）。",
        "- 再读 `harness/react.py` 看 `ContextManager` 如何嵌入 Agent 循环，最后看 `eval/compare_strategies.py` 实测数据。",
        "",
        "### 第 4 步：横向对照与 Playbook 迁移",
        "- 阅读 `skills/README.md` 与 `teaching_project_playbook/SKILL.md`，对照自己设计的 Skill 检查三层结构。",
        "- 阅读 `补充上节课_langchain_rag/README.md` 与 `rag_chain.py`，梳理 LangChain 1.x 的三大边界坑。",
        "",
        "---",
        "",
        "## 三、扫描到的 Week 11 核心文件索引",
        "",
        "### 1. `code/` 本周新增核心模块（P0 必读）",
        "",
        "| 文件路径 | 行数 | 核心类 / 函数 |",
        "|---|---:|---|",
    ]
    for item in b["code_core_new"]:
        syms = ", ".join(item["symbols"][:5]) or "-"
        lines.append(f"| `{item['path']}` | {item['lines']} | `{syms}` |")

    lines.extend([
        "",
        "### 2. `补充上节课_langchain_rag/` 框架对照模块（P2 对照）",
        "",
        "| 文件路径 | 行数 | 核心类 / 函数 |",
        "|---|---:|---|",
    ])
    for item in b["langchain_rag"]:
        syms = ", ".join(item["symbols"][:5]) or "-"
        lines.append(f"| `{item['path']}` | {item['lines']} | `{syms}` |")

    lines.extend([
        "",
        "### 3. Week 11 内所有 `SKILL.md` 清单",
        "",
    ])
    for sm in w11_info["skill_mds"]:
        lines.append(f"- `{sm}`")
    lines.append("")
    return "\n".join(lines)


def render_course_plan_md(course_info: dict, generated_at: str) -> str:
    week_nums = sorted({w["week"] for w in course_info["weeks"]})
    week_span = f"Week {week_nums[0]} ~ Week {week_nums[-1]}" if week_nums else "未检测到 week* 目录"
    lines = [
        "# AI 与大模型全栈课程 · 整体学习计划",
        "",
        f"> 生成时间：{generated_at} | 自动扫描覆盖：课前预习 ({len(course_info['pre_course'])} 个) + {week_span}",
        "",
        "---",
        "",
        "## 一、全课程阶段总览与目录映射",
        "",
        "```mermaid",
        "flowchart LR",
        "    S0[\"阶段0: Python 预习<br/>数据结构/HTTP/爬虫\"] --> S1[\"阶段1: 底层原理 (W2-W5)<br/>梯度/LSTM/Transformer/SFT\"]",
        "    S1 --> S2[\"阶段2: NLP 工程 (W6-W8)<br/>分类/抽取/匹配 L0-L5\"]",
        "    S2 --> S3[\"阶段3: Agent 全栈 (W9-W11)<br/>工具协议/RAG图谱/记忆与技能\"]",
        "    S3 --> S4[\"阶段4: 进阶实战 (W12+)<br/>多Agent/对齐/部署/垂直项目\"]",
        "```",
        "",
        "| 周次 | 项目目录 | 所属阶段 | 核心复习目标 |",
        "|---|---|---|---|",
    ]
    stage_desc = {
        2: ("阶段 1 · 底层原理", "反向传播、损失函数、梯度下降与 PyTorch 训练闭环"),
        3: ("阶段 1 · 底层原理", "Adam / Embedding / CNN / BiLSTM / Pooling / LayerNorm / Dropout"),
        4: ("阶段 1 · 底层原理", "N-gram → LSTM 语言模型 → Transformer 自注意力与 BERT"),
        5: ("阶段 1 · 底层原理", "Causal Mask、KV Cache、SFT Loss Mask (-100)、LoRA 与 API 断路器"),
        6: ("阶段 2 · NLP 工程", "L0-L5 技术选型阶梯、短文本分类微调旋钮与 LoRA 实测"),
        7: ("阶段 2 · NLP 工程", "事件抽取 BIO/CRF/硬约束、生成式五道校验与业务域迁移"),
        8: ("阶段 2 · NLP 工程", "BiEncoder O(1) 召回 + CrossEncoder O(N) 精排 + BM25 语义底座"),
        9: ("阶段 3 · Agent 全栈", "Agent = Model + Harness、ReAct、FC/CLI/MCP 与返回即提示词"),
        10: ("阶段 3 · Agent 全栈", "PDF 保表解析、混合 RAG + RRF、GraphRAG 否证与 2x2 归因评测"),
        11: ("阶段 3 · Agent 全栈", "上下文窗口进出管理、三层渐进式 Skill、MD+SQLite 记忆与无损/有损压缩"),
    }
    for w in course_info["weeks"]:
        st, goal = stage_desc.get(w["week"], ("阶段 4 · 进阶拓展", "结合本周 PPT 与代码完成模块理解与独立作业落地"))
        lines.append(f"| Week {w['week']} | `{w['dir_name']}` | {st} | {goal} |")

    lines.extend([
        "",
        "---",
        "",
        "## 二、Week 11 专项 3 天精学打卡计划",
        "",
        "| 天数 | 核心专题 | 动手任务 | 学会验收标准 |",
        "|---|---|---|---|",
        "| **Day 1** | Skill 三层渐进式披露 | 精读 `skills/registry.py`，运行 `test_registry.py`，并设计/验证一个自定义 Skill | 能算清索引层 vs 正文层 token 省了多少；能解释为何 `triggers` 与 `when_to_use` 必须分离 |",
        "| **Day 2** | 长期记忆与写入闸门 | 精读 `memory/md_store.py`、`store.py`、`read.py`、`write.py` 并跑通 `selftest.py` | 能讲清 MD 真相源与 SQLite 派生视图的分工，及为何偏好不能走相似度检索 |",
        "| **Day 3** | 上下文压缩与框架对照 | 精读 `harness/context.py` 与 `eval/compare_strategies.py`，对照阅读 `补充上节课_langchain_rag/` | 能对比无损外置换句柄与有损摘要的利弊，说出压缩后消息序列合法性的两条铁律 |",
        "",
        "---",
        "",
        "## 三、全课程 2 周融会贯通复习与进阶路线",
        "",
        "- **第 1 周（原理 + NLP 底座串联）**：",
        "  - Day 1–2：重温 W2–W5 的 5 种 Mask 演进（Padding / MLM / Causal / SFT `-100` / 约束解码）与手写模型。",
        "  - Day 3–4：重温 W6–W8 的 L0–L5 选型阶梯，复盘分类、抽取、匹配三者的真实评测口径与混淆矩阵。",
        "  - Day 5：重温 W9–W10，打通 ReAct 工具循环 + 混合 RAG + GraphRAG 完整链路。",
        "- **第 2 周（Week 11 落地 + 垂直业务融合）**：",
        "  - Day 1–3：完成上述 Week 11 三天专项精学与自定义 Skill 独立作业打包。",
        "  - Day 4–5：将 W6–W11 组件融合进自己的垂直业务场景（如安全运营/投研助手），把高频 SOP 写成 `SKILL.md`。",
        "  - 后续扩展（W12+）：多 Agent 协作编排、后训练对齐（DPO/GRPO）、vLLM 量化部署与线上可观测性评测。",
        "",
        "---",
        "",
        "## 四、阶段验收自检清单",
        "",
        "- [ ] 能不看笔记画出从 Week 2 神经网络到 Week 11 Agent 记忆与技能的完整知识演进链",
        "- [ ] 能独立为一个业务任务做出 L0–L5 选型决策，并给出对应的主指标与避坑方案",
        "- [ ] 能用三层渐进式披露规范独立编写一个新的 `SKILL.md` 并通过注册表触发与加载测试",
        "- [ ] 能在脱离原工程大目录的情况下，将每周作业精简打包进 `homework/` 并独立运行通过",
        "",
    ])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Scan Week 11 and full course workspace; optionally generate study MDs.")
    ap.add_argument("--root", default="", help="Course project root (auto-detected if omitted).")
    ap.add_argument("--week11-dir", default="", help="Optional explicit path to week11 directory.")
    ap.add_argument("--generate", action="store_true", help="Write WEEK11_CODE_ROADMAP and COURSE_STUDY_PLAN MDs.")
    ap.add_argument("--out-dir", default="", help="Output directory when --generate is set (defaults to --root).")
    ap.add_argument("--timestamp", action="store_true", help="Always append _YYYYMMDD_HHMM suffix to output filenames.")
    ap.add_argument("--json-out", default="", help="Optional path to dump raw scan JSON.")
    args = ap.parse_args()

    project_root = Path(args.root).resolve() if args.root else infer_default_root()
    if not project_root.exists():
        print(f"[ERROR] Project root not found: {project_root}", file=sys.stderr)
        sys.exit(2)

    w11_root = find_week11_root(project_root, args.week11_dir)
    if not w11_root:
        print(f"[ERROR] Could not locate week11 directory under {project_root}", file=sys.stderr)
        sys.exit(1)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    w11_info = scan_week11(w11_root, project_root)
    course_info = scan_all_weeks(project_root)

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(
            json.dumps({"week11": w11_info, "course": course_info}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print(f"=== week11_study_planner Scan ({now_str}) ===")
    print(f"Project root       : {project_root}")
    print(f"Week 11 root       : {w11_info['week11_root_rel']}")
    print(f"Course weeks found : {sorted({w['week'] for w in course_info['weeks']})}")
    print(
        f"Week 11 modules    : core_new={len(w11_info['blocks']['code_core_new'])}, "
        f"eval={len(w11_info['blocks']['code_eval'])}, "
        f"reused={len(w11_info['blocks']['code_reused'])}, "
        f"langchain={len(w11_info['blocks']['langchain_rag'])}, "
        f"skills={len(w11_info['skill_mds'])}"
    )

    if args.generate:
        out_dir = Path(args.out_dir).resolve() if args.out_dir else project_root
        out_dir.mkdir(parents=True, exist_ok=True)
        p_road = pick_output_path(out_dir, "WEEK11_CODE_ROADMAP", force_timestamp=args.timestamp)
        p_plan = pick_output_path(out_dir, "COURSE_STUDY_PLAN", force_timestamp=args.timestamp)
        p_road.write_text(render_week11_roadmap_md(w11_info, now_str), encoding="utf-8")
        p_plan.write_text(render_course_plan_md(course_info, now_str), encoding="utf-8")
        print(f"Generated roadmap  : {p_road}")
        print(f"Generated plan     : {p_plan}")


if __name__ == "__main__":
    main()
