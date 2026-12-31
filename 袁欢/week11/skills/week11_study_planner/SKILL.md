---
name: week11_study_planner
description: 总结 Week 11（记忆与技能）目录的源码架构与代码学习路径，并结合整个课程进度输出系统化的课程学习计划与复习路线
when_to_use: 用户要求总结 week11（记忆与技能）的代码学习路径、梳理 week11 源码阅读顺序，或制定/更新整个 AI 大模型课程的系统学习计划与复习路线
triggers: 学习路径,代码路径,学习计划,复习计划,week11,记忆与技能,怎么看代码,课程计划
version: 1
---

# Week 11 代码学习路径与全课程学习计划生成 Skill

**目标**：为学习者输出两份高信息密度、可直接落地执行的 Markdown 学习材料：
1. **Week 11 代码学习路径（`WEEK11_CODE_ROADMAP`）**：吃透 `week11-记忆与技能` 下的三大块（`code/` 上下文压缩与记忆技能主工程、`skills/` Playbook 规范、`补充上节课_langchain_rag/` 框架对照），标出必读顺序、核心类/函数、数据流与跳过清单。
2. **整个课程学习计划（`COURSE_STUDY_PLAN`）**：结合项目内所有已有周次（如 `课前预习`、`week2`–`week11` 及后续新周次），给出「前置地基回顾 → Week 11 记忆与技能深潜 → 后续进阶实战」的分阶段可打卡学习计划。

---

## 步骤

1. **动态定位路径（严禁写死本机路径）**：
   - 课程根目录 `<PROJECT_ROOT>` 默认取当前活动工作区根目录（或用户本轮提供的路径）。
   - 自动在 `<PROJECT_ROOT>` 下定位 `week11*` 目录（兼容单层或双层嵌套的 `week11-记忆与技能/week11-记忆与技能/` 结构）。
2. **先跑扫描脚本获取真实文件与符号事实**：
   ```bash
   python "<SKILL_DIR>/scripts/scan_week11_and_course.py" --root "<PROJECT_ROOT>" --week11-dir "<WEEK11_DIR>"
   ```
   - 核对 `week11` 内真实存在的子模块、文件行数、顶层 `class`/`def` 与 `README.md` 清单，以及全课程已覆盖周次列表。
3. **按需读取第 3 层参考模板（渐进式披露）**：
   - 生成 Week 11 代码学习路径时，读取 [week11_code_roadmap_guide.md](./references/week11_code_roadmap_guide.md)。
   - 生成整个课程学习计划时，读取 [course_study_plan_template.md](./references/course_study_plan_template.md)。
4. **生成两份文档（保留旧版，支持时间戳输出）**：
   - 可调用 `scan_week11_and_course.py --generate --out-dir "<OUT_DIR>"` 快速生成结构化底座草案，再结合当前真实源码细节精修润色，输出 `WEEK11_CODE_ROADMAP` 与 `COURSE_STUDY_PLAN` 两份 Markdown 文档（如目标文件已存在则追加 `_YYYYMMDD_HHMM` 时间戳保留旧版）。
5. **显式回告**：在最终回复中明确说明本次触发并使用了 **`week11_study_planner`** Skill，并列出生成的两份文档路径与核心阅读入口。

---

## 输出规范

- **Week 11 代码学习路径**必须包含：三块目录总览、**「先读哪 5 个核心文件」**（含相对路径、行数、核心类/函数）、上下文组装与压缩数据流、LangChain 1.x 与手写 RAG 对比阅读指南、以及可直接跳过的非核心文件清单。
- **整个课程学习计划**必须包含：全课程阶段地图（基于扫描到的真实周次）、每周/每天可执行打卡节奏（含对应要打开的源码或 `.html` 交互实验页）、Week 11 重点实操验收标准、以及后续 `week12+` 延伸学习方向。

---

## 自检

- [ ] 文档中所有相对路径均经过脚本扫描核对，真实存在且不含本机绝对路径
- [ ] 不包含任何真实 API Key / Token / 个人隐私配置
- [ ] Week 11 的三大块（`code/`、`skills/`、`补充上节课_langchain_rag/`）无一遗漏
- [ ] 全课程学习计划覆盖了 `<PROJECT_ROOT>` 下所有实际存在的 `week*` 周次
- [ ] 旧版文档已保留，未发生静默覆盖

---

## 常见坑

- `week11-记忆与技能` 解压后常见双层嵌套（`week11-记忆与技能/week11-记忆与技能/`），扫描时必须自动向下探测 `code/` 所在层级，不能写死单层路径。
- `code/` 复用了大量 Week 9/10 模块（`tools/`、`knowledge/`、`modes/`），代码路径必须明确指出**哪些是 Week 11 新增的核心文件、哪些是复用模块可直接跳过**，否则初学者会被 60+ 个文件淹没。
- 不要把 `SKILL.md` 正文写得过长而塞满模板细节——长模板一律留在 `references/`，守住第 1 层索引短、第 2 层流程清、第 3 层按需读的三层纪律。
