# Week 11 作业：新增「Week 11 代码学习路径与全课程学习计划」Skill

## 1. 作业目标与课程知识点对应

本次作业围绕 Week 11（记忆与技能：上下文窗口的进出管理）的核心工程机制，新增一个可独立复用的 **`week11_study_planner`** Skill，用于自动扫描并输出：
1. **Week 11 代码学习路径**（`WEEK11_CODE_ROADMAP.md`）：拆解 `week11-记忆与技能` 下的三大板块（`code/` 本周新增核心、`skills/` Playbook 范本、`补充上节课_langchain_rag/` 框架对照），给出 4 步精读顺序、精确文件行数与类/函数清单，并标出可跳过的 Week 9–10 复用模块。
2. **全课程系统学习计划**（`COURSE_STUDY_PLAN.md`）：自动扫描项目内所有已有周次，生成全课程阶段图、Week 11 专项 3 天打卡计划、2 周融会贯通路线与验收自检清单。

### 与 Week 11 课程知识点的对应关系
- **三层渐进式披露**：
  - 第 1 层（索引层）：`SKILL.md` frontmatter（`name / description / when_to_use / triggers`），每轮常驻仅占 **107 tokens**；
  - 第 2 层（正文层）：`SKILL.md` 核心步骤、输出规范、自检与常见坑（**1,062 tokens**，命中后按需加载）；
  - 第 3 层（引用与脚本层）：`references/` 模板指南（**1,910 tokens**）+ `scripts/scan_week11_and_course.py` 确定性扫描生成脚本，未命中时节省 **96.5%** 上下文预算。
- **规则触发与模型判断分离**：将给模型看的 `when_to_use` 与给规则匹配器用的 `triggers` 显式拆分，接入 Week 11 原生 `skills/registry.py` 实现零成本精准触发。
- **最小依赖独立交付**：仅从 Week 11 `code/` 抽离真正依赖的两个纯标准库模块（`skills/registry.py` 与 `harness/context.py`），不捆绑重模型权重、虚拟环境或与作业无关的工具代码。

---

## 2. 目录结构

```text
week11_study_planner_skill/
├── README.md                                  # 本文件：作业说明与实测结果
├── requirements.txt                           # 零第三方依赖说明（纯 Python 3.10+ 标准库）
├── run_homework_demo.py                       # 【本次新增】一键端到端验证与演示脚本
├── harness/
│   ├── __init__.py                            # 【复用 Week 11】
│   └── context.py                             # 【复用 Week 11】TokenCounter & 上下文管理
├── skills/
│   ├── __init__.py                            # 【复用 Week 11】
│   ├── registry.py                            # 【复用 Week 11】三层渐进式 Skill 注册表
│   └── week11_study_planner/                  # 【本次新增】核心作业 Skill（零硬编码路径，可直接复制到 .agents/skills/ 使用）
│       ├── SKILL.md                           # 第 1 层索引 + 第 2 层流程/规范/自检
│       ├── references/                        # 第 3 层按需参考模板
│       │   ├── week11_code_roadmap_guide.md   # Week 11 三板块精读指南
│       │   └── course_study_plan_template.md  # 全课程学习计划模板
│       └── scripts/
│           └── scan_week11_and_course.py      # 扫描 Week 11 与全课程目录并自动生成两份 MD
└── sample_outputs/                            # 【实跑产物】端到端运行生成的两份样例文档
    ├── WEEK11_CODE_ROADMAP.md                 # Week 11 代码学习路径样例
    └── COURSE_STUDY_PLAN.md                   # 全课程学习计划样例
```

---

## 3. 环境与配置

- **运行环境**：Python 3.10+，**仅依赖标准库**，无需执行 `pip install`，无需联网或 API Key。
- **跨平台可移植**：代码与 `SKILL.md` 均未硬编码任何本机绝对路径，可在 Windows / macOS / Linux 下直接解压运行。

---

## 4. 快速运行与验证命令

在当前作业目录根目录执行：

```bash
# 1. 完整自测 + 自动扫描上级课程目录并重新生成两份 Markdown（若放在 <PROJECT_ROOT>/homework/ 下会自动识别）
python run_homework_demo.py

# 2. 若解压到独立位置，显式指定包含 week11* 的课程目录
python run_homework_demo.py --project-root "<你的课程项目根目录>"

# 3. 仅测试 Skill 注册表与渐进式披露（不扫描外部目录）
python run_homework_demo.py --skip-generate

# 4. 直接调用 Skill 内置脚本向任意目录输出两份带时间戳的 Markdown
python skills/week11_study_planner/scripts/scan_week11_and_course.py --root "<你的课程项目根目录>" --generate --out-dir "./my_docs" --timestamp
```

---

## 5. 实测验证结果

在当前目录（独立清空 `PYTHONPATH`）实测 `python run_homework_demo.py` 输出如下：

```text
=== [1] 三层渐进式披露：Token 开销对比 ===
  [PASS] 注册表发现 week11_study_planner
      第 1 层常驻索引 : 107 tokens
      第 2 层 SKILL 正文: 1062 tokens
      第 3 层 references: 1910 tokens
      未命中时节省比例 : 96.5% (仅付 107 / 3079 tokens)
  [PASS] 索引层显著小于正文+参考总量

=== [2] 规则触发精准率测试 (skills.registry.match) ===
  [PASS] 「帮我总结 week11 的代码学习路径」 -> ['week11_study_planner']
  [PASS] 「给我制定整个课程的学习计划和复习计划」 -> ['week11_study_planner']
  [PASS] 「记忆与技能这一周的代码应该怎么看代码」 -> ['week11_study_planner']
  [PASS] 「贵州茅台 2024 年营业收入是多少」 -> 不触发
  [PASS] 「把这段英文翻译成中文」 -> 不触发

=== [3] 正文按需加载与兜底测试 (skills.registry.load) ===
  [PASS] 按名加载返回完整步骤与自检
  [PASS] 不存在的技能返回空串不抛异常

=== [4] 端到端执行 Skill 脚本生成两份 Markdown ===
      Course weeks found : [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
      Week 11 modules    : core_new=17, eval=6, reused=33, langchain=8, skills=5
  [PASS] 扫描与生成脚本退出码为 0
  [PASS] 产出 WEEK11_CODE_ROADMAP.md 非空
  [PASS] 产出 COURSE_STUDY_PLAN.md 非空

最终自测结果：12 通过 / 0 失败
```
