# 第十一周课下作业（week11）

## 作业要求与我的交付

> 自己制作一个自己用得上的 skill，然后运行一套 harness 来加载使用它。

- **技能**：`financial_claim_audit`（财报说法核验）
- **用途**：拿一段带数字和页码的财报摘要，对照年报原文逐项核验数字、同比、单位口径和引用页码；输出 `通过 / 不通过 / 待核实` 的证据表。
- **实际 harness**：安装进 **DeepSeek Harness** 的 user skills，并以 `skill(name="financial-claim-audit")` 成功加载、按技能完成了一次真实核验。
- **边界**：作业全部放在本目录 `week11/`。课堂的 `code/`、根目录 `skills/`、`补充上节课_langchain_rag/` 和 PPT 保持原样；课堂原测试 `skills.test_registry` 仍是 **13 通过 / 0 失败**，技能索引仍是 **152 tokens / 3 个技能**。

核心成果：给定一段“**三个数字都对、但声称全部见第 9 页**”的萤石网络 2024 年报摘要，按本技能核验得到
**通过 3 / 不通过 1 / 待核实 0**——数字均见第 8 页，第 9 页是「非经常性损益项目和金额」。

这正说明它解决的不是“再写一段分析”，而是把“数据对”和“出处对”分开检查。

---

## 1. 读完课堂材料后，我抓住的三点

1. **窗口是固定预算，不是越大越该往里塞。** 课堂原包实测 3 个技能索引 152 tokens、正文合计 1,500；
   7 个工具 schema 已要 2,146 tokens。所以新增技能应该只让**索引**常驻，正文命中才进来。
2. **三层渐进式披露**：索引说明“有什么、何时用”；正文放步骤 / 判定 / 输出 / 红线 / 自检；
   长表、口径与换算容差放 `references/`，用到再读。`when_to_use` 给模型看，`triggers` 给规则匹配，二者应分开写。
3. **技能要可验收，不能只讲理念。** 我按“触发（该用/不该用）→ 加载（真的进了 prompt）→ 照做（工具返回证据）→ 自检（计数和判定一致）”设计验收；
   没读到原文只能写“待核实”。这与课上“找不到 ≠ 错”“不能凭记忆”是同一原则。

课堂原有三个技能 `company_compare`、`annual_report_check`、`risk_scan` 负责“产出分析”，
却没有一个负责**成稿后的证据验收**。本作业补的是这个缺口。

## 2. 自制 skill 的设计

源目录：[skill/financial_claim_audit/](<skill/financial_claim_audit/>)

```
skill/financial_claim_audit/
├── SKILL.md                           # 索引 + 正文（步骤/判定/输出/红线/自检）
└── references/
    └── verification_rules.md           # 单位换算、四舍五入容差、口径陷阱、模板
```

frontmatter：

```yaml
name: financial_claim_audit
description: 逐条核验投研文稿里的财务数字、同比、单位和页码引用，输出有年报原文作证的结论清单
when_to_use: 用户给出带数字或页码的财报摘要、研报片段、投研纪要，要求核对、验算、查出处或判断引用是否准确时
triggers: 财报核验,研报核验,数字核验,年报数字对不对,年报出处,引用核对,查引用,页码不对,页码有误,验算
```

**正文按 5 步走**：拆原子说法 → 找原文 → 逐项比对 → 三态判定 → 紧凑输出。三条硬约束：

- **先拿原文再判定**：没有工具返回原文时只能去取原文；读不到的项只能写「待核实」。
- **页码是独立原子项**：三个数值全对，不代表“均见第 9 页”这句也通过。
- **工具边界**：只调用当前清单里真正存在的工具；不虚构工具，不拿记忆里的旧数字。

**第三层才放的难点**：`references/verification_rules.md` 写了 1 万元 = 10,000 元；
按草稿小数位对齐；`0.01 万元的半个末位是 50 元` 的四舍五入容差；营业收入 vs 营业总收入、
归母净利润 vs 净利润、合并 vs 母公司等口径；以及输出模板与自检。没有把它塞进正文。

### 自己为什么用得上

课程语料是 5 家公司 × 2023–2025 的 15 份年报、3,525 页。写摘要、转述给他人或交给同事前，
很自然会做一句「这段数字和页码帮我核一下，别整篇重写」。这个动作反复出现、步骤稳定、
有明确验收标准，适合沉淀成 skill；而且比再做一份“公司对比”更补短板。

## 3. 在 harness 中加载并使用

### 3.1 加载

本作业用的是当前实际运行的 **DeepSeek Harness（DSH）**：

1. 把 `skill/financial_claim_audit` 的安装副本放进 `C:\Users\gz16\.dsh\skills\financial-claim-audit`。
   DSH 的技能名必须是 kebab-case，所以只把安装副本 frontmatter 的 `name` 改为 `financial-claim-audit`，
   正文和 references 保持相同；[install_dsh_skill.ps1](<install_dsh_skill.ps1>) 可以重建这一步。
2. 当前会话的可用技能目录自动出现 `financial-claim-audit`；调用
   `skill(name="financial-claim-audit")` 成功返回正文和资源目录。**不是**把正文硬抄进回答。
3. 遇到“万元与元是否相等”的核验点时，才读第三层 `references/verification_rules.md`；
   然后按正文用 `pwsh` + Python 读年报 JSON，用 Decimal 复算。

### 3.2 核验结果

输入：萤石网络 2024 年报摘要——

> 2024 年营业收入 544,193.99 万元，同比增长 12.41%；归母净利润 50,392.77 万元，同比下降 10.52%；研发投入占营业收入 14.95%。以上数据均见年报第 9 页。

按 skill 产出的核验表（完整原文引句、复算与块级证据见 [evidence/dsh_skill_audit.md](<evidence/dsh_skill_audit.md>)）：

结论：**通过 3 / 不通过 1 / 待核实 0**

| 编号 | 草稿说法 | 判定 | 最短证据 |
|---|---|---|---|
| 1 | 2024 年营业收入 544,193.99 万元，同比增长 12.41% | 通过 | 萤石网络 2024 年第 8 页：「公司实现营业收入544,193.99 万元，较上年同期增长12.41%」；第 7 页表亦见 5,441,939,939.51 元、同比 12.41 |
| 2 | 归母净利润 50,392.77 万元，同比下降 10.52% | 通过 | 萤石网络 2024 年第 8 页：「归属于上市公司股东的净利润50,392.77 万元，较上年同期下降10.52%」；第 7 页表亦见 503,927,731.05 元、同比 −10.52 |
| 3 | 研发投入占营业收入 14.95% | 通过 | 萤石网络 2024 年第 8 页主要财务指标表：「研发投入占营业收入的比例（%） / 14.95」 |
| 4 | 以上数据均见年报第 9 页 | **不通过** | 上述数字都在第 8 页；第 9 页是「非经常性损益项目和金额」等。应为第 8 页（营收、归母净利润及同比也见第 7 页表） |

复算：营收同比 (5,441,939,939.51 − 4,841,065,620.27) / 4,841,065,620.27 × 100 = 12.41；
归母净利润同比 = (503,927,731.05 − 563,159,339.35) / 563,159,339.35 × 100 = −10.52；
5,441,939,939.51 元 ÷ 10,000 = 544,193.993951 万元，保留两位即 544,193.99；这是四舍五入，不是错误。
研发占比按年报披露值 14.95% 核对，没有假称自己重算了 R&D 费用；不写投资建议。

## 4. 数字与验收

### 4.1 token 账（Qwen3-0.6B 真 tokenizer，只读导入课堂 `TokenCounter`）

| 度量 | 结果 |
|---|---:|
| 课堂原 3 技能：索引 / 全部正文 | **152 / 1,500 tokens**（原基线） |
| 课下技能单独一个目录：索引 / 正文 / 第三层细则 | 87（含索引标题）/ **954** / **1,241** tokens |
| 与课堂 3 技能放入同一个临时四技能包：索引 / 全部正文 | **226 / 2,454 tokens** |
| 新增技能给索引带来的边际增加（226−152） | **+74 tokens** |

读法：**没命中时只多花约 74 tokens/轮的索引，而不是 954 tokens 的正文**；命中才加载正文；
第三层 1,241 tokens 的细则按需再读。把四个正文每轮全塞要 2,454；只常驻索引是 226（粗算省 90.8%）。
以上均由 [measure_skill.py](<measure_skill.py>) 现场生成 [evidence/skill_metrics.json](<evidence/skill_metrics.json>)，不是从旧 README 抄的数字。

### 4.2 触发与测试

| 检查 | 结果 |
|---|---|
| 课堂原有 `python -m skills.test_registry` | **13 / 0**（证明课堂目录仍是原版：3 个技能、152 / 1,500） |
| 课下作业 `tests/test_homework_skill.py` | **26 / 0**：4 条正例、6 条负例；索引/正文比、三态判定/红线/自检、第三层细则、工具名存在 |
| 课堂原有 `harness.test_react` | 22 / 0 |
| 课堂原有 `harness.test_context` | 63 / 0 |

课下测试只在**临时目录**里把课堂 3 个 `SKILL.md` 和本作业技能拼成四技能包，通过内存里替换 `skills.registry.SKILLS_DIR` 验证；
测试完还原并删掉临时目录，不向课堂 `code/skills/` 写任何文件。规则触发结果、token 账、日志都在 `evidence/`。

## 5. 怎么复现

在工作区根目录执行：

```powershell
$env:TOKENIZER_PATH = 'E:\python\第七周 抽取任务\week07\pretrain_models\Qwen3-0.6B'

# 1. 量 token 与触发（会在本作业 evidence 下更新 skill_metrics.json）
python -B week11\measure_skill.py

# 2. 验证课堂原测试没被破坏，再跑课下专项测试
cd code
python -B -m skills.test_registry
cd ..
python -B week11\tests\test_homework_skill.py

# 3. 安装到 DSH user skills（DSH 中实际加载；已安装时可省略）
powershell -NoProfile -ExecutionPolicy Bypass -File week11\install_dsh_skill.ps1 -Force
```

DSH 中对应的调用：`skill(name="financial-claim-audit")`。

## 6. 文件导航

```
week11/
├── README.md                         ← 本报告
├── install_dsh_skill.ps1             ← 安装副本到 DSH（只改安装副本的 name 一行）
├── measure_skill.py                  ← 只读量 token/触发，写 skill_metrics.json
├── skill/financial_claim_audit/
│   ├── SKILL.md                      ← 规范源
│   └── references/verification_rules.md
├── tests/test_homework_skill.py      ← 26 项专项验收
└── evidence/
    ├── dsh_skill_audit.md            ← 真实 harness 加载与核验结果
    ├── skill_metrics.json            ← token/触发机器可读证据
    ├── classroom_integrity.json      ← 还原后课堂文件清单与大小
    ├── tests_course_original.txt     ← 课堂原测试 13/0
    ├── tests_homework_skill.txt      ← 课下测试 26/0
    ├── tests_react.txt / tests_context.txt
```

## 7. 复盘

- **一个技能值不值得留，看它有没有把“容易漏的判断”变成固定步骤。** 这次最有用的是把页码拆成独立项，
  否则三个正确数字会拖着错误出处一起被“通过”。
- **三层披露是一笔 token 经济账。** 74 tokens 的索引增量与 954 tokens 的命中正文不是一回事；
  能用索引解决的，不应该常驻正文，更不应该把细则铺进 system。
- **“加载成功”和“会照做”要分别验证。** 有索引、有正文，还要有真实问题上的输出证据；
  这次 DSH 真实调用得到 3 通过 / 1 不通过 / 0 待核实，这才是作业的“用起来”部分。
- **作业必须与课堂材料隔离。** 课堂 `code/`、`skills/` 是教材，不是让我往里加东西的提交目录；
  只读导入其原版 registry/TokenCounter 做验证，自己的技能与证据都放本作业目录。
