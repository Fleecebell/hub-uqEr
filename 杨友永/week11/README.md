# week11 · AI 板块每日打分（ai-daily skill）

抓最近 24 小时 AI 资讯/政策 → 用 DeepSeek 打 0-100 的「对 A 股 AI 板块影响」预估分
→ 拉 A 股 AI 板块 & 核心股行情算实际分 → 对比得偏差。

## 快速开始

```bash
python skills/ai-daily/run_daily.py --step all
```

`.env` 里已有 `DEEPSEEK_API_KEY`。依赖：`pip install -r requirements.txt`。

## 四步

| 步骤 | 命令 | 产物 |
|---|---|---|
| ① 24h AI 资讯/政策 | `--step predict` | 30 条（含政策标记） |
| ② 预估分（DeepSeek 逐条 score 0-100 + importance 1-5） | 同上 | `预测分 = Σ(score×importance)/Σimportance` |
| ③ A 股 AI 板块行情 → 实际分 | `--step close` | 同花顺「人工智能」概念 + 28 只 AI 核心股 |
| ④ 偏差 | `--step compare`（close 会自动算） | `预估 − 实际`、相对偏差、结论 |

实际分公式：

```
涨跌分 = clip(50 + 板块涨幅% × 10)
广度分 = 上涨家数 / (上涨+下跌) × 100
资金分 = clip(50 + 净流入(亿) / 成交额(亿) × 200)
实际分 = 0.5×涨跌分 + 0.3×广度分 + 0.2×资金分
```

## 2026-12-23 实跑结果

| 项 | 值 |
|---|---:|
| 预估分（资讯） | **52.6** |
| 实际分（收盘） | **22.7** |
| 偏差（预估−实际） | **+29.9**（偏乐观） |
| 相对偏差 | 131.7% |

- 资讯 30 条（政策 2）→ 利好 12 / 利空 9 / 中性 9
- 同花顺「人工智能」-2.58%（排名 240/390），涨 109 / 跌 971，净流入 -197.34 亿，成交额 3193.8 亿
- 28 只核心股平均 -2.78%（涨 1 / 跌 27）；跌幅前 5：三六零 -6.74%、中际旭创 -6.38%…

报告：`data/ai_daily/2026-12-23.md` · 原始数据：`data/ai_daily/2026-12-23.json`

## 目录

```
week11/
├── .env                     DeepSeek Key
├── config.py                读 .env → api_key / model
├── requirements.txt
├── skills/ai-daily/
│   ├── SKILL.md             技能说明（口径、命令、cron）
│   ├── news.py              ① 资讯抓取 + 24h 过滤 + AI 关键词
│   ├── scoring.py           ② DeepSeek 打分 + 聚合
│   ├── market.py            ③ 板块快照 + 28 只核心股 + 实际分
│   ├── run_daily.py         ④ 编排 + 报告
│   └── ai_stocks.json       28 只 AI 核心股样本（可编辑）
└── data/ai_daily/           JSON + Markdown 报告
```

## 稳健性

- 东财概念接口被限流 → 用同花顺概念快照
- 东财个股日线被限流 → 自动回退新浪全市场快照
- 每个新闻源独立 try，一个挂不影响其它

## 定时（可选）

```cron
30 8 * * *  cd /path/to/week11 && python3 skills/ai-daily/run_daily.py --step predict
10 15 * * 1-5 cd /path/to/week11 && python3 skills/ai-daily/run_daily.py --step close
```
