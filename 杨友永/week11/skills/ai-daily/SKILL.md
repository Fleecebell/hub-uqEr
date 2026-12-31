---
name: ai-daily
description: A股 AI 板块每日打分。抓最近 24 小时 AI 资讯/政策，用 DeepSeek 打 0-100 的「对 A 股 AI 板块影响」预估分；拉 A 股 AI 板块行情算实际分；对比得到分数偏差。当用户说「AI 日报」「AI 板块打分」「AI 消息影响」「AI 板块今天怎么样」时使用。
---

# AI 板块每日打分 skill

## 一键跑

在 week11 目录下：

```bash
python skills/ai-daily/run_daily.py --step all
```

## 分步

```bash
python skills/ai-daily/run_daily.py --step predict    # ① 抓资讯 + ② 预估分
python skills/ai-daily/run_daily.py --step close      # ③ 行情 + 实际分（+ 自动对比）
python skills/ai-daily/run_daily.py --step compare    # ④ 只算偏差
python skills/ai-daily/run_daily.py --step all --date 2026-12-23
```

产物：`data/ai_daily/YYYY-MM-DD.json`（原始打分）与 `YYYY-MM-DD.md`（可读报告）。

## 步骤与口径

### ① 最近 24 小时 AI 资讯 / 政策

`news.py`：拉 4 个新闻快讯源（东财快讯、东财早餐、财联社、新浪快讯），
合并 → 去重 → 只保留最近 24 小时 → AI 关键词筛选 → 标记是否「政策」。
最多取 30 条（按时间倒序）。

### ② 资讯 → 预估分（0-100）

`scoring.py`：把每条资讯发给 DeepSeek，逐条输出：

- `score` 0-100：该资讯对 A 股 AI 板块整体的影响
  - 50 = 中性；60-80 = 温和利好；80-100 = 重大利好；20-40 = 温和利空；0-20 = 重大利空
- `importance` 1-5：对板块整体的影响权重
- `direction`：利好 / 利空 / 中性；`sector`：细分；`reason`：一句话理由

聚合：

```
预估分 = Σ(score_i × importance_i) / Σ importance_i
```

### ③ A 股 AI 板块行情 → 实际分（0-100）

`market.py`：

- **板块**：同花顺「人工智能」概念快照（涨跌幅、涨跌家数、资金净流入、成交额）
  （`stock_board_concept_info_ths`）+ 概念指数日线 `stock_board_concept_index_ths`
- **个股**：`ai_stocks.json` 里的 28 只 AI 核心股样本（可编辑）
  逐只拉当日行情（东财 `stock_zh_a_hist`；限流时自动回退新浪全市场快照 `stock_zh_a_spot`）

综合分（三个分项映射到 0-100）：

```
涨跌分 = clip(50 + 板块涨幅% × 10)        # -5% → 0, +5% → 100
广度分 = 上涨家数 / (上涨+下跌) × 100
资金分 = clip(50 + 净流入(亿) / 成交额(亿) × 200)
实际分 = 0.5×涨跌分 + 0.3×广度分 + 0.2×资金分
```

### ④ 偏差

```
偏差 = 预估分 − 实际分          （正 = 偏乐观，负 = 偏悲观）
相对偏差 = |偏差| / 实际分 × 100%
```

| 绝对偏差 | 结论 |
|---|---|
| ≤ 5 | 预测很准 |
| 5–15 | 预测较接近 |
| > 15 | 偏乐观 / 偏悲观 |

## 汇报给用户时

给出：**预估分、实际分、偏差**，再加 2-3 条关键资讯（利好/利空）、
板块涨跌幅/涨跌家数/资金净流入，以及偏差的解读。
报告文件：`data/ai_daily/<日期>.md`。

## 注意

- 「收盘」数据要 15:00 之后才最终；盘中的数字会变
- 东财部分接口会限流；行情已带新浪快照回退
- 资讯打分需要 DeepSeek Key（`.env` 的 `DEEPSEEK_API_KEY`）
- `--step all` = predict + close（不需要单独跑 compare）

## 可选：定时

```cron
# 每天 8:30 做资讯 → 预估分
30 8 * * * cd /path/to/week11 && python3 skills/ai-daily/run_daily.py --step predict
# 交易日 15:10 做行情 → 实际分 → 偏差
10 15 * * 1-5 cd /path/to/week11 && python3 skills/ai-daily/run_daily.py --step close
```
