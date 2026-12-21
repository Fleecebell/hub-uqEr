# data/kg

这份图谱数据来自课程第 10 周交付包：

```text
code/data/cetc/graph/nodes.jsonl
code/data/cetc/graph/edges.jsonl
```

为了本作业项目可以独立运行，复制了一份到这里；抽取逻辑没有修改。

- 节点：26
- 边：110
- 覆盖：中电科系 5 家上市公司（太极股份、海康威视、国睿科技、四创电子、萤石网络）2023–2025 年年报
- 关系：CONTROL / INDIRECT_CONTROL / ULTIMATE_CONTROL / LISTED_UNDER /
  RELATED_SALE / RELATED_PURCHASE / RELATED_LEASE

边上的 `year`、`page`、`evidence`、`source` 字段原样保留。
`source=curated` 的少量边来自课程的人工核对，页码/年份可能未标注，回答时需要如实说明。
