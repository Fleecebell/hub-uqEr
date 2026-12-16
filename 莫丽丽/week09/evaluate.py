"""PyCharm 可直接运行。默认离线，--engine model 显式调用配置的模型。"""
import argparse
import asyncio
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from award_agent.amounts import parse_claim
from award_agent.chat import AMOUNT, answer, audit_amounts
from award_agent.library import Library
from award_agent.llm import OpenAICompatibleClient
from award_agent.providers import connect

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CASES = json.loads((DATA / "cases.json").read_text(encoding="utf8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def evaluate_articles():
    library = Library()
    results = []
    for line in (DATA / "article_labels.jsonl").read_text(encoding="utf8").splitlines():
        label = json.loads(line)
        doc = label["doc_id"]
        output = library.verify_award_amount(doc)
        row = dict(doc_id=doc, group="selected" if doc.startswith("notice-") else "other",
                   status=output["status"], labels=label["spans"], evidence=output.get("evidence"),
                   candidates=output.get("candidates", []))
        spans = label["spans"]
        if len(spans) != 1:
            row["result"] = "multiple_labels" if spans else "unlabelled"
        else:
            start, end, raw = spans[0]
            try:
                expected = parse_claim(re.sub(r"^约为|^约", "", raw.strip()))
            except ValueError:
                row["result"] = "unsupported_label"
            else:
                row["result"] = output["status"]
                if output["status"] == "reported_amount":
                    evidence = output["evidence"]
                    actual = parse_claim(evidence["original_amount"])
                    row["result"] = "equal" if actual == expected else "different"
                    a, b = evidence["amount_span"]
                    row["same_position"] = start <= a < b == end
        results.append(row)
    return results


def has_amount(text, expected):
    if not expected:
        return True
    for raw in AMOUNT.findall(text):
        try:
            if parse_claim(raw.strip(",，")) == parse_claim(expected):
                return True
        except ValueError:
            continue
    return False


def judge(case, trace):
    steps = trace["steps"]
    text = trace["final_answer"]
    statuses = [s["observation"].get("status") for s in steps]
    required = iter(statuses)
    route = all(wanted in required for wanted in case["statuses"])
    if not case["statuses"]:
        route = not steps
    doc = case["doc"]
    if doc:
        route &= any(doc in (s["args"] or {}).values() for s in steps if isinstance(s["args"], dict))
    if "found" in case["statuses"] and doc:
        seen = set()
        linked = False
        for step in steps:
            if step["tool"] == "search_notices":
                seen.update(hit["doc_id"] for hit in step["observation"].get("hits", []))
            elif step["tool"] == "verify_award_amount" and doc in seen:
                linked |= (step["args"] or {}).get("doc_id") == doc
        route &= linked
    if "match" in case["statuses"] or "conflict" in case["statuses"]:
        claim = AMOUNT.search(case["question"]).group()
        route &= any(s["observation"].get("claimed_yuan") == format(parse_claim(claim).normalize(), "f")
                     for s in steps)
    answer_hit = bool(text and re.search(case["pattern"], text, re.I)) and has_amount(text, case["amount"])
    if "match" in case["statuses"] and re.search("不一致|不正确|不相符|有出入", text):
        answer_hit = False
    if not case["statuses"] and AMOUNT.search(text):
        answer_hit = False
    cited = doc.lower() in text.lower() if doc else None
    if trace["mode"] == "no_tools":
        route = None
    audit = audit_amounts(trace)
    grounded = not audit["unsupported"]
    if trace["mode"] == "no_tools":
        # Compare answer content even when the baseline cannot access documents.
        passed = answer_hit
    else:
        passed = answer_hit and route and cited is not False and grounded
    return dict(route=route, answer_hit=answer_hit, cited=cited, passed=passed,
                statuses=statuses, audit=audit)


async def run_cases(args, folder):
    rows = []
    async with connect(args.mode) as provider:
        for case in CASES[:args.limit]:
            try:
                trace = await answer(case["question"], args.engine, args.mode, provider=provider)
                score = judge(case, trace)
                row = dict(case=case, score=score, trace=trace)
            except Exception as exc:
                row = dict(case=case, score=dict(passed=False, answer_hit=False, route=None, cited=None),
                           error=type(exc).__name__ + "，请检查连接和模型配置后复跑")
            rows.append(row)
            save(folder / (case["id"] + ".json"), row)
            print(case["id"], "通过" if row["score"]["passed"] else "待复核", flush=True)
    return rows


def fraction(values):
    available = [v for v in values if v is not None]
    return f"{sum(available)}/{len(available)}" if available else "—"


def report(args, articles, rows):
    lines = ["# 中标核查评测", "", f"问答方式 {args.engine}　工具连接 {args.mode}。每题运行一次。",
             "规则演示使用本地决策。模型组使用配置的接口。连接错误计入分级未通过，详细轨迹见各题 JSON。",
             "", "## 完整篇章", "", "每篇直接按编号调用核对工具。只对单个、可换算的标注比较数值。预算、预中标等口径需要人工复核。",
             "", "|分组|篇数|可比较|数值一致|返回其他数值|多候选|证据不足|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for group, title in [("selected", "原精选对应全文"), ("other", "其余全文")]:
        counts = Counter(a["result"] for a in articles if a["group"] == group)
        values = [counts[k] for k in ("equal", "different", "ambiguous", "insufficient_evidence")]
        lines.append("|" + "|".join(map(str, [title, counts.total(), sum(values), *values])) + "|")
    excluded = Counter(a["result"] for a in articles)
    lines.extend(["", f"排除无金额标注 {excluded['unlabelled']} 篇、多处标注 {excluded['multiple_labels']} 篇、格式超范围 {excluded['unsupported_label']} 篇。逐篇记录见 articles.json。",
                  "", "## 问答检查", "", "|级别|检查通过|调用路径命中|答案要点命中|预期编号出现在答案中|",
                  "|---|---:|---:|---:|---:|"])
    for level in ["L1", "L2", "L3", "L4", "全部"]:
        scores = [r["score"] for r in rows if level == "全部" or r["case"]["level"] == level]
        cells = [fraction(s[key] for s in scores) for key in ("passed", "route", "answer_hit", "cited")]
        lines.append("|" + "|".join([level, *cells]) + "|")
    values = Counter()
    calls = repeats = 0
    for row in rows:
        for source, amounts in row["score"].get("audit", {}).items():
            values[source] += len(amounts)
        seen = set()
        for step in row.get("trace", {}).get("steps", []):
            key = (step["tool"], json.dumps(step["args"], sort_keys=True))
            calls += 1
            repeats += int(key in seen)
            seen.add(key)
    total = values.total()
    supported = total - values["unsupported"]
    ratio = f"{supported}/{total}" if total else "无金额断言"
    lines.extend(["", f"本轮金额可追溯数 {ratio}。工具中出现 {values['from_tool']}，仅问题中出现 {values['question_only']}，未找到出处 {values['unsupported']}。",
                  f"工具调用共 {calls} 次，其中同一题内重复工具和参数 {repeats} 次。",
                  "金额按题内归一后的数值去重，匹配元、万元、亿元。标题、原文和工具计算差额均可提供出处。数字有出处仍需判断含义是否正确。"])
    lines.extend(["", "L1 单项查询，L2 搜索后核对与跨资料比较，L3 失败处理和消歧，L4 证据边界。",
                  "路径检查预期状态顺序、指定编号、部分关键参数和跨步编号复用。答案按金额换算和关键词检查。编号仅在有指定资料时计分。",
                  "工具组还要求金额可追溯，无工具对照只按答案要点计通过。跨组优先比较答案要点。规则可能误判否定语气、数字归属和额外编造，需结合原文人工复核。",
                  "", "## 逐题复核", ""])
    for row in rows:
        case = row["case"]
        flag = "通过" if row["score"]["passed"] else "待复核"
        lines.append(f"- [{case['id']}]({case['id']}.json) {flag} · {case['question']}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["rules", "model"], default="rules")
    parser.add_argument("--mode", choices=["function_call", "mcp", "remote", "no_tools"], default="function_call")
    parser.add_argument("--limit", type=int, choices=range(1, len(CASES) + 1), default=len(CASES))
    args = parser.parse_args()
    if args.engine == "rules" and args.mode == "no_tools":
        parser.error("无工具对照需使用 --engine model")
    if args.engine == "model":
        OpenAICompatibleClient()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder = ROOT / "outputs" / f"{args.engine}-{args.mode}-{stamp}"
    folder.mkdir(parents=True)
    articles = evaluate_articles()
    save(folder / "articles.json", articles)
    rows = asyncio.run(run_cases(args, folder))
    summary = report(args, articles, rows)
    (folder / "report.md").write_text(summary, encoding="utf8")
    print(summary.split("## 逐题复核")[0], folder)
    if any("error" in row for row in rows):
        raise SystemExit("存在执行错误，查看逐题记录。")


if __name__ == "__main__":
    main()
