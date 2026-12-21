"""本地年报知识图谱工具。

图谱数据来自本课程第 10 周语料：中电科系 5 家上市公司 2023–2025 年年报，
含 26 个节点、110 条边。这里只做只读查询，数据与抽取逻辑不改。

它回答的是「检索/网页搜索不擅长」的问题：
  多跳控股链（chain）、名单聚合（listed）、关联交易时序（related）、
  直接关系否证（exists）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .base import ToolContext

GRAPH_DIR = Path(__file__).resolve().parents[2] / "data" / "kg"
CONTROL_RELS = {"CONTROL", "INDIRECT_CONTROL", "ULTIMATE_CONTROL"}
RELATED_PREFIX = "RELATED_"
DEFAULT_GROUP = "中国电子科技集团有限公司"
COMPANY_HINT = "太极股份、海康威视、国睿科技、四创电子、萤石网络"
OPS = ("chain", "listed", "related", "exists")

_GRAPH = None


class GraphStore:
    def __init__(self, graph_dir: Path = GRAPH_DIR):
        graph_dir = Path(graph_dir)
        self.nodes: dict[str, dict] = {}
        self.edges: list[dict] = []
        for line in (graph_dir / "nodes.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                n = json.loads(line)
                self.nodes[n["id"]] = n
        for line in (graph_dir / "edges.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                self.edges.append(json.loads(line))
        self.out: dict[str, list[dict]] = {}
        self.into: dict[str, list[dict]] = {}
        for e in self.edges:
            self.out.setdefault(e["src"], []).append(e)
            self.into.setdefault(e["dst"], []).append(e)

    # ------------------------------------------------------------ 名称
    def resolve(self, name: str) -> str | None:
        if not name:
            return None
        if name in self.nodes:
            return name
        low = name.strip().lower()
        for nid, node in self.nodes.items():
            aliases = node.get("aliases") or []
            if low == nid.lower() or any(low == str(a).lower() for a in aliases):
                return nid
        for nid, node in self.nodes.items():
            if node.get("code") and str(node["code"]).lower().startswith(low):
                return nid
        for nid, node in self.nodes.items():
            hay = " ".join([nid] + [str(a) for a in (node.get("aliases") or [])]).lower()
            if low and low in hay:
                return nid
        return None

    def short(self, name: str) -> str:
        node = self.nodes.get(name)
        if node:
            aliases = [a for a in (node.get("aliases") or []) if a]
            if aliases:
                return aliases[0]
        return name

    # ------------------------------------------------------------ 查询
    def chain_paths(self, company: str, max_depth: int = 5) -> list[list[dict]]:
        start = self.resolve(company) or company
        results: list[list[dict]] = []

        def dfs(node: str, path_nodes: list[str], path_edges: list[dict]) -> None:
            ups = [e for e in self.into.get(node, []) if e["rel"] in CONTROL_RELS]
            ups = [e for e in ups if e["src"] not in path_nodes]
            if not ups or len(path_edges) >= max_depth:
                if path_edges:
                    results.append(path_edges)
                return
            for e in ups:
                dfs(e["src"], path_nodes + [e["src"]], path_edges + [e])

        dfs(start, [start], [])
        # 同一结构的控股链只保留一条：优先保留年份更新的那一条，避免把
        # 「三年披露 × 多条捷径」误报成几十条不同的路径。
        uniq: dict[tuple, list[dict]] = {}
        for p in results:
            key = tuple((e["src"], e["rel"], e["dst"]) for e in p)
            year_score = sum(int(str(e.get("year") or 0) or 0) for e in p)
            if key not in uniq or year_score > sum(
                    int(str(e.get("year") or 0) or 0) for e in uniq[key]):
                uniq[key] = p
        return sorted(uniq.values(), key=len, reverse=True)

    def listed_under(self, group: str) -> list[dict]:
        nid = self.resolve(group) or group
        return [e for e in self.out.get(nid, []) if e["rel"] == "LISTED_UNDER"]

    def related(self, company: str = "", party: str = "", years: list[str] | None = None) -> list[dict]:
        rows = [e for e in self.edges if e["rel"].startswith(RELATED_PREFIX)]
        ids: list[str] = []
        for value in (company, party):
            if value:
                nid = self.resolve(value)
                if nid is None:
                    return []
                ids.append(nid)
        if len(ids) == 1:
            rows = [e for e in rows if ids[0] in {e["src"], e["dst"]}]
        elif len(ids) == 2:
            rows = [e for e in rows if {e["src"], e["dst"]} == {ids[0], ids[1]}]
        if years:
            ys = {str(y) for y in years}
            rows = [e for e in rows if str(e.get("year") or "") in ys]
        return rows

    def direct_edges(self, a: str, b: str) -> list[dict]:
        na = self.resolve(a)
        nb = self.resolve(b)
        if not na or not nb or na == nb:
            return []
        fwd = [e for e in self.out.get(na, []) if e["dst"] == nb]
        bwd = [e for e in self.out.get(nb, []) if e["dst"] == na]
        return fwd + bwd


def _graph() -> GraphStore:
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = GraphStore()
    return _GRAPH


def _years(raw) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, str):
        return [x.strip() for x in raw.replace("，", ",").split(",") if x.strip()]
    if isinstance(raw, (list, tuple, set)):
        return [str(x).strip() for x in raw if str(x).strip()]
    return [str(raw)]


def _edge_line(e: dict, g: GraphStore) -> str:
    src = g.short(e["src"])
    dst = g.short(e["dst"])
    year = str(e.get("year") or "").strip()
    page = e.get("page")
    yn = year or "年份未标注"
    if isinstance(page, int) and page > 0:
        pn = f"第{page}页"
    else:
        pn = "页码未定位"
    extra = ""
    if isinstance(e.get("amount_yuan"), (int, float)):
        extra = f"，金额 {e['amount_yuan']:,.2f} 元"
        if e.get("ratio_pct") is not None:
            extra += f"，占比 {e['ratio_pct']}%"
    evidence = str(e.get("evidence") or "").strip()
    ev = f"；原文：{evidence[:120]}" if evidence else ""
    return f"{src} -[{e['rel']}]-> {dst}（{yn}，{pn}{extra}）{ev}"


def _coverage(edges: list[dict]) -> dict:
    n = len(edges) or 1
    with_page = sum(1 for e in edges if isinstance(e.get("page"), int) and e["page"] > 0)
    with_year = sum(1 for e in edges if str(e.get("year") or "").strip())
    return {"total": len(edges), "with_page": with_page, "with_year": with_year,
            "page_rate": round(with_page / n, 3), "year_rate": round(with_year / n, 3)}


def query_kg(ctx: ToolContext, op: str, company: str = "", party: str = "",
             group: str = DEFAULT_GROUP, years=None) -> dict:
    """查询年报知识图谱。所有返回都是只读的。"""
    t0 = time.perf_counter()
    op = (op or "").strip().lower()
    if op not in OPS:
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0, "data": None,
                "content": f"op 必须是 {'/'.join(OPS)} 之一，收到的是 {op!r}。"}

    try:
        g = _graph()
    except Exception as e:
        return {"ok": False, "error_type": "exec_error", "latency_ms": 0, "data": None,
                "content": f"图谱加载失败：{type(e).__name__}: {e}。请确认 data/kg 下有两个 jsonl 文件。"}

    ms = lambda: int((time.perf_counter() - t0) * 1000)  # noqa: E731

    if op == "chain":
        if not company:
            return {"ok": False, "error_type": "bad_args", "latency_ms": ms(), "data": None,
                    "content": "chain 需要 company 参数，例如 company=\"萤石网络\"。"}
        nid = g.resolve(company)
        if not nid:
            return {"ok": False, "error_type": "empty", "latency_ms": ms(), "data": None,
                    "content": f"图谱里没有「{company}」。本图只覆盖 {COMPANY_HINT}。"
                               f"如果问的是图外主体，请改用 web_search。"}
        paths = g.chain_paths(nid)
        if not paths:
            return {"ok": True, "error_type": "empty", "latency_ms": ms(),
                    "content": f"图里没有查到「{g.short(nid)}」向上的控股关系。",
                    "data": {"paths": [], "best": [], "query": {"op": op, "company": nid}}}
        lines = [f"【年报图谱 · 控股链】「{g.short(nid)}」向上共有 {len(paths)} 条路径，"
                 f"最长 {len(paths[0])} 跳："]
        for i, e in enumerate(paths[0], 1):
            lines.append(f"{i}. {_edge_line(e, g)}")
        if len(paths) > 1:
            lines.append(f"另有 {len(paths) - 1} 条更短的走法（例如 ULTIMATE_CONTROL 跳过中间层），"
                         "回答时以最长完整链为主，必要时说明存在直接穿透关系。")
        lines.append("引用要求：写明年份与页码；页码为 0 的边来自名单/人工核对，需说明页码未定位。")
        return {"ok": True, "error_type": None, "latency_ms": ms(),
                "content": "\n".join(lines),
                "data": {"paths": paths, "best": paths[0], "edges": paths[0],
                         "coverage": _coverage(paths[0]),
                         "query": {"op": op, "company": nid}}}

    if op == "listed":
        gid = g.resolve(group) or group
        edges = g.listed_under(gid)
        if not edges:
            return {"ok": True, "error_type": "empty", "latency_ms": ms(),
                    "content": f"图里没有「{g.short(gid)}」控制的上市公司名单。"
                               f"图谱只覆盖本课 5 家公司的年报关系。",
                    "data": {"edges": [], "query": {"op": op, "group": gid}}}
        by_year: dict[str, set] = {}
        for e in edges:
            by_year.setdefault(str(e.get("year") or "?"), set()).add(e["dst"])
        ys = sorted(by_year)
        lines = [f"【年报图谱 · 上市公司名单】「{g.short(gid)}」控制的上市公司（按年，共 {len(edges)} 条边）："]
        for y in ys:
            names = sorted(g.short(n) for n in by_year[y])
            lines.append(f"- {y} 年（{len(names)} 家）：" + "、".join(names))
        counts = {len(v) for v in by_year.values()}
        if len(counts) == 1 and len(ys) > 1:
            lines.append("各年家数一致，名单三年没有变化。")
        else:
            lines.append("各年家数不同，回答时序题时必须按年比较。")
        lines.append("口径提醒：名单来自年报中「实际控制人控制的其它上市公司」一类披露，"
                     "「其他」可能排除披露主体本身，引用时要保留原文口径。")
        return {"ok": True, "error_type": None, "latency_ms": ms(),
                "content": "\n".join(lines),
                "data": {"by_year": {k: sorted(g.short(n) for n in v) for k, v in by_year.items()},
                         "edges": edges, "coverage": _coverage(edges),
                         "query": {"op": op, "group": gid}}}

    if op == "related":
        for value, label in ((company, "company"), (party, "party")):
            if value and not g.resolve(value):
                return {"ok": False, "error_type": "empty", "latency_ms": ms(), "data": None,
                        "content": f"图谱里没有 {label}=「{value}」。本图只覆盖 {COMPANY_HINT}，"
                                   f"图外主体请改用 web_search。"}
        ys = _years(years)
        rows = g.related(company, party, years=ys or None)
        if not rows:
            who = " / ".join(x for x in (company, party) if x) or "该组合"
            hint = f"（年份：{', '.join(ys)}）" if ys else ""
            return {"ok": True, "error_type": "empty", "latency_ms": ms(),
                    "content": f"图里没有 {who}{hint} 的关联交易记录。",
                    "data": {"edges": [], "coverage": _coverage([]),
                             "query": {"op": op, "company": company, "party": party,
                                       "years": ys or None}}}
        lines = [f"【年报图谱 · 关联交易】共 {len(rows)} 条记录："]
        for e in sorted(rows, key=lambda x: (str(x.get("year")), str(x.get("rel")), -float(x.get("amount_yuan") or 0))):
            lines.append("- " + _edge_line(e, g))
        lines.append("引用要求：写明年份、页码与金额；区分关联销售、采购、租赁。")
        return {"ok": True, "error_type": None, "latency_ms": ms(),
                "content": "\n".join(lines),
                "data": {"edges": rows, "coverage": _coverage(rows),
                         "query": {"op": op, "company": company, "party": party,
                                   "years": ys or None}}}

    # exists
    if not company or not party:
        return {"ok": False, "error_type": "bad_args", "latency_ms": ms(), "data": None,
                "content": "exists 需要 company 与 party 两个参数。"}
    ca, cb = g.resolve(company), g.resolve(party)
    if not ca or not cb:
        unknown = company if not ca else party
        return {"ok": False, "error_type": "empty", "latency_ms": ms(), "data": None,
                "content": f"图谱里没有「{unknown}」。本图只覆盖 {COMPANY_HINT}，"
                           f"图外主体请改用 web_search。"}
    edges = g.direct_edges(ca, cb)
    if edges:
        lines = [f"【年报图谱 · 关系否证】有直接关系，共 {len(edges)} 条："]
        lines.extend("- " + _edge_line(e, g) for e in edges)
        lines.append("说明：以上是图谱里任意方向的直接边（控股/关联交易）。"
                     "如果用户问的是「关联交易」，请只把 RELATED_* 边算作交易，不要把控股边混进去。")
        return {"ok": True, "error_type": None, "latency_ms": ms(),
                "content": "\n".join(lines),
                "data": {"exists": True, "edges": edges, "coverage": _coverage(edges),
                         "query": {"op": op, "company": ca, "party": cb}}}
    content = (
        f"【年报图谱 · 关系否证】没有：图谱里「{g.short(ca)}」与「{g.short(cb)}」之间"
        f"不存在任何方向的直接边（控股或关联交易）。\n"
        "这是基于结构化图谱的「没有」，不等于两家公司完全不相关；"
        "如需确认更广的关系，请补充证据或改用其他数据源。"
    )
    return {"ok": True, "error_type": None, "latency_ms": ms(),
            "content": content,
            "data": {"exists": False, "edges": [], "coverage": _coverage([]),
                     "query": {"op": op, "company": ca, "party": cb}}}
