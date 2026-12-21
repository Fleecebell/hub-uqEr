"""联网工作台的逐步验证。默认使用模拟响应，--live 才请求外部服务。"""

import argparse
import importlib.metadata
import json
from io import StringIO
import os
import re
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
YEAR = "2024"
CODES = ("688475", "002415")
REVENUE_QUESTION = "萤石网络 2024 年营业收入是多少？"
GRAPH_QUESTION = "萤石网络 2024 年向海康威视销售商品的金额是多少？"
WEB_QUESTION = "萤石网络 2024 年年度报告 688475"
SALE_AMOUNT = 825_092_181.63


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def passed(stage, detail):
    print(f"[PASS] {stage} | {detail}", flush=True)


def verify_env():
    print(f"Python {sys.version.split()[0]} | {sys.executable}", flush=True)
    required = ("requests", "openai", "fastapi", "uvicorn", "numpy",
                "faiss-cpu", "jieba", "rank-bm25", "pymupdf", "pdfplumber")
    missing = []
    for name in required:
        try:
            print(f"  {name} {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    for label, names in (
        ("博查", ("BOCHA_API_KEY",)),
        ("Tavily", ("TAVILY_API_KEY",)),
        ("Embedding", ("EMBEDDING_API_KEY", "OPENAI_API_KEY")),
        ("生成模型", ("LLM_API_KEY", "DEEPSEEK_API_KEY")),
    ):
        print(f"  {label} Key：{'已设置' if any(os.getenv(n) for n in names) else '未设置'}")
    check(not missing, f"缺少 {', '.join(missing)}。运行 python -m pip install -r requirements-online.txt")
    passed("env", "依赖齐全。Key 状态只检查环境变量是否存在。")


def verify_search(live):
    from tools import web_search

    if live:
        rows = web_search.search_web(WEB_QUESTION)
        check(any(row["text"] for row in rows), "搜索接口没有返回可读摘要。")
        for row in rows:
            print(f"  {row['title']} | {row['url']}")
        passed("search", f"{web_search.search_provider()[0]} 返回 {len(rows)} 条网页。")
        return

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    url = "https://www.cninfo.com.cn/"
    for provider, payload, domain_key in (
        ("bocha", {"code": 200, "data": {"webPages": {"value": [
            {"name": "年报", "url": url, "summary": "报告摘要"},
        ]}}}, "include"),
        ("tavily", {"results": [
            {"title": "年报", "url": url, "content": "报告摘要"},
        ]}, "include_domains"),
    ):
        with patch.object(web_search, "search_provider", return_value=(provider, "fixture")), \
                patch.object(web_search.requests, "post", return_value=Response(payload)) as send:
            rows = web_search.search_web(WEB_QUESTION, domains=("cninfo.com.cn",))
        check(rows == [{"title": "年报", "url": url, "text": "报告摘要", "published_at": None}],
              f"{provider} 的响应归一化不一致。")
        check(domain_key in send.call_args.kwargs["json"], f"{provider} 缺少域名过滤参数。")
    passed("search", "博查、Tavily 的请求参数和摘要字段都通过模拟验证。")


def fixture_reports():
    from tools.online_reports import COMPANIES

    return [{
        "stock_code": code, "company_name": COMPANIES[code], "year": YEAR,
        "title": f"{COMPANIES[code]} {YEAR} 年报（测试样本）",
        "source_url": f"https://static.cninfo.com.cn/finalpage/fixture-{code}.pdf",
        "announcement_id": f"fixture-{code}", "published_at": None, "discovery": "cninfo",
    } for code in sorted(CODES)]


def copy_fixture_pdf(url, destination):
    code, year = destination.stem.split("_")
    samples = sorted((ROOT / "data" / "cetc" / "raw_pdf").glob(f"{code}_{year}_*.pdf"))
    check(len(samples) == 1, f"缺少唯一测试样本 {code}_{year}_*.pdf。")
    shutil.copyfile(samples[0], destination)


def verify_download(root, live):
    from tools import online_reports

    code = "688475"
    if live:
        reports, missing = online_reports.discover_reports([code], [YEAR])
        check(len(reports) == 1 and not missing, f"官方年报定位失败：{missing}")
        report = reports[0]
    else:
        hit = {"title": "萤石网络 2024 年度报告", "published_at": None}
        with patch.object(online_reports, "resolve_org", return_value=("fixture", "萤石网络")), \
                patch.object(online_reports, "find_report", return_value=None), \
                patch.object(online_reports, "search_web", return_value=[
                    {**hit, "url": "https://example.com/unverified.pdf"},
                    {**hit, "url": "http://static.cninfo.com.cn/finalpage/fixture-688475.pdf"},
                ]):
            reports, missing = online_reports.discover_reports([code], [YEAR])
        check(len(reports) == 1 and not missing, "未选中符合范围的官方 PDF 候选。")
        report = reports[0]
        check(report["discovery"] == "web" and urlsplit(report["source_url"]).scheme == "https"
              and urlsplit(report["source_url"]).hostname == "static.cninfo.com.cn",
              "网页搜索补找、官方域名检查或 HTTPS 归一化有误。")

    pdf = root / f"{code}_{YEAR}.pdf"
    download = online_reports.download_pdf if live else copy_fixture_pdf
    download(report["source_url"], pdf)
    with pdf.open("rb") as stream:
        check(b"%PDF-" in stream.read(1024), "文件头不是 PDF。")
    label = report["source_url"] if live else "模拟补找，使用随包真实 PDF"
    passed("download", f"{pdf.stat().st_size:,} bytes | {label}")
    return report, pdf


def verify_parse(root, report, pdf):
    from knowledge.chunk import chunk_document
    from knowledge.parse import AnnualReportParser

    parser = AnnualReportParser(pdf, meta=report)
    blocks = parser.parse()
    summary = parser.save(root / "parsed")
    parsed = json.loads(Path(summary["out"]).read_text(encoding="utf-8"))
    chunks = chunk_document(parsed)

    check(any(block.block_type == "table" for block in blocks), "PDF 没解析出表格。")
    check(bool(chunks) and all(c["page_num"] > 0 and c["company_name"] == "萤石网络"
                              and str(c["year"]) == YEAR for c in chunks),
          "分块缺页码，或公司、年份元数据有误。")
    check(any("营业收入" in c["content"] and "544,193.99" in c["content"] for c in chunks),
          "分块未保留预期的营收及万元写法。")
    passed("parse", f"{len(blocks)} 个解析块，{summary['tables']} 个表格，{len(chunks)} 个检索块。")


def verify_embedding(live):
    import numpy as np
    from common import remote_embedding

    if live:
        embedder = remote_embedding.RemoteEmbedder()
        docs = embedder.embed_documents(["萤石网络年度报告", "营业收入"])
        query = embedder.embed_query("营业收入是多少")
    else:
        class MockEmbeddings:
            def __init__(self):
                self.batch_sizes = []

            def create(self, *, model, input):
                self.batch_sizes.append(len(input))
                return SimpleNamespace(data=[
                    SimpleNamespace(index=i, embedding=[3.0 + i, 4.0])
                    for i in reversed(range(len(input)))
                ])

        service = MockEmbeddings()
        with patch.dict(os.environ, {"EMBEDDING_API_KEY": "fixture", "EMBEDDING_BATCH_SIZE": "2"}), \
                patch.object(remote_embedding, "OpenAI", return_value=SimpleNamespace(embeddings=service)):
            embedder = remote_embedding.RemoteEmbedder()
            docs = embedder.embed_documents(["年报", "营收", "股东"])
            query = embedder.embed_query("营业收入是多少")
        check(service.batch_sizes == [2, 1, 1] and np.allclose(docs[0], [0.6, 0.8])
              and np.allclose(docs[1], [2 ** -0.5, 2 ** -0.5]), "批次拆分或向量顺序错误。")

    check(docs.ndim == query.ndim == 2 and query.shape == (1, docs.shape[1]),
          "查询向量和文档向量维度不一致。")
    check(np.isfinite(docs).all() and np.allclose(np.linalg.norm(docs, axis=1), 1)
          and np.allclose(np.linalg.norm(query, axis=1), 1), "向量没有正确归一化。")
    passed("embedding", f"文档 {docs.shape}，查询 {query.shape}，L2 范数为 1。")


class FixtureEmbedder:
    """用稳定的词频向量验证索引接口和证据传递。"""

    base_url = "https://example.invalid/v1"
    model_key = "verification-fixture"

    def __init__(self):
        self.document_batches = 0

    def describe(self):
        return self.model_key

    def embed_documents(self, texts):
        import numpy as np

        self.document_batches += 1
        rows = np.asarray([[1, text.count("营业收入") * 2, text.count("54.42") * 2,
                            text.count("净利润"), text.count("关联交易")] for text in texts], dtype=np.float32)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)

    def embed_query(self, text):
        return self.embed_documents([text])


def verify_indexes(root, stage):
    from knowledge import online_rag
    from knowledge.graph_query import GraphQA
    from knowledge.retrieve import Retriever

    reports = fixture_reports()
    cache = root / "indexes"
    embedder = FixtureEmbedder()
    with patch.object(online_rag, "download_pdf", side_effect=copy_fixture_pdf) as fetch:
        first_path, info = online_rag.build_snapshot(reports, [], embedder, cache)
        if stage in ("cache", "all"):
            built_batches = embedder.document_batches
            second_path, second_info = online_rag.build_snapshot(reports, [], embedder, cache)
            check(first_path == second_path and info == second_info and fetch.call_count == len(reports)
                  and embedder.document_batches == built_batches, "第二次建库没有复用已发布快照。")
            passed("cache", f"两次快照均为 {info['id']}，只下载 {fetch.call_count} 次。")

    if stage in ("indexes", "all"):
        needed = ("snapshot.json", "text/chunks.json", "text/faiss.bin", "text/bm25.pkl",
                  "text/embed_meta.json", "graph/nodes.jsonl", "graph/edges.jsonl")
        check(all((first_path / file).is_file() for file in needed), "双索引文件不齐。")
        urls = {report["source_url"] for report in reports}
        chunks = json.loads((first_path / "text/chunks.json").read_text(encoding="utf-8"))
        edges = GraphQA(first_path / "graph").edges
        check({chunk["source_url"] for chunk in chunks} == urls
              and {edge["source_url"] for edge in edges} <= urls and bool(edges)
              and all(edge["source"] == "rule" for edge in edges),
              "文本和图谱没有使用同一清单，或图谱来源不是规则抽取。")
        passed("indexes", f"同一快照含 {len(reports)} 份 PDF、{len(chunks)} 个文本块、{len(edges)} 条边。")

    if stage in ("text", "all"):
        lookup = Retriever(first_path / "text", embedder=embedder)
        hits = lookup.search(REVENUE_QUESTION, company="萤石网络", year=YEAR, mode="hybrid", top_k=5)
        check(bool(hits) and all(row["company"] == "萤石网络" and row["year"] == YEAR for row in hits),
              "检索没有命中，或公司、报告年过滤串库。")
        evidence = online_rag.build_evidence(hits, {}, [])
        check(all(f"#page={row['page']}" in row["url"] for row in evidence), "文本引用没有 PDF 页码。")
        exact_hits = lookup.search("营业收入 544,193.99", company="萤石网络", year=YEAR, mode="bm25", top_k=5)
        check(any("营业收入" in h["content"] and "544,193.99" in h["content"] for h in exact_hits),
              "按已知金额做关键词查询时，前五条没找到预期营收。")
        passed("text", f"混合检索通过公司和年份过滤，BM25 前五条找到营收证据，页码 {[row['page'] for row in exact_hits]}。")

    if stage in ("graph", "all"):
        index = GraphQA(first_path / "graph")
        names = {row["stock_code"]: row["company_name"] for row in reports}
        companies = online_rag.match_graph_companies(GRAPH_QUESTION, index, list(CODES), names)
        answer = online_rag.query_online_graph(index, "related", GRAPH_QUESTION, companies, [YEAR])
        verify_sale(answer)
        evidence = online_rag.build_evidence([], answer, [])
        check(any(row["kind"] == "graph" and row["url"].endswith("#page=113") for row in evidence),
              "图谱关系缺少 PDF 第 113 页引用。")
        paths = index.chain_to_ultimate("萤石网络", year=YEAR)
        check(paths and all(edge["year"] == YEAR for path in paths for edge in path), "控股链跨年。")
        passed("graph", f"定位到 2024 年销售记录 {SALE_AMOUNT:,.2f} 元及 PDF 第 113 页。")


def verify_sale(graph):
    check(graph.get("status") == "matched"
          and any(edge["year"] == YEAR and edge["rel"] == "RELATED_SALE" and edge["page"] == 113
                  and edge.get("doc") == "萤石网络"
                  and abs(edge.get("amount_yuan", 0) - SALE_AMOUNT) < 0.01
                  for edge in graph["edges"]),
          "没有找到萤石网络 2024 年报第 113 页对应的销售金额。")


def verify_generation():
    from common.llm_client import chat

    message, usage = chat([
        {"role": "system", "content": "只根据用户给定的测试资料作答，答案中写明 [1]。"},
        {"role": "user", "content": "测试资料 [1]：某公司报告中的营业收入为 12 元。输出营业收入，保留金额和引用。"},
    ])
    answer = message.content or ""
    check("12" in answer and "[1]" in answer, "生成返回为空，或没有保留测试金额及引用。")
    passed("generation", f"{answer.strip()} | usage={usage}")


def verify_flow(root, live):
    from common import llm_client, remote_embedding
    from knowledge import online_rag
    from service import online_app

    question = f"{REVENUE_QUESTION}{GRAPH_QUESTION}"
    request = online_app.AskRequest(question=question, mode="both", codes=list(CODES), years=[YEAR],
                                    graph_op="related")
    if live:
        with patch.object(online_rag, "CACHE_DIR", root / "flow"):
            value = online_app.ask(request)
        check(bool(value["web"]), f"真实网页搜索没有结果；提示 {value['warnings']}")
        check(bool(value["answer"]) and not any(w.startswith("生成失败") for w in value["warnings"]),
              f"真实生成调用失败；提示 {value['warnings']}")
        refs = {int(i) for i in re.findall(r"\[(\d+)\]", value["answer"])}
        check(refs and refs <= {e["id"] for e in value["evidence"]}, "生成未给出可对应证据的编号。")
    else:
        reports = fixture_reports()
        fake_model = (SimpleNamespace(content="示例回答 [1]"), {"prompt": 10, "completion": 5})
        with patch.object(online_rag, "CACHE_DIR", root / "indexes"), \
                patch.object(online_rag, "search_provider", return_value=("bocha", "fixture")), \
                patch.object(online_rag, "search_web", return_value=[
                    {"title": "示例公告", "url": "https://www.cninfo.com.cn/",
                     "text": "公告摘要", "published_at": None},
                ]), \
                patch.object(online_rag, "discover_reports", return_value=(reports, [])), \
                patch.object(online_rag, "download_pdf", side_effect=copy_fixture_pdf), \
                patch.object(remote_embedding, "RemoteEmbedder", FixtureEmbedder), \
                patch.object(llm_client, "chat", return_value=fake_model) as generate:
            value = online_app.ask(request)
            only_evidence = online_app.ask(request.model_copy(update={"evidence_only": True}))
        check(generate.call_count == 1 and not only_evidence["answer"] and bool(only_evidence["evidence"]),
              "只取证据模式仍调用生成，或没有返回证据。")
        prompt = generate.call_args.args[0][1]["content"]
        check("825,092,181.63" in prompt and "#page=113" in prompt and "示例公告" in prompt,
              "生成端没有拿到图谱和网页的证据。")

    check(value["snapshot"] and len(value["snapshot"]["reports"]) == 2 and not value["missing_reports"],
          f"端到端没有建成两份年报的快照；提示 {value['warnings']}")
    verify_sale(value["graph"])
    check({"report", "graph", "web"} <= {row["kind"] for row in value["evidence"]},
          "端到端结果缺少文本、图谱或网页证据。")
    passed("flow", f"快照 {value['snapshot']['id']}，证据 {len(value['evidence'])} 条。")
    if live:
        print(value["answer"])


def verify_entry():
    from main import main
    from service.online_app import index

    stub = {"mode": "web", "snapshot": None, "evidence": [{"id": 1}], "graph": {}, "answer": ""}
    argv = ["main.py", WEB_QUESTION, "--mode", "online", "--route", "web", "--evidence-only", "--json"]
    output = StringIO()
    with patch.object(sys, "argv", argv), patch("knowledge.online_rag.ask_online", return_value=stub) as ask, \
            redirect_stdout(output):
        check(main() == 0, "CLI 没有正常返回。")
    check(json.loads(output.getvalue())["mode"] == "web" and ask.call_args.kwargs["evidence_only"],
          "CLI 参数没有正确传给联网函数。")
    check(Path(index().path).is_file(), "FastAPI 首页对应文件不存在。")
    passed("entry", "CLI 参数、JSON 输出及工作台首页路径正常。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("env", "search", "download", "parse", "embedding", "indexes",
                                         "text", "graph", "cache", "entry", "generation", "flow", "all"))
    parser.add_argument("--live", action="store_true", help="允许指定步骤调用真实服务。")
    args = parser.parse_args()
    stage = args.stage
    if args.live and stage not in ("search", "download", "parse", "embedding", "generation", "flow"):
        parser.error("此步骤使用本地样本或检查环境，请去掉 --live。")
    if stage == "generation" and not args.live:
        parser.error("单独检查生成服务请加 --live。模拟生成在 flow 中验证。")

    try:
        with TemporaryDirectory(prefix="verify-online-rag-") as temp:
            root = Path(temp)
            if stage in ("env", "all"):
                verify_env()
            if stage in ("search", "all"):
                verify_search(args.live)
            if stage in ("download", "parse", "all"):
                report, pdf = verify_download(root, args.live)
                if stage in ("parse", "all"):
                    verify_parse(root, report, pdf)
            if stage in ("embedding", "all"):
                verify_embedding(args.live)
            if stage in ("indexes", "text", "graph", "cache", "all"):
                verify_indexes(root, stage)
            if stage in ("entry", "all"):
                verify_entry()
            if stage == "generation":
                verify_generation()
            if stage in ("flow", "all"):
                verify_flow(root, args.live)
    except Exception as exc:
        code = getattr(exc, "status_code", None)
        clue = f"HTTP {code}" if code else (str(exc) if isinstance(exc, (ValueError, RuntimeError, ImportError)) else "")
        print(f"[FAIL] {stage} | {type(exc).__name__} {clue}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

