from agent.config import Settings
from agent.session import Session
from agent.tools import search
from agent.tools.base import ToolContext


BING_RSS = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel>
<item>
  <title>海康威视&lt;b&gt;2025&lt;/b&gt;年报</title>
  <link>https://example.com/a</link>
  <description>&lt;b&gt;营业收入&lt;/b&gt;925.08亿元</description>
  <pubDate>Sat, 18 Apr 2026 08:00:00 GMT</pubDate>
</item>
<item>
  <title>重复链接</title>
  <link>https://example.com/a</link>
  <description>duplicate</description>
</item>
<item>
  <title>第二条</title>
  <link>https://example.com/b</link>
  <description>第二段摘要</description>
</item>
</channel></rss>"""

SO360_HTML = """
<html><body><ul class="result">
<li class="res-list">
  <h3><a data-mdurl="https://finance.example.com/a" href="https://www.so.com/link?m=x">海康威视2025年报</a></h3>
  <div class="res-desc">2026年4月18日 - 公司2025年营业收入925.08亿元。</div>
</li>
<li class="res-list">
  <h3><a data-mdurl="https://image.so.com/i?q=x">海康威视 图片</a></h3>
  <div class="res-desc">图片结果</div>
</li>
<li class="res-list">
  <h3><a data-mdurl="https://example.org/b">华经产业研究院</a></h3>
  <div class="res-desc">2028年1月2日 - 另一条摘要</div>
</li>
</ul></body></html>"""

BING_HTML = """
<html><body><ol id="b_results">
<li class="b_algo"><h2><a href="https://example.com/a">标题一</a></h2><div class="b_caption"><p>2026年4月18日 · 摘要一</p></div></li>
<li class="b_algo"><h2><a href="https://example.com/b">标题二</a></h2><p>摘要二</p></li>
</ol></body></html>"""


def test_parse_bing_rss():
    hits = search.parse_bing_rss(BING_RSS.encode("utf-8"), limit=5)
    assert [h.url for h in hits] == ["https://example.com/a", "https://example.com/b"]
    assert "海康威视" in hits[0].title
    assert "<b>" not in hits[0].title
    # Bing RSS 的 pubDate 可能是索引日期，不能当发布时间；打开原文时再补真实日期
    assert hits[0].date == ""
    assert hits[0].provider == "bing"


def test_parse_so360_filters_self_and_parses_date():
    hits = search.parse_so360(SO360_HTML, limit=5)
    assert [h.url for h in hits] == ["https://finance.example.com/a", "https://example.org/b"]
    assert hits[0].date == "2026-04-18"
    assert hits[1].date == "2028-01-02"
    assert all("image.so.com" not in h.url for h in hits)


def test_parse_bing_html():
    hits = search.parse_bing_html(BING_HTML, limit=5)
    assert len(hits) == 2
    assert hits[0].url == "https://example.com/a"
    assert hits[0].date == "2026-04-18"
    assert hits[0].snippet.startswith("摘要一")


def test_normalize_date_and_snippet():
    assert search.normalize_date("2026年4月18日") == "2026-04-18"
    assert search.normalize_date("2026-04-18T08:00:00+08:00") == "2026-04-18"
    assert search.normalize_date("17 12月 2026") == "2026-12-17"
    assert search.clean_snippet("摘要内容 finance.example.com") == "摘要内容"


def test_auto_provider_chain_prefers_360():
    settings = Settings(search_provider="auto")
    chain = search.provider_chain("海康威视 年报", settings)
    assert chain[0] == "so360"
    assert "bing" in chain
    assert search.provider_chain("anything", Settings(search_provider="bing,so360")) == ["bing", "so360"]
    # 限定站点时，auto 先走 Bing（实测更容易找到 cninfo 年报 PDF）
    site_chain = search.provider_chain("海康威视 年报 site:cninfo.com.cn", settings,
                                       site_restricted=True)
    assert site_chain[0] == "bing"


def test_web_search_registers_sources(monkeypatch):
    settings = Settings(search_provider="so360", request_timeout=2)
    monkeypatch.setattr(search, "get_settings", lambda: settings)
    captured = {}

    def fake_runner(query, limit, s):
        captured["query"] = query
        return [
            search.SearchHit(title="标题", url="https://example.com/a", snippet="摘要",
                             provider="so360", date="2026-04-18"),
            search.SearchHit(title="标题二", url="https://example.com/b", snippet="摘要二",
                             provider="so360"),
        ]

    monkeypatch.setitem(search._RUNNERS, "so360", fake_runner)
    session = Session()
    ctx = ToolContext(session=session, question="海康威视 2025 年报")
    result = search.web_search(ctx, "海康威视 2025 年报", max_results=2, site="cninfo.com.cn")
    assert result["ok"] is True
    assert captured["query"].endswith("site:cninfo.com.cn")
    assert "[S1]" in result["content"] and "[S2]" in result["content"]
    assert {s["id"] for s in session.sources.snapshot()} == {"S1", "S2"}
    assert all(not s["opened"] for s in session.sources.snapshot())


def test_core_query_removes_metric_suffix_but_keeps_report():
    assert search._core_query("海康威视 2025 年报 营收 925亿") == "海康威视 2025 年报"
    # Bing 只有「2025 年报」才稳定返回年报，不能保留「2025年年度报告」
    assert search._core_query("海康威视 2025年年度报告 营业收入 净利润") == "海康威视 2025 年报"
    assert search._core_query("海康威视 2025年年度报告 营业收入") == "海康威视 2025 年报"
    assert search._core_query("海康威视 2025年年度报告") == "海康威视 2025 年报"
    assert search._core_query("海康威视 2025 年报") == "海康威视 2025 年报"
    assert search._core_query("国睿科技 四创电子 关联交易") == "国睿科技 四创电子 关联交易"
    # 普通新闻/知识查询不要被报告词归一化误改
    assert search._core_query("2026年12月 人工智能 重大新闻") == "2026年12月 人工智能 重大新闻"
    # 报告词在开头且没有实体时不要删成只有“年报”
    assert search._core_query("年报 海康威视 2025") == "年报 海康威视 2025"


def test_fallback_and_site_fallback_use_core_query(monkeypatch):
    settings = Settings(search_provider="auto", request_timeout=2)
    monkeypatch.setattr(search, "get_settings", lambda: settings)
    seen: list[tuple[str, str]] = []

    def failed_360(query, limit, s):
        seen.append(("so360", query))
        raise search.SearchProviderError("so360", "exec_error", "验证码")

    def slow_bing(query, limit, s):
        seen.append(("bing", query))
        return [search.SearchHit(title="年报", url="https://example.com/pdf",
                                 snippet="年度报告", provider="bing")]

    monkeypatch.setitem(search._RUNNERS, "so360", failed_360)
    monkeypatch.setitem(search._RUNNERS, "bing", slow_bing)
    ctx = ToolContext(session=Session(), question="q")
    with_site = search.web_search(ctx, "海康威视 2025 年报 营收 归母净利润",
                                  max_results=2, site="cninfo.com.cn")
    assert with_site["ok"] is True
    assert seen[0][0] == "bing"  # site 查询下自动切到 Bing 优先
    assert seen[0][1] == "海康威视 2025 年报 site:cninfo.com.cn"
    assert with_site["data"]["query_simplified"] is True
    assert "不保证严格过滤" in with_site["content"]

    seen.clear()
    no_site = search.web_search(ctx, "海康威视 2025 年报 营收 归母净利润", max_results=2)
    assert no_site["ok"] is True
    assert seen[0] == ("so360", "海康威视 2025 年报 营收 归母净利润")
    assert seen[1] == ("bing", "海康威视 2025 年报")
    assert "已自动降级" in no_site["content"]
    assert "简化查询" in no_site["content"]


def test_web_search_falls_back_and_warns_model(monkeypatch):
    settings = Settings(search_provider="auto", request_timeout=2)
    monkeypatch.setattr(search, "get_settings", lambda: settings)

    def failed_360(query, limit, s):
        raise search.SearchProviderError("so360", "exec_error", "360 搜索跳出验证码，当前被限频")

    def ok_bing(query, limit, s):
        return [search.SearchHit(title="年度报告", url="https://example.com/report",
                                 snippet="摘要", provider="bing")]

    monkeypatch.setitem(search._RUNNERS, "so360", failed_360)
    monkeypatch.setitem(search._RUNNERS, "bing", ok_bing)
    ctx = ToolContext(session=Session(), question="q")
    result = search.web_search(ctx, "海康威视 2025 年报", max_results=2)
    assert result["ok"] is True
    assert result["data"]["provider"] == "bing"
    assert result["data"]["fallback_used"] is True
    assert "已自动降级" in result["content"]
    assert "相关性可能下降" in result["content"]


def test_web_search_empty_and_bad_args(monkeypatch):
    settings = Settings(search_provider="so360", request_timeout=2)
    monkeypatch.setattr(search, "get_settings", lambda: settings)
    monkeypatch.setitem(search._RUNNERS, "so360", lambda q, n, s: [])
    ctx = ToolContext(session=Session(), question="x")
    empty = search.web_search(ctx, "不存在的查询")
    assert empty["ok"] is False and empty["error_type"] == "empty"
    assert "没有搜到" in empty["content"]
    bad = search.web_search(ctx, "   ")
    assert bad["ok"] is False and bad["error_type"] == "bad_args"
