import socket

import pytest

from agent.config import Settings
from agent.session import Session
from agent.tools import fetch
from agent.tools.base import ToolContext

ARTICLE_HTML = """<!doctype html>
<html lang="zh-CN"><head>
<title>海康威视2025年年报：营收925.08亿元</title>
<meta name="description" content="公司2025年营业收入925.08亿元">
<meta property="article:published_time" content="2026-04-18T08:00:00+08:00">
</head><body>
<header><nav><a href="#">首页</a> 新闻 财经</nav></header>
<div class="main">
  <div class="sidebar"><a href="#">热门推荐</a></div>
  <article class="article">
    <h1>海康威视2025年年报</h1>
    <p>公司2025年实现营业收入925.08亿元，同比增长0.01%。</p>
    <p>归属于上市公司股东的净利润为141.95亿元，同比增长18.52%。</p>
    <div class="share">使用“扫一扫”即可将网页分享至朋友圈</div>
    <p>扫码关注微信公众号获取更多内容</p>
    <a href="#">相关新闻一</a>
  </article>
</div>
<footer>版权所有</footer>
<script>alert("should not be extracted")</script>
</body></html>"""


def test_decode_bytes_variants():
    assert fetch.decode_bytes("海康威视".encode("gb18030"), "text/html; charset=gbk") == "海康威视"
    raw_meta = "<html><head><meta charset='gb2312'></head><body>中文</body></html>".encode("gb18030")
    assert "中文" in fetch.decode_bytes(raw_meta)
    # 服务端错标 iso-8859-1，但实际是 UTF-8 的中文页
    assert fetch.decode_bytes("中文".encode("utf-8"), "text/html; charset=ISO-8859-1") == "中文"


def test_metadata_title_without_title_tag():
    # og:title 存在但没有 <title> 时不能被条件表达式的优先级吃掉
    page = fetch.html_to_content(
        "<html><head><meta property='og:title' content='只有 og 标题'></head>"
        "<body><article><h1>正文 h1</h1><p>第一段正文内容。</p></article></body></html>"
    )
    assert page.title == "只有 og 标题"


def test_html_extract_metadata_and_body():
    page = fetch.html_to_content(ARTICLE_HTML, max_chars=5000)
    assert "海康威视2025年年报" in page.title
    assert page.published == "2026-04-18"
    assert "营业收入925.08" in page.text
    assert "141.95" in page.text
    assert "相关新闻一" not in page.text
    assert "扫码关注" not in page.text
    assert "alert(" not in page.text


def test_pdf_date_parsing():
    assert fetch.parse_pdf_published("二〇二六年四月十八日") == "2026-04-18"
    assert fetch.parse_pdf_published("2025 年 3 月 5 日发布") == "2025-03-05"
    assert fetch.parse_pdf_published("没有日期") == ""


def test_focus_selection_prefers_relevant_paragraphs():
    pieces = ["无关内容，说的是天气和旅游。" for _ in range(12)]
    pieces.insert(6, "目标词出现在这里：营业收入为925.08亿元，同比增长0.01%。")
    pieces += ["另一段无关内容，介绍办公软件。" for _ in range(12)]
    text, hit = fetch.select_focus(pieces, "目标词 营业收入", max_chars=120)
    assert hit is True
    assert "925.08" in text
    assert len(text) <= 120


def test_open_url_with_mocked_download(monkeypatch):
    session = Session()
    ctx = ToolContext(session=session, question="海康威视2025年营业收入")
    monkeypatch.setattr(fetch, "get_settings", lambda: Settings(request_timeout=2))
    monkeypatch.setattr(fetch, "_check_public_url", lambda url, settings: None)
    monkeypatch.setattr(
        fetch, "_download",
        lambda url, timeout: (ARTICLE_HTML.encode("utf-8"), "https://example.com/article",
                              "text/html; charset=utf-8", "https://example.com/article"),
    )
    result = fetch.open_url(ctx, "https://example.com/article", max_chars=1200)
    assert result["ok"] is True
    assert "来源编号：S1" in result["content"]
    assert "925.08" in result["content"]
    src = session.sources.get("S1")
    assert src is not None and src.opened and src.title
    assert result["data"]["source_id"] == "S1"


def test_open_url_rejects_bad_scheme():
    ctx = ToolContext(session=Session())
    for value in ("file:///etc/passwd", "ftp://example.com/a", "not-a-url"):
        result = fetch.open_url(ctx, value)
        assert result["ok"] is False
        assert result["error_type"] == "bad_args"


def test_private_address_is_blocked(monkeypatch):
    monkeypatch.setattr(
        socket, "getaddrinfo",
        lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))],
    )
    with pytest.raises(fetch.FetchError) as e:
        fetch._check_public_url("https://example.com/x", Settings())
    assert "内网" in str(e.value) or "保留地址" in str(e.value)


def test_bad_content_type(monkeypatch):
    ctx = ToolContext(session=Session())
    monkeypatch.setattr(fetch, "get_settings", lambda: Settings(request_timeout=2))
    monkeypatch.setattr(fetch, "_check_public_url", lambda url, settings: None)
    monkeypatch.setattr(
        fetch, "_download",
        lambda url, timeout: (b"GIF89a", "https://example.com/a.gif", "image/gif",
                              "https://example.com/a.gif"),
    )
    result = fetch.open_url(ctx, "https://example.com/a.gif")
    assert result["ok"] is False
    assert result["error_type"] == "empty"
    assert "不支持" in result["content"]
