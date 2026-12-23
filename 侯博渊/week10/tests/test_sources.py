from agent.sources import SourceRegistry, canonical_url, domain_of


def test_source_ids_are_stable_and_deduplicated():
    reg = SourceRegistry()
    a = reg.add_web("https://example.com/a", title="A", snippet="first", provider="test")
    b = reg.add_web("https://example.com/a#fragment", title="A longer title", snippet="second")
    c = reg.add_web("https://example.com/b", title="B")
    assert a.id == "S1"
    assert b.id == "S1" and c.id == "S2"
    assert len(reg) == 2
    assert "A longer title" in reg.get("S1").title
    assert reg.resolve("[S1]").url == "https://example.com/a"
    assert reg.resolve("https://example.com/b").id == "S2"


def test_citation_and_snapshot():
    reg = SourceRegistry()
    s1 = reg.add_web("https://example.com/a", title="A")
    s2 = reg.add_web("https://example.com/b", title="B")
    reg.mark_opened(s1.id, "x" * 100)
    assert reg.cited_ids("结论 [S2]，补充 [S9]，再次 [S1]") == ["S2", "S1"]
    snap = reg.snapshot(["S2", "S1"])
    assert [x["id"] for x in snap] == ["S2", "S1"]
    assert reg.get("S1").opened is True and reg.get("S1").content_chars == 100


def test_url_helpers():
    assert domain_of("https://www.example.com/a") == "example.com"
    assert canonical_url("https://Example.com/a/#frag") == "https://example.com/a"
    assert canonical_url("not a url") == "not a url"
