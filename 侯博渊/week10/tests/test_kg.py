from agent.session import Session
from agent.tools import kg
from agent.tools.base import ToolContext


def _ctx():
    return ToolContext(session=Session())


def test_graph_loads_expected_size():
    g = kg._graph()
    assert len(g.nodes) == 26
    assert len(g.edges) == 110
    assert g.resolve("萤石网络") == "杭州萤石网络股份有限公司"
    assert g.resolve("中国电科") == "中国电子科技集团有限公司"


def test_chain_query():
    result = kg.query_kg(_ctx(), "chain", company="萤石网络")
    assert result["ok"] is True
    assert "最长 3 跳" in result["content"]
    assert "海康威视" in result["content"]
    assert "中国电子科技集团" in result["content"]


def test_listed_query_counts_each_year():
    result = kg.query_kg(_ctx(), "listed")
    assert result["ok"] is True
    for year in ("2023", "2024", "2025"):
        assert f"{year} 年（18 家）" in result["content"]
    assert "三年没有变化" in result["content"]


def test_related_query_and_year_filter():
    result = kg.query_kg(_ctx(), "related", company="萤石网络", party="海康威视",
                         years=["2024"])
    assert result["ok"] is True
    assert "共 3 条记录" in result["content"]
    assert "2024" in result["content"]
    assert "RELATED_PURCHASE" in result["content"]
    assert "2023" not in result["content"]


def test_exists_false_and_true():
    no = kg.query_kg(_ctx(), "exists", company="国睿科技", party="四创电子")
    assert no["ok"] is True
    assert "没有" in no["content"]
    assert no["data"]["exists"] is False
    yes = kg.query_kg(_ctx(), "exists", company="萤石网络", party="海康威视")
    assert yes["ok"] is True
    assert "有直接关系" in yes["content"]
    assert yes["data"]["exists"] is True


def test_unknown_entity_is_empty_not_crash():
    result = kg.query_kg(_ctx(), "chain", company="贵州茅台")
    assert result["ok"] is False
    assert result["error_type"] == "empty"
    assert "web_search" in result["content"]


def test_invalid_args():
    assert kg.query_kg(_ctx(), "nope")["error_type"] == "bad_args"
    assert kg.query_kg(_ctx(), "exists", company="萤石网络")["error_type"] == "bad_args"
