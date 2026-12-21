"""工具层：联网搜索、网页抓取、临时知识库。"""
from tools.fetcher import fetch_url
from tools.kb import KnowledgeBase
from tools.web_search import web_search

__all__ = ["web_search", "fetch_url", "KnowledgeBase"]
