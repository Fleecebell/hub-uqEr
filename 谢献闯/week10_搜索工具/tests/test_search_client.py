import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from search_client import (  # noqa: E402
    FetchError,
    SearchClient,
    _is_relevant,
    canonical_url,
    strip_html,
)


class SearchClientUnitTests(unittest.TestCase):
    def test_strip_html(self):
        self.assertEqual(strip_html("<p>你好 <b>世界</b></p>"), "你好 世界")

    def test_canonical_url_removes_tracking_and_fragment(self):
        url = "https://Example.com/news/?utm_source=x&id=2#section"
        self.assertEqual(canonical_url(url), "https://example.com/news?id=2")

    def test_relevance_rejects_calendar_for_ai_query(self):
        result = {
            "title": "2026年农历日历_百度百科",
            "snippet": "2026年农历日历对应公元2026年。",
            "url": "https://baike.baidu.com/item/2026",
        }
        self.assertFalse(_is_relevant("2026年12月 AI 重要发布", result))

    def test_relevance_accepts_relevant_ai_news(self):
        result = {
            "title": "2026年12月 AI 重要发布汇总",
            "snippet": "本月 AI 模型与机器人领域的重要发布。",
            "url": "https://example.com/ai-news",
        }
        self.assertTrue(_is_relevant("2026年12月 AI 重要发布", result))

    def test_blocks_localhost_fetch(self):
        client = SearchClient()
        with self.assertRaises(FetchError):
            client.fetch("http://127.0.0.1/")


if __name__ == "__main__":
    unittest.main()
