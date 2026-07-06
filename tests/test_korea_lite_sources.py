import unittest
from unittest.mock import patch

from lib import gdelt_doc, google_news_rss_kr, http, korea_site_links


class KoreaLiteSourceTests(unittest.TestCase):
    def test_google_news_rss_kr_parses_fixture(self):
        raw = """<?xml version="1.0" encoding="UTF-8"?>
        <rss><channel>
          <item>
            <title>업스테이지, 새 모델 공개 - 매일경제</title>
            <link>https://news.google.com/rss/articles/mock</link>
            <pubDate>Mon, 06 Jul 2026 01:02:03 GMT</pubDate>
            <source url="https://www.mk.co.kr">매일경제</source>
            <description><![CDATA[업스테이지 관련 <b>기사</b> 요약]]></description>
          </item>
        </channel></rss>
        """
        items = google_news_rss_kr.parse_google_news_rss(raw)
        self.assertEqual(1, len(items))
        item = items[0]
        self.assertEqual("업스테이지, 새 모델 공개 - 매일경제", item["title"])
        self.assertEqual("2026-07-06", item["date"])
        self.assertEqual("www.mk.co.kr", item["source_domain"])
        self.assertEqual("업스테이지 관련 기사 요약", item["snippet"])
        self.assertEqual("ko-KR", item["metadata"]["locale"])

    def test_google_news_query_adds_recent_window_once(self):
        self.assertEqual("업스테이지 when:30d", google_news_rss_kr.build_query("업스테이지"))
        self.assertEqual("업스테이지 when:7d", google_news_rss_kr.build_query("업스테이지 when:7d"))

    def test_gdelt_doc_parses_articles_fixture(self):
        items = gdelt_doc.parse_gdelt_articles([
            {
                "url": "https://example.co.kr/article",
                "title": "Upstage expands enterprise AI",
                "seendate": "20260706112233",
                "domain": "example.co.kr",
                "sourcecountry": "South Korea",
                "language": "Korean",
            }
        ])
        self.assertEqual(1, len(items))
        item = items[0]
        self.assertEqual("2026-07-06", item["date"])
        self.assertEqual("example.co.kr", item["source_domain"])
        self.assertEqual("South Korea", item["metadata"]["source_country"])
        self.assertEqual("Korean", item["metadata"]["language"])

    def test_gdelt_doc_degrades_on_keyless_api_error(self):
        with patch.object(gdelt_doc.http, "request", side_effect=http.HTTPError("HTTP 429: Too Many Requests")):
            items, artifact = gdelt_doc.search_gdelt_doc(
                "업스테이지", "2026-06-06", "2026-07-06", depth="quick"
            )
        self.assertEqual([], items)
        self.assertEqual("gdelt_kr", artifact["label"])
        self.assertIn("HTTP 429", artifact["error"])

    def test_korea_site_links_are_manual_only(self):
        items, artifact = korea_site_links.search_korea_site_links(
            "업스테이지", "2026-06-06", "2026-07-06", depth="quick"
        )
        self.assertEqual(4, len(items))
        self.assertTrue(artifact["manualOnly"])
        for item in items:
            self.assertTrue(item["metadata"]["manual_only"])
            self.assertIn("site:", item["metadata"]["site_query"])
            self.assertIn("when:30d", item["metadata"]["site_query"])
            self.assertIsNone(item["date"])


if __name__ == "__main__":
    unittest.main()
