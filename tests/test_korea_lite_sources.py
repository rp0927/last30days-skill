import unittest
import json
from unittest.mock import patch

from lib import gdelt_doc, google_news_rss_kr, http, korea_deep_enrichment, korea_site_links, schema, signals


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

    def test_google_news_batchexecute_response_parser_extracts_decoded_url(self):
        inner = json.dumps(["garturlres", "https://example.co.kr/article", 1])
        body = ")]}'\n\n" + json.dumps([["wrb.fr", "Fbv4je", inner]])
        self.assertEqual(
            "https://example.co.kr/article",
            google_news_rss_kr._parse_batchexecute_response(body),
        )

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

    def test_korea_deep_extracts_metrics_products_and_strategy(self):
        raw_html = """
        <html><head><script>ignore me</script></head><body>
        업스테이지 컴퍼니는 모델-에이전트-포털 수직 통합을 추진한다.
        전 세계 200개 이상 기업이 업스테이지 AI를 도입했고 상반기 신규 계약액은 전년도 전체 실적을 초과했다.
        누적 7,300억 원 투자와 타임리 600여 기관 활용이 확인됐다.
        Document Parse는 0.6 seconds per page 처리와 $0.01/page API를 제공한다.
        </body></html>
        """
        text = korea_deep_enrichment.extract_plain_text(raw_html)
        self.assertNotIn("ignore me", text)
        signals_found = korea_deep_enrichment.extract_korea_signals(text)
        self.assertIn("업스테이지 컴퍼니", signals_found["strategy_signals"])
        self.assertTrue(any("200개 이상 기업" in item for item in signals_found["metrics"]))
        self.assertTrue(any("7,300억" in item for item in signals_found["metrics"]))
        self.assertIn("Document Parse", signals_found["products"])

    def test_korea_deep_quick_mode_skips_body_fetch(self):
        items, artifact = korea_deep_enrichment.search_korea_deep_enrichment(
            "업스테이지", "2026-06-06", "2026-07-06", depth="quick"
        )
        self.assertEqual([], items)
        self.assertEqual("korea_deep_enrichment", artifact["label"])
        self.assertIn("quick depth", artifact["skipped"])
        self.assertIn("업스테이지", artifact["grok_x_query_pack"])

    def test_korea_deep_builds_upstage_grok_query_pack(self):
        pack = korea_deep_enrichment.build_grok_x_query_pack("업스테이지 Upstage AI")
        self.assertIn("Solar Pro", pack)
        self.assertIn("Document Parse", pack)
        self.assertIn("타임리 업스테이지", pack)

    def test_korea_deep_upstage_news_seed_pages_are_available(self):
        pages = korea_deep_enrichment._news_seed_pages("업스테이지 Upstage AI")
        urls = [url for _title, url, _date in pages]
        self.assertTrue(any("v.daum.net" in url for url in urls))
        self.assertTrue(any("yna.co.kr" in url for url in urls))

    def test_korean_relevance_uses_relevance_queries_aliases(self):
        item = schema.SourceItem(
            item_id="kr1",
            source="google_news_rss_kr",
            title="업스테이지, AI 서비스 확장",
            body="업스테이지 컴퍼니와 타임리 통합 소식",
            url="https://example.co.kr/article",
            metadata={"relevance_queries": ["업스테이지", "타임리 업스테이지"]},
        )
        score = signals.local_relevance(item, "What recent evidence matters for Upstage AI?")
        self.assertGreaterEqual(score, 0.3)


if __name__ == "__main__":
    unittest.main()
