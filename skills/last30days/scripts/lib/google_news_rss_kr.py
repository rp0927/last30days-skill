"""Keyless Google News RSS retrieval scoped to Korean-language Korea results."""

from __future__ import annotations

import hashlib
import html
import re
import urllib.parse
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

from . import http

RSS_URL = "https://news.google.com/rss/search"


def build_query(query: str) -> str:
    """Return a Google News RSS query constrained to the last 30 days."""
    query = " ".join(str(query or "").split())
    if not query:
        return "when:30d"
    if "when:" in query.lower():
        return query
    return f"{query} when:30d"


def search_google_news_rss_kr(
    query: str,
    from_date: str,
    to_date: str,
    *,
    depth: str = "default",
) -> tuple[list[dict], dict]:
    """Fetch Google News RSS results for Korean locale.

    Google News RSS is public and keyless. The feed is best treated as
    news-discovery evidence, not as a full-text source.
    """
    count = {"quick": 8, "default": 15, "deep": 25}.get(depth, 15)
    rss_query = build_query(query)
    params = {
        "q": rss_query,
        "hl": "ko",
        "gl": "KR",
        "ceid": "KR:ko",
    }
    url = f"{RSS_URL}?{urllib.parse.urlencode(params)}"
    raw = http.request("GET", url, raw=True, timeout=20, retries=3)
    items = parse_google_news_rss(raw, limit=count)
    artifact = {
        "label": "google_news_rss_kr",
        "webSearchQueries": [rss_query],
        "resultCount": len(items),
        "dateRange": {"from": from_date, "to": to_date},
    }
    return items, artifact


def parse_google_news_rss(raw_xml: str, *, limit: int = 15) -> list[dict]:
    root = ET.fromstring(raw_xml)
    out: list[dict] = []
    for index, item in enumerate(root.findall(".//item")[:limit], start=1):
        title = _clean_text(_node_text(item, "title"))
        url = _node_text(item, "link").strip()
        snippet = _clean_text(_node_text(item, "description"))
        pub_date = _parse_rfc822_date(_node_text(item, "pubDate"))
        source_node = item.find("source")
        source_name = _clean_text(source_node.text or "") if source_node is not None else ""
        source_url = source_node.attrib.get("url", "") if source_node is not None else ""
        out.append({
            "id": f"GNR{index}-{_stable_id(url or title)}",
            "title": title,
            "url": url,
            "source_domain": _domain(source_url or url),
            "snippet": snippet,
            "date": pub_date,
            "date_confidence": "high" if pub_date else "low",
            "relevance": 0.74,
            "why_relevant": "Google News RSS Korea result",
            "metadata": {
                "source_name": source_name,
                "source_url": source_url,
                "locale": "ko-KR",
            },
        })
    return out


def _node_text(parent: ET.Element, name: str) -> str:
    node = parent.find(name)
    return node.text if node is not None and node.text else ""


def _clean_text(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value or "")
    value = html.unescape(value)
    return " ".join(value.split())


def _parse_rfc822_date(value: str) -> str | None:
    if not value:
        return None
    try:
        return parsedate_to_datetime(value).date().isoformat()
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def _domain(url: str) -> str:
    if not url:
        return ""
    return urlparse(url).netloc.lower()


def _stable_id(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8", errors="ignore")).hexdigest()[:10]
