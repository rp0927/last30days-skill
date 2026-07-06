"""Keyless Google News RSS retrieval scoped to Korean-language Korea results."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

from . import http

RSS_URL = "https://news.google.com/rss/search"
ARTICLE_URL = "https://news.google.com/articles/{article_id}"
BATCHEXECUTE_URL = "https://news.google.com/_/DotsSplashUi/data/batchexecute"
NEWS_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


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
    for item in items:
        item.setdefault("metadata", {})
        item["metadata"]["search_query"] = query
        item["metadata"]["relevance_queries"] = [query, rss_query]
        item["metadata"]["evidence_type"] = "news"
        item["metadata"]["body_fetched"] = False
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


def decode_google_news_url(url: str) -> str | None:
    """Best-effort decode of a Google News RSS article URL to publisher URL."""
    encoded_id = _google_news_article_id(url)
    if not encoded_id:
        return None
    offline = _decode_legacy_article_id(encoded_id)
    if offline and offline.startswith(("http://", "https://")):
        return offline
    return _decode_article_id_via_batchexecute(encoded_id)


def _node_text(parent: ET.Element, name: str) -> str:
    node = parent.find(name)
    return node.text if node is not None and node.text else ""


def _google_news_article_id(url: str) -> str | None:
    parsed = urlparse(url or "")
    if parsed.netloc.lower() != "news.google.com":
        return None
    parts = [part for part in parsed.path.split("/") if part]
    if "articles" not in parts:
        return None
    try:
        index = parts.index("articles")
        return parts[index + 1]
    except (ValueError, IndexError):
        return None


def _decode_legacy_article_id(encoded_id: str) -> str | None:
    try:
        padded = encoded_id + "=" * (-len(encoded_id) % 4)
        raw = base64.urlsafe_b64decode(padded)
    except (ValueError, TypeError):
        return None
    prefix = bytes([0x08, 0x13, 0x22])
    suffix = bytes([0xD2, 0x01, 0x00])
    if raw.startswith(prefix):
        raw = raw[len(prefix):]
    if raw.endswith(suffix):
        raw = raw[:-len(suffix)]
    if not raw:
        return None
    offset = 2 if raw[0] >= 0x80 else 1
    if len(raw) <= offset:
        return None
    length = raw[0] if raw[0] < 0x80 else raw[1]
    candidate = raw[offset:offset + length].decode("utf-8", errors="ignore")
    if candidate.startswith("AU_yqL"):
        return None
    return candidate or None


def _decode_article_id_via_batchexecute(encoded_id: str) -> str | None:
    params = _fetch_decode_params(encoded_id)
    if not params:
        return None
    signature, timestamp, cookies = params
    request_payload = [
        "garturlreq",
        [
            [
                "X",
                "X",
                ["X", "X"],
                None,
                None,
                1,
                1,
                "US:en",
                None,
                1,
                None,
                None,
                None,
                None,
                None,
                0,
                1,
            ],
            "X",
            "X",
            1,
            [1, 1, 1],
            1,
            1,
            None,
            0,
            0,
            None,
            0,
        ],
        encoded_id,
        int(timestamp),
        signature,
    ]
    batch = [[["Fbv4je", json.dumps(request_payload, separators=(",", ":"))]]]
    data = urllib.parse.urlencode({
        "f.req": json.dumps(batch, separators=(",", ":")),
    }).encode("utf-8")
    req = urllib.request.Request(
        BATCHEXECUTE_URL,
        data=data,
        headers={
            "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
            "User-Agent": NEWS_USER_AGENT,
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Cookie": "; ".join(cookies),
            "Origin": "https://news.google.com",
            "Referer": "https://news.google.com/",
            "X-Same-Domain": "1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            text = response.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    return _parse_batchexecute_response(text)


def _fetch_decode_params(encoded_id: str) -> tuple[str, str, list[str]] | None:
    seed_cookies = ["CONSENT=PENDING+987"]
    req = urllib.request.Request(
        ARTICLE_URL.format(article_id=encoded_id),
        headers={
            "User-Agent": NEWS_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Cookie": "; ".join(seed_cookies),
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            body = response.read().decode("utf-8", errors="replace")
            cookies = _merge_cookies(seed_cookies, response.headers.get_all("Set-Cookie") or [])
    except Exception:
        return None
    signature = _extract_attr(body, "data-n-a-sg")
    timestamp = _extract_attr(body, "data-n-a-ts")
    if not signature or not timestamp:
        return None
    return signature, timestamp, cookies


def _parse_batchexecute_response(text: str) -> str | None:
    try:
        json_part = text.split("\n\n", 1)[1].strip()
        parsed = json.loads(json_part)
        inner_json = parsed[0][2]
        inner = json.loads(inner_json)
        decoded = inner[1]
    except (IndexError, TypeError, json.JSONDecodeError):
        decoded = _extract_garturlres_url(text)
        if not decoded:
            return None
        try:
            return json.loads(f'"{decoded}"')
        except json.JSONDecodeError:
            return decoded.replace("\\/", "/")
    return decoded if isinstance(decoded, str) and decoded.startswith(("http://", "https://")) else None


def _extract_attr(raw_html: str, attr_name: str) -> str | None:
    match = re.search(rf'{re.escape(attr_name)}="([^"]+)"', raw_html)
    return html.unescape(match.group(1)) if match else None


def _merge_cookies(existing: list[str], set_cookie_headers: list[str]) -> list[str]:
    cookies: dict[str, str] = {}
    for cookie in [*existing, *set_cookie_headers]:
        first = cookie.split(";", 1)[0].strip()
        if not first:
            continue
        name, _, value = first.partition("=")
        cookies[name] = value
    return [f"{name}={value}" for name, value in cookies.items()]


def _extract_garturlres_url(text: str) -> str | None:
    markers = [
        r'[\\"garturlres\\",\\"',
        r'["garturlres","',
        r'[\\\"garturlres\\\",\\\"',
    ]
    for marker in markers:
        start = text.find(marker)
        if start == -1:
            continue
        cursor = start + len(marker)
        end = cursor
        while end < len(text):
            if text[end:end + 3] == r'\",':
                return text[cursor:end]
            if text[end:end + 2] == '",':
                return text[cursor:end]
            end += 1
    return None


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
