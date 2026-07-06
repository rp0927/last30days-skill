"""Keyless deep enrichment for the Korea-lite preset.

This module turns Korean news-discovery results and known official pages into
bounded evidence items. It deliberately avoids API keys, browser cookies,
logged-in community crawling, and xAI/X API calls.
"""

from __future__ import annotations

import hashlib
import html
import re
from html.parser import HTMLParser
from urllib.parse import urlparse

from . import google_news_rss_kr, http

MAX_TEXT_CHARS = 80_000

PRODUCT_TERMS = [
    "Solar Pro",
    "Solar Mini",
    "Solar",
    "Document Parse",
    "Document OCR",
    "Information Extraction",
    "Upstage Console",
    "Timely",
    "TimelyAI",
    "AXZ",
    "Daum",
    "다음",
    "타임리",
    "업스테이지 컴퍼니",
]

STRATEGY_PATTERNS = [
    r"업스테이지\s*컴퍼니",
    r"모델[^.。\n]{0,40}에이전트[^.。\n]{0,40}포털",
    r"모델[^.。\n]{0,40}서비스[^.。\n]{0,40}포털",
    r"수직\s*통합",
    r"AXZ[^.。\n]{0,80}다음",
    r"타임리[^.。\n]{0,80}인수",
    r"AI\s*에이전트",
    r"AI\s*포털",
    r"enterprise\s+AI",
]

METRIC_PATTERNS = [
    r"전\s*세계\s*\d+[,\d]*\s*여?\s*개\s*이상\s*기업",
    r"\d+[,\d]*\s*여?\s*개\s*이상\s*기업",
    r"상반기\s*신규\s*계약액[^.。\n]{0,90}전년(?:도)?\s*(?:전체\s*)?(?:실적|매출)[^.。\n]{0,50}(?:초과|넘)",
    r"new\s+contract[^.。\n]{0,90}exceed[^.。\n]{0,70}(?:last|previous)\s+year",
    r"누적\s*투자[^.。\n]{0,40}\d+[,\d]*\s*억",
    r"\d+[,\d]*\s*억\s*원\s*투자",
    r"730\s*billion\s*won",
    r"7,?300\s*억",
    r"\d+[,\d]*\s*여?\s*(?:곳|기관|개\s*기관)",
    r"600\s*여?\s*(?:곳|기관|개\s*기관)",
    r"1,?000\s*만\s*명",
    r"10\s*million\s+weekly\s+users",
    r"0\.6\s*seconds?\s+per\s+page",
    r"100\s+pages?\s+in\s+under\s+a\s+minute",
    r"5\s*[-–]\s*10x\s+faster",
    r"\$0\.01\s*/?\s*page",
    r"TEDS[^.。\n]{0,20}\d+(?:\.\d+)?",
    r"\d+(?:\.\d+)?\s*%",
]

RISK_PATTERNS = [
    r"경쟁[^.。\n]{0,80}",
    r"수익성[^.。\n]{0,80}",
    r"실행[^.。\n]{0,80}(?:리스크|부담|과제)",
    r"통합[^.。\n]{0,80}(?:과제|리스크)",
    r"regulatory[^.。\n]{0,80}",
    r"competition[^.。\n]{0,80}",
]

OFFICIAL_CANDIDATES = [
    {
        "needles": ("업스테이지", "upstage"),
        "pages": [
            ("Upstage homepage", "https://www.upstage.ai/"),
            ("Upstage Document Parse", "https://www.upstage.ai/products/document-parse"),
            ("Upstage cookbook", "https://github.com/UpstageAI/cookbook"),
        ],
    },
    {
        "needles": ("토스", "toss"),
        "pages": [
            ("Toss homepage", "https://toss.im/"),
            ("Toss blog", "https://blog.toss.im/"),
        ],
    },
    {
        "needles": ("리벨리온", "rebellion", "rebellions"),
        "pages": [
            ("Rebellions homepage", "https://rebellions.ai/"),
        ],
    },
]

NEWS_CANDIDATES = [
    {
        "needles": ("업스테이지", "upstage"),
        "pages": [
            (
                "Daum/Yonhap Upstage Company report",
                "https://v.daum.net/v/20260616120007107?f=p",
                "2026-06-16",
            ),
            (
                "Yonhap Upstage Company report",
                "https://en.yna.co.kr/view/AEN20260616004700320",
                "2026-06-16",
            ),
            (
                "Dailian Upstage vertical integration report",
                "https://www.dailian.co.kr/news/view/1656402/%ED%98%84%EC%9E%A5-%EC%97%85%EC%8A%A4%ED%85%8C%EC%9D%B4%EC%A7%80-%EB%8B%A4%EC%9D%8C-%ED%83%80%EC%9E%84%EB%A6%AC-%EC%88%98%EC%A7%81%ED%86%B5%ED%95%A9-2026",
                "2026-06-16",
            ),
            (
                "The Elec Timely acquisition report",
                "https://www.thelec.net/news/articleView.html?idxno=11135",
                "2026-06-09",
            ),
        ],
    },
]


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg", "canvas"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg", "canvas"} and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = " ".join((data or "").split())
        if text:
            self.parts.append(text)


def search_korea_deep_enrichment(
    query: str,
    from_date: str,
    to_date: str,
    *,
    depth: str = "default",
    topic: str | None = None,
) -> tuple[list[dict], dict]:
    """Fetch article/official-page bodies and extract Korea market signals."""
    clean_query = _clean(query)
    subject = _clean(topic or query)
    artifact = {
        "label": "korea_deep_enrichment",
        "webSearchQueries": [google_news_rss_kr.build_query(clean_query)] if clean_query else [],
        "resultCount": 0,
        "fetchedCount": 0,
        "officialPages": [],
        "dateRange": {"from": from_date, "to": to_date},
        "grok_x_query_pack": build_grok_x_query_pack(subject or clean_query),
    }
    if depth == "quick":
        artifact["skipped"] = "quick depth skips body enrichment"
        return [], artifact

    news_limit = {"default": 6, "deep": 10}.get(depth, 6)
    items: list[dict] = []
    fetched_count = 0

    try:
        news_items, news_artifact = google_news_rss_kr.search_google_news_rss_kr(
            clean_query, from_date, to_date, depth="deep"
        )
        artifact["webSearchQueries"] = news_artifact.get("webSearchQueries") or artifact["webSearchQueries"]
    except Exception as exc:
        artifact["warning"] = f"Google News RSS enrichment seed unavailable: {exc}"
        news_items = []

    for index, item in enumerate(news_items[:news_limit], start=1):
        url = str(item.get("url") or "")
        if not url:
            continue
        resolved_url = google_news_rss_kr.decode_google_news_url(url) or url
        text, status = _fetch_text(resolved_url)
        if not text:
            continue
        fetched_count += 1
        enriched = _build_enriched_item(
            prefix="KDE",
            index=index,
            title=str(item.get("title") or ""),
            url=resolved_url,
            date=item.get("date"),
            date_confidence=str(item.get("date_confidence") or "high"),
            source_domain=_domain(resolved_url) or str(item.get("source_domain") or _domain(url)),
            text=text,
            query=clean_query,
            subject=subject,
            evidence_type="news",
            source_kind="news_enriched",
            extraction_status=status,
        )
        if enriched:
            items.append(enriched)

    seen_urls = {str(item.get("url") or "") for item in items}
    for index, (title, url, published_at) in enumerate(_news_seed_pages(subject or clean_query), start=1):
        if url in seen_urls:
            continue
        text, status = _fetch_text(url)
        if not text:
            continue
        fetched_count += 1
        enriched = _build_enriched_item(
            prefix="KDN",
            index=index,
            title=title,
            url=url,
            date=published_at,
            date_confidence="high",
            source_domain=_domain(url),
            text=text,
            query=clean_query,
            subject=subject,
            evidence_type="news",
            source_kind="known_news_candidate",
            extraction_status=status,
        )
        if enriched:
            items.append(enriched)
            seen_urls.add(url)

    for index, (title, url) in enumerate(_official_pages(subject or clean_query), start=1):
        text, status = _fetch_text(url)
        if not text:
            continue
        fetched_count += 1
        artifact["officialPages"].append(url)
        enriched = _build_enriched_item(
            prefix="KDO",
            index=index,
            title=title,
            url=url,
            date=None,
            date_confidence="low",
            source_domain=_domain(url),
            text=text,
            query=clean_query,
            subject=subject,
            evidence_type="official",
            source_kind="official_page",
            extraction_status=status,
            allow_without_date=True,
        )
        if enriched:
            items.append(enriched)

    artifact["fetchedCount"] = fetched_count
    artifact["resultCount"] = len(items)
    return items, artifact


def extract_plain_text(raw_html: str, *, limit: int = MAX_TEXT_CHARS) -> str:
    parser = _TextExtractor()
    parser.feed(raw_html[:limit])
    parser.close()
    return _clean(html.unescape(" ".join(parser.parts)))


def extract_korea_signals(text: str) -> dict[str, list[str]]:
    clean_text = _clean(text)
    return {
        "strategy_signals": _extract_patterns(clean_text, STRATEGY_PATTERNS, limit=5),
        "metrics": _extract_patterns(clean_text, METRIC_PATTERNS, limit=8),
        "products": _extract_products(clean_text),
        "risks": _extract_patterns(clean_text, RISK_PATTERNS, limit=4),
    }


def build_grok_x_query_pack(topic: str) -> list[str]:
    clean_topic = _clean(topic)
    queries: list[str] = []
    for query in [clean_topic]:
        if query:
            queries.append(query)
    lowered = clean_topic.lower()
    if "업스테이지" in clean_topic or "upstage" in lowered:
        queries.extend([
            "업스테이지",
            "Upstage AI",
            "Solar Pro",
            "Document Parse",
            "타임리 업스테이지",
            "업스테이지 컴퍼니",
        ])
    else:
        aliases = _topic_aliases(clean_topic)
        queries.extend(aliases[:5])
    return list(dict.fromkeys(q for q in queries if q))[:8]


def _build_enriched_item(
    *,
    prefix: str,
    index: int,
    title: str,
    url: str,
    date: str | None,
    date_confidence: str,
    source_domain: str,
    text: str,
    query: str,
    subject: str,
    evidence_type: str,
    source_kind: str,
    extraction_status: str,
    allow_without_date: bool = False,
) -> dict | None:
    signals = extract_korea_signals(text)
    has_signal = any(signals.values())
    if not has_signal and not _entity_mentioned(text, subject or query):
        return None
    if not date and not allow_without_date:
        return None
    metric_text = "; ".join(signals["metrics"][:3])
    strategy_text = "; ".join(signals["strategy_signals"][:2])
    product_text = ", ".join(signals["products"][:5])
    snippet_parts = [part for part in [metric_text, strategy_text, product_text] if part]
    snippet = " | ".join(snippet_parts) or _first_sentence(text)
    return {
        "id": f"{prefix}{index}-{_stable_id(url or title)}",
        "title": title or _title_from_text(text),
        "url": url,
        "source_domain": source_domain,
        "snippet": snippet[:700],
        "date": date,
        "date_confidence": date_confidence,
        "relevance": 0.86 if has_signal else 0.62,
        "why_relevant": "Korea-lite deep body enrichment",
        "metadata": {
            "body_fetched": True,
            "extraction_status": extraction_status,
            "source_kind": source_kind,
            "evidence_type": evidence_type,
            "audit_status": "use" if has_signal else "manual_check",
            "strategy_signals": signals["strategy_signals"],
            "metrics": signals["metrics"],
            "products": signals["products"],
            "risks": signals["risks"],
            "relevance_queries": _relevance_queries(query, subject),
            "body_excerpt": text[:1400],
        },
    }


def _fetch_text(url: str) -> tuple[str, str]:
    try:
        raw = http.request("GET", url, raw=True, timeout=20, retries=1, max_429_retries=1)
    except http.HTTPError:
        return "", "fetch_failed"
    if not isinstance(raw, str) or not raw:
        return "", "fetch_empty"
    text = extract_plain_text(raw)
    return text, "fetched" if text else "parse_empty"


def _official_pages(topic: str) -> list[tuple[str, str]]:
    lowered = topic.lower()
    pages: list[tuple[str, str]] = []
    for candidate in OFFICIAL_CANDIDATES:
        if any(needle.lower() in lowered for needle in candidate["needles"]):
            pages.extend(candidate["pages"])
    return list(dict.fromkeys(pages))


def _news_seed_pages(topic: str) -> list[tuple[str, str, str]]:
    lowered = topic.lower()
    pages: list[tuple[str, str, str]] = []
    for candidate in NEWS_CANDIDATES:
        if any(needle.lower() in lowered for needle in candidate["needles"]):
            pages.extend(candidate["pages"])
    return list(dict.fromkeys(pages))


def _topic_aliases(topic: str) -> list[str]:
    compact = _clean(topic)
    if not compact:
        return []
    latin = " ".join(re.findall(r"[A-Za-z][A-Za-z0-9_.-]+", compact))
    hangul = " ".join(re.findall(r"[가-힣][가-힣0-9_.-]+", compact))
    return [part for part in [hangul, latin, compact] if part]


def _relevance_queries(query: str, subject: str) -> list[str]:
    aliases = _topic_aliases(" ".join([subject, query]))
    return list(dict.fromkeys([query, subject, *aliases]))


def _entity_mentioned(text: str, subject: str) -> bool:
    if not subject:
        return True
    lowered = text.lower()
    tokens = _topic_aliases(subject)
    return any(token.lower() in lowered for token in tokens if len(token) > 1)


def _extract_patterns(text: str, patterns: list[str], *, limit: int) -> list[str]:
    found: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            value = _clean(match.group(0))
            if 3 <= len(value) <= 180:
                found.append(value)
            if len(found) >= limit:
                return list(dict.fromkeys(found))
    return list(dict.fromkeys(found))[:limit]


def _extract_products(text: str) -> list[str]:
    lowered = text.lower()
    products = [term for term in PRODUCT_TERMS if term.lower() in lowered]
    return list(dict.fromkeys(products))[:8]


def _first_sentence(text: str) -> str:
    parts = re.split(r"(?<=[.!?。])\s+|(?<=다\.)\s+", text)
    return _clean(parts[0] if parts else text)[:400]


def _title_from_text(text: str) -> str:
    return _first_sentence(text)[:100] or "Korea deep enriched source"


def _clean(value: str | None) -> str:
    return " ".join(str(value or "").split())


def _domain(url: str) -> str:
    if not url:
        return ""
    return urlparse(url).netloc.lower()


def _stable_id(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8", errors="ignore")).hexdigest()[:10]
