"""Keyless GDELT DOC API retrieval."""

from __future__ import annotations

import hashlib
import re
import urllib.parse
from datetime import datetime
from urllib.parse import urlparse

from . import http

DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


def search_gdelt_doc(
    query: str,
    from_date: str,
    to_date: str,
    *,
    depth: str = "default",
) -> tuple[list[dict], dict]:
    """Fetch article-list results from GDELT DOC API without credentials."""
    count = {"quick": 10, "default": 20, "deep": 35}.get(depth, 20)
    clean_query = _clean_query(query)
    params = {
        "query": clean_query,
        "mode": "artlist",
        "format": "json",
        "sort": "DateDesc",
        "maxrecords": count,
        "startdatetime": from_date.replace("-", "") + "000000",
        "enddatetime": to_date.replace("-", "") + "235959",
    }
    artifact = {
        "label": "gdelt_kr",
        "webSearchQueries": [clean_query],
        "resultCount": 0,
        "dateRange": {"from": from_date, "to": to_date},
    }
    try:
        data = http.request("GET", DOC_URL, params=params, timeout=20, retries=3)
    except http.HTTPError as exc:
        artifact["error"] = str(exc)
        return [], artifact
    if not isinstance(data, dict):
        artifact["error"] = "Unexpected non-JSON GDELT response"
        return [], artifact
    articles = data.get("articles") or []
    items = parse_gdelt_articles(articles, limit=count)
    for item in items:
        item.setdefault("metadata", {})
        item["metadata"]["search_query"] = query
        item["metadata"]["relevance_queries"] = [query, clean_query]
        item["metadata"]["evidence_type"] = "news"
        item["metadata"]["body_fetched"] = False
    artifact["resultCount"] = len(items)
    return items, artifact


def parse_gdelt_articles(articles: list[dict], *, limit: int = 20) -> list[dict]:
    out: list[dict] = []
    for index, article in enumerate(articles[:limit], start=1):
        if not isinstance(article, dict):
            continue
        url = str(article.get("url") or "").strip()
        title = _clean_text(str(article.get("title") or ""))
        if not url and not title:
            continue
        date_value = _parse_gdelt_date(
            str(article.get("seendate") or article.get("publishedDate") or "")
        )
        domain = str(article.get("domain") or "").strip().lower() or _domain(url)
        source_country = str(article.get("sourcecountry") or "")
        language = str(article.get("language") or "")
        out.append({
            "id": f"GD{index}-{_stable_id(url or title)}",
            "title": title,
            "url": url,
            "source_domain": domain,
            "snippet": _clean_text(str(article.get("socialimage") or "")),
            "date": date_value,
            "date_confidence": "high" if date_value else "low",
            "relevance": 0.72,
            "why_relevant": "GDELT DOC article-list result",
            "metadata": {
                "source_country": source_country,
                "language": language,
            },
        })
    return out


def _clean_query(query: str) -> str:
    return " ".join(str(query or "").split())


def _clean_text(value: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", value or "").split())


def _parse_gdelt_date(value: str) -> str | None:
    value = (value or "").strip()
    if not value:
        return None
    for fmt in ("%Y%m%d%H%M%S", "%Y%m%dT%H%M%SZ", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d"):
        try:
            return datetime.strptime(value[: len(datetime.now().strftime(fmt))], fmt).date().isoformat()
        except ValueError:
            continue
    # GDELT often returns compact timestamps. Keep a tolerant final path.
    compact = re.sub(r"\D", "", value)
    if len(compact) >= 8:
        try:
            return datetime.strptime(compact[:8], "%Y%m%d").date().isoformat()
        except ValueError:
            return None
    return None


def _domain(url: str) -> str:
    if not url:
        return ""
    return urlparse(url).netloc.lower()


def _stable_id(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8", errors="ignore")).hexdigest()[:10]
