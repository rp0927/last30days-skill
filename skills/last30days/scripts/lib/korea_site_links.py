"""Manual-check links for Korean community sites.

This source deliberately does not crawl community pages. It creates bounded
site-search links that help a human or host-side browser verify Korean
community chatter without cookies, login state, or site-specific scraping.
"""

from __future__ import annotations

import hashlib
import urllib.parse

COMMUNITY_SITES = [
    ("FMKorea", "fmkorea.com"),
    ("DCInside", "dcinside.com"),
    ("Clien", "clien.net"),
    ("TheQoo", "theqoo.net"),
    ("Ppomppu", "ppomppu.co.kr"),
    ("Ruliweb", "ruliweb.com"),
    ("Blind KR", "teamblind.com/kr"),
]


def search_korea_site_links(
    query: str,
    from_date: str,
    to_date: str,
    *,
    depth: str = "default",
) -> tuple[list[dict], dict]:
    limit = {"quick": 4, "default": 7, "deep": 7}.get(depth, 7)
    clean_query = " ".join(str(query or "").split())
    items: list[dict] = []
    for index, (name, domain) in enumerate(COMMUNITY_SITES[:limit], start=1):
        site_query = f"site:{domain} {clean_query} when:30d"
        url = "https://www.google.com/search?" + urllib.parse.urlencode({
            "q": site_query,
            "hl": "ko",
        })
        items.append({
            "id": f"KSL{index}-{_stable_id(domain + clean_query)}",
            "title": f"{name} manual community check: {clean_query}",
            "url": url,
            "source_domain": domain,
            "snippet": (
                f"Manual verification link only. Search {name} for Korean community "
                f"mentions of '{clean_query}' in the recent window."
            ),
            "date": None,
            "date_confidence": "low",
            "relevance": 0.35,
            "why_relevant": "Korean community search link; not crawled evidence",
            "metadata": {
                "manual_only": True,
                "community_name": name,
                "site_query": site_query,
                "dateRange": {"from": from_date, "to": to_date},
            },
        })
    artifact = {
        "label": "korea_site_links",
        "webSearchQueries": [item["metadata"]["site_query"] for item in items],
        "resultCount": len(items),
        "manualOnly": True,
    }
    return items, artifact


def _stable_id(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8", errors="ignore")).hexdigest()[:10]
