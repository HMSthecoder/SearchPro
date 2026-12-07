import os
import re
from typing import Dict, List

import requests
import trafilatura


def search_searxng(topic: str) -> List[Dict[str, str]]:
    searxng_url = os.getenv("SEARXNG_URL", "http://localhost:8080").rstrip("/")
    response = requests.get(
        f"{searxng_url}/search",
        params={"q": topic, "format": "json"},
        timeout=10,
    )
    response.raise_for_status()
    results = response.json().get("results", [])

    formatted_results = []
    for result in results[:5]:
        title = result.get("title", "").strip()
        url = result.get("url", "").strip()
        snippet = result.get("content", "").strip()
        if not title or not url:
            continue

        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            extracted = trafilatura.extract(
                downloaded,
                output_format="markdown",
            )
            if extracted:
                snippet = extracted.strip()

        if snippet:
            formatted_results.append({
                "title": title,
                "url": url,
                "snippet": snippet,
            })

    return formatted_results


def append_sources_section(report: str, search_results: List[Dict[str, str]]) -> str:
    """Append a numbered Sources section and remove any duplicate trailing section."""
    base_report = re.sub(
        r"\n{0,2}#{1,6}\s+Sources\s*\n.*\Z",
        "",
        report.strip(),
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()

    seen_urls = set()
    sources = []
    for result in search_results:
        url = str(result.get("url", "")).strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        title = str(result.get("title", "")).strip()
        sources.append((title, url))

    if not sources:
        return base_report

    source_lines = [
        f"[{index}] {title} - {url}" if title else f"[{index}] {url}"
        for index, (title, url) in enumerate(sources, start=1)
    ]
    return f"{base_report}\n\n## Sources\n\n" + "\n".join(source_lines)
