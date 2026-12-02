import re
from typing import Dict, List

from duckduckgo_search import DDGS


def search_duckduckgo(topic: str) -> List[Dict[str, str]]:
    results = DDGS(timeout=10).text(topic, backend="duckduckgo", max_results=5)

    formatted_results = []
    for result in results[:5]:
        title = result.get("title", "").strip()
        url = result.get("href", "").strip()
        snippet = result.get("body", "").strip()
        if title and url and snippet:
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
