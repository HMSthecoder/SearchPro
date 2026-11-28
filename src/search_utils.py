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
