from typing import Callable, Optional

from database import Database


def is_error_report(report: str) -> bool:
    return report.lstrip().startswith("Error generating report:")


def get_or_run_research(
    topic: str,
    database: Database,
    run_workflow: Callable[[], Optional[dict]],
) -> Optional[dict]:
    cached_report = database.get_cached_report(topic)
    if cached_report is not None:
        if is_error_report(cached_report["report"]):
            database.delete_cached_report(topic, cached_report["report"])
        else:
            return {
                "topic": topic,
                "report": cached_report["report"],
                "date": cached_report["date"],
                "cached": True,
            }

    result = run_workflow()
    if not result or not result.get("final_report"):
        return None

    report = result["final_report"]
    if is_error_report(report):
        return None

    database.cache_research(topic, report)
    return {
        "topic": topic,
        "report": report,
        "date": "Just now",
        "cached": False,
    }
