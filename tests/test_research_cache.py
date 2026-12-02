import hashlib
import sys
import sqlite3
import tempfile
import unittest
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from database import Database
from research_service import get_or_run_research


class ResearchCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Database(str(Path(self.temp_dir.name) / "cache.db"))

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_topic_hash_trims_lowercases_and_collapses_whitespace(self):
        expected_hash = hashlib.sha256(b"ai agents").hexdigest()

        self.assertEqual(Database._hash_topic(" AI Agents "), expected_hash)
        self.assertEqual(Database._hash_topic("ai agents"), expected_hash)
        self.assertEqual(Database._hash_topic("AI   Agents"), expected_hash)

    def test_cache_hit_skips_workflow_and_returns_under_one_second(self):
        self.database.cache_research("Conflict  Resolution", "cached report")
        run_workflow = Mock(side_effect=AssertionError("workflow must not run"))

        started = perf_counter()
        result = get_or_run_research("  conflict resolution  ", self.database, run_workflow)
        elapsed = perf_counter() - started

        self.assertEqual(result["report"], "cached report")
        self.assertTrue(result["cached"])
        self.assertEqual(run_workflow.call_count, 0)
        self.assertLess(elapsed, 1.0)

    def test_new_report_is_stored_with_hash_and_timestamp(self):
        run_workflow = Mock(return_value={"final_report": "new report"})

        result = get_or_run_research("new topic", self.database, run_workflow)

        self.assertEqual(run_workflow.call_count, 1)
        self.assertEqual(result["report"], "new report")
        self.assertFalse(result["cached"])

        cached = self.database.get_cached_report(" NEW   TOPIC ")
        self.assertEqual(cached["report"], "new report")
        self.assertTrue(cached["date"])

        with self.database._connection() as connection:
            row = connection.execute(
                "SELECT topic_hash, created_at FROM research_cache WHERE topic_hash = ?",
                (Database._hash_topic("new topic"),)
            ).fetchone()

        self.assertIsNotNone(row)
        self.assertEqual(row[0], Database._hash_topic("new topic"))
        self.assertTrue(row[1])

    def test_history_query_uses_created_at_index(self):
        with self.database._connection() as connection:
            plan = connection.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT topic, report, created_at
                FROM research_cache
                WHERE LTRIM(report) NOT LIKE 'Error generating report:%'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (10,),
            ).fetchall()

        self.assertTrue(
            any("idx_research_cache_created_at" in row[3] for row in plan),
            plan,
        )

    def test_cached_error_report_is_removed_and_retried(self):
        error_report = "Error generating report: writer prompt failed"
        self.database.cache_research("failed topic", error_report)
        run_workflow = Mock(return_value={"final_report": "recovered report"})

        result = get_or_run_research("failed topic", self.database, run_workflow)

        self.assertEqual(run_workflow.call_count, 1)
        self.assertEqual(result["report"], "recovered report")
        self.assertFalse(result["cached"])
        self.assertEqual(
            self.database.get_cached_report("failed topic")["report"],
            "recovered report",
        )

    def test_workflow_error_text_is_not_cached_as_a_report(self):
        run_workflow = Mock(
            return_value={"final_report": "Error generating report: writer failed"}
        )

        result = get_or_run_research("failed topic", self.database, run_workflow)

        self.assertIsNone(result)
        self.assertIsNone(self.database.get_cached_report("failed topic"))

    def test_failed_reports_are_not_shown_in_recent_history(self):
        self.database.cache_research(
            "failed topic",
            "Error generating report: writer prompt failed",
        )
        self.database.cache_research("successful topic", "valid report")

        recent_reports = self.database.get_recent_research()

        self.assertEqual([report["topic"] for report in recent_reports], ["successful topic"])

    def test_existing_database_rows_are_backfilled_with_topic_hashes(self):
        old_db_path = str(Path(self.temp_dir.name) / "old_cache.db")
        connection = sqlite3.connect(old_db_path)
        with connection:
            connection.execute(
                """
                CREATE TABLE research_cache (
                    id INTEGER PRIMARY KEY,
                    topic TEXT NOT NULL,
                    report TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                "INSERT INTO research_cache (topic, report) VALUES (?, ?)",
                ("Existing Topic", "existing report"),
            )
        connection.close()

        migrated_database = Database(old_db_path)

        cached = migrated_database.get_cached_report("existing topic")
        self.assertIsNotNone(cached)
        self.assertEqual(cached["report"], "existing report")


if __name__ == "__main__":
    unittest.main()
