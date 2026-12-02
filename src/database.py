import hashlib
import sqlite3
import os
from contextlib import contextmanager
from typing import Iterator, Optional

class Database:
    def __init__(self, db_path="research_cache.db"):
        self.db_path = db_path
        # Create database directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(db_path)) if os.path.dirname(db_path) else '.', exist_ok=True)
        self.init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def init_db(self):
        """Initialize database with required tables"""
        with self._connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS research_cache (
                    id INTEGER PRIMARY KEY,
                    topic TEXT NOT NULL,
                    topic_hash TEXT,
                    report TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(research_cache)")
            }
            if "topic_hash" not in columns:
                conn.execute("ALTER TABLE research_cache ADD COLUMN topic_hash TEXT")

            unhashed_rows = conn.execute(
                "SELECT id, topic FROM research_cache WHERE topic_hash IS NULL OR topic_hash = ''"
            ).fetchall()
            conn.executemany(
                "UPDATE research_cache SET topic_hash = ? WHERE id = ?",
                [(self._hash_topic(topic), row_id) for row_id, topic in unhashed_rows],
            )

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_topic_hash
                ON research_cache(topic_hash)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_research_cache_created_at
                ON research_cache(created_at)
            """)
            conn.commit()

    @staticmethod
    def _hash_topic(topic: str) -> str:
        normalized_topic = " ".join(topic.lower().split())
        return hashlib.sha256(normalized_topic.encode("utf-8")).hexdigest()

    def cache_research(self, topic: str, report: str):
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO research_cache (topic, topic_hash, report) VALUES (?, ?, ?)",
                (topic, self._hash_topic(topic), report)
            )
            conn.commit()

    def delete_cached_report(self, topic: str, report: str):
        with self._connection() as conn:
            conn.execute(
                "DELETE FROM research_cache WHERE topic_hash = ? AND report = ?",
                (self._hash_topic(topic), report)
            )
            conn.commit()

    def get_cached_report(self, topic: str) -> Optional[dict]:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT topic, report, created_at
                FROM research_cache
                WHERE topic_hash = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (self._hash_topic(topic),)
            ).fetchone()

        if row is None:
            return None
        return {"topic": row[0], "report": row[1], "date": row[2]}

    def get_recent_research(self, limit: int = 10) -> list:
        with self._connection() as conn:
            result = conn.execute(
                """
                SELECT topic, report, created_at
                FROM research_cache
                WHERE LTRIM(report) NOT LIKE 'Error generating report:%'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,)
            )
            return [{"topic": row[0], "report": row[1], "date": row[2]} for row in result]