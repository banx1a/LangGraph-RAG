import sqlite3

from app import config


def _connect():
    conn = sqlite3.connect(config.PARENT_DB)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS parents (
            parent_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            page INTEGER NOT NULL,
            category TEXT,
            text TEXT NOT NULL
        )
        """
    )
    return conn


def clear_parents():
    with _connect() as conn:
        conn.execute("DELETE FROM parents")


def save_parents(parents):
    with _connect() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO parents
            (parent_id, source, page, category, text)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    p["parent_id"],
                    p["source"],
                    p["page"],
                    p["category"],
                    p["text"],
                )
                for p in parents
            ],
        )


def get_parent(parent_id: str):
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT parent_id, source, page, category, text
            FROM parents
            WHERE parent_id = ?
            """,
            (parent_id,),
        ).fetchone()

    if not row:
        return None

    keys = ["parent_id", "source", "page", "category", "text"]
    return dict(zip(keys, row))