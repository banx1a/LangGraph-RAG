import sqlite3
from functools import lru_cache

from langgraph.checkpoint.sqlite import SqliteSaver

from app import config


@lru_cache(maxsize=1)
def get_checkpointer():
    config.CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        str(config.CHECKPOINT_DB),
        check_same_thread=False,
    )
    return SqliteSaver(conn)