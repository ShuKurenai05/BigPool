import json
import os

import psycopg2

SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    key        TEXT PRIMARY KEY,
    value      JSONB NOT NULL,
    fetched_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""

_conn = None
_schema_ready = False
last_error = None


def _connect():
    global _conn
    if _conn is not None and not _conn.closed:
        return _conn
    _conn = psycopg2.connect(os.environ["DATABASE_URL"], connect_timeout=8)
    _conn.autocommit = True
    return _conn


def _reset():
    global _conn
    try:
        if _conn is not None:
            _conn.close()
    except Exception:
        pass
    _conn = None


def _with_cursor(fn):
    """Run fn(cursor). One retry on a fresh connection (idle ones get dropped)."""
    global _schema_ready
    last = None
    for _ in range(2):
        try:
            conn = _connect()
            with conn.cursor() as cur:
                if not _schema_ready:
                    cur.execute(SCHEMA)
                    _schema_ready = True
                return fn(cur)
        except Exception as e:
            last = e
            _reset()
    raise last


def cache_get(key, max_age_seconds):
    """Always returns a (hit, value) pair. Any DB problem counts as a miss."""
    global last_error

    def q(cur):
        cur.execute(
            "SELECT value FROM cache WHERE key = %s "
            "AND fetched_at > now() - make_interval(secs => %s)",
            (key, float(max_age_seconds)),
        )
        return cur.fetchone()

    try:
        row = _with_cursor(q)
    except Exception as e:
        last_error = type(e).__name__ + ": " + str(e)[:150]
        return False, None

    if row is None:
        return False, None
    return True, row[0]["v"]


def cache_set(key, value):
    """Best effort. Never raises."""
    global last_error

    def q(cur):
        cur.execute(
            "INSERT INTO cache (key, value, fetched_at) VALUES (%s, %s::jsonb, now()) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, fetched_at = now()",
            (key, json.dumps({"v": value})),
        )

    try:
        _with_cursor(q)
    except Exception as e:
        last_error = type(e).__name__ + ": " + str(e)[:150]
