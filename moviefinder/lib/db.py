import json
import os
import random
import time

import psycopg2

SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    key        TEXT PRIMARY KEY,
    value      JSONB NOT NULL,
    fetched_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS ratelimit (
    key          TEXT NOT NULL,
    window_start BIGINT NOT NULL,
    n            INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (key, window_start)
);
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


def _prune(cur):
    """Keep the free-tier storage bounded. Called on ~2% of cache writes."""
    cur.execute(
        "DELETE FROM cache WHERE fetched_at < now() - interval '1 day' AND ("
        "key LIKE 'find:%' OR key LIKE 'discover:%' OR key LIKE 'detail:%' "
        "OR key LIKE 'trending:%' OR key LIKE 'title:%')"
    )
    cur.execute("DELETE FROM cache WHERE fetched_at < now() - interval '30 days'")
    cur.execute(
        "DELETE FROM cache WHERE key IN (SELECT key FROM cache ORDER BY fetched_at ASC "
        "LIMIT GREATEST((SELECT count(*) FROM cache) - 4000, 0))"
    )
    cur.execute("DELETE FROM ratelimit WHERE window_start < %s", (int(time.time()) - 172800,))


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
        if random.random() < 0.02:
            _prune(cur)

    try:
        _with_cursor(q)
    except Exception as e:
        last_error = type(e).__name__ + ": " + str(e)[:150]


def hit(key, window_seconds):
    """Count one request in the current time window and return the new count.
    Fails open (returns 0) if the database is unavailable."""
    ws = int(time.time() // window_seconds) * window_seconds

    def q(cur):
        cur.execute(
            "INSERT INTO ratelimit (key, window_start, n) VALUES (%s, %s, 1) "
            "ON CONFLICT (key, window_start) DO UPDATE SET n = ratelimit.n + 1 RETURNING n",
            (key, ws),
        )
        return cur.fetchone()[0]

    try:
        return _with_cursor(q)
    except Exception:
        return 0
