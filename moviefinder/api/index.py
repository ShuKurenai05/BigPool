import os

import httpx
from fastapi import FastAPI

try:  # local dev only; on Vercel the env vars come from project settings
    from dotenv import load_dotenv
    load_dotenv(".env.local")
except ImportError:
    pass

BUILD = "health-v3"

app = FastAPI()


def _err(e):
    msg = str(e).strip().splitlines()[0] if str(e).strip() else ""
    return {"error": type(e).__name__, "msg": msg[:200]}


def _check_tmdb():
    try:
        r = httpx.get(
            "https://api.themoviedb.org/3/configuration",
            params={"api_key": os.environ.get("TMDB_API_KEY", "")},
            timeout=8,
        )
        return {"status": r.status_code}
    except Exception as e:
        return _err(e)


def _check_groq():
    try:
        r = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": "Bearer " + os.environ.get("GROQ_API_KEY", "")},
            timeout=8,
        )
        return {"status": r.status_code}
    except Exception as e:
        return _err(e)


def _check_db():
    try:
        import psycopg2
        conn = psycopg2.connect(os.environ.get("DATABASE_URL", ""), connect_timeout=8)
        cur = conn.cursor()
        cur.execute("SELECT 1")
        cur.fetchone()
        conn.close()
        return {"status": "ok"}
    except Exception as e:
        return _err(e)


def _shape(name, expect_prefix=None):
    v = os.environ.get(name, "")
    return {
        "len": len(v),
        "has_angle": "<" in v or ">" in v,
        "has_quote": '"' in v or "'" in v,
        "has_space": " " in v,
        "prefix_ok": v.startswith(expect_prefix) if expect_prefix else None,
    }


@app.get("/api/health")
def health(deep: bool = False):
    out = {
        "ok": True,
        "build": BUILD,
        "env_present": {
            k: bool(os.environ.get(k))
            for k in ("TMDB_API_KEY", "DATABASE_URL", "GROQ_API_KEY")
        },
        "shape": {
            "TMDB_API_KEY": _shape("TMDB_API_KEY"),
            "GROQ_API_KEY": _shape("GROQ_API_KEY", "gsk_"),
            "DATABASE_URL": _shape("DATABASE_URL", "postgresql://"),
        },
    }
    if deep:
        out["tmdb"] = _check_tmdb()
        out["groq"] = _check_groq()
        out["db"] = _check_db()
    return out