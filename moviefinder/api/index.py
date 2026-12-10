import traceback
from lib.router import ask as ask_router, find as find_router
from fastapi.responses import JSONResponse, PlainTextResponse
import time
import os
import sys
from urllib.parse import parse_qs, urlencode
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Optional
from fastapi import HTTPException, Query

from lib import db
from lib.tmdb import TMDBError, discover, meta


import httpx
from fastapi import FastAPI

try:  # local dev only; on Vercel the env vars come from project settings
    from dotenv import load_dotenv
    load_dotenv(".env.local")
except ImportError:
    pass

BUILD = "step7"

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

def _split(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


@app.get("/api/discover")
def api_discover(
    kind: str = "movie",
    genres: str = "",
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    languages: str = "",
    countries: str = "",
    min_rating: Optional[float] = None,
    min_votes: Optional[int] = None,
    cast: str = "",
    keywords: str = "",
    sort: str = "popularity.desc",
    page: int = 1,
):
    f = {
        "kind": kind,
        "genres": _split(genres),
        "year_from": year_from,
        "year_to": year_to,
        "languages": _split(languages),
        "countries": _split(countries),
        "min_rating": min_rating,
        "min_votes": min_votes,
        "cast": _split(cast),
        "keywords": _split(keywords),
        "sort": sort,
        "page": page,
    }
    try:
        t0 = time.time()
        out = discover(f)
        out["ms"] = int((time.time() - t0) * 1000)
        return out
    except TMDBError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception:
        return PlainTextResponse(traceback.format_exc(), status_code=500)

@app.get("/api/meta")
def api_meta(kind: str = "movie"):
    try:
        return meta(kind)
    except TMDBError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/api/search")

@app.get("/api/find")
def api_find(
    kind: str = Query("movie", pattern="^(movie|tv)$"),
    genres: str = "",
    year_from: Optional[int] = Query(None, ge=1870, le=2100),
    year_to: Optional[int] = Query(None, ge=1870, le=2100),
    languages: str = "",
    countries: str = "",
    min_rating: Optional[float] = Query(None, ge=0, le=10),
    min_votes: Optional[int] = Query(None, ge=0),
    cast: str = "",
    themes: str = Query("", max_length=300),
):
    th = _split(themes)[:10]
    f = {
        "kind": kind, "genres": _split(genres), "year_from": year_from, "year_to": year_to,
        "languages": _split(languages), "countries": _split(countries),
        "min_rating": min_rating, "min_votes": min_votes, "cast": _split(cast),
        "keywords": [], "sort": None,
    }
    try:
        if not th:
            out = discover(f)
            return {
                "meta": {"kind": out["kind"], "total_results": out["total_results"],
                         "total_pages": 1, "ms": 0},
                "notes": out["notes"], "results": out["results"], "cache_error": None,
            }
        return find_router(f, th)
    except TMDBError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": type(e).__name__, "detail": str(e)[:200]})
def api_search(
    kind: str = Query("movie", pattern="^(movie|tv)$"),
    genres: str = "",
    year_from: Optional[int] = Query(None, ge=1870, le=2100),
    year_to: Optional[int] = Query(None, ge=1870, le=2100),
    languages: str = "",
    countries: str = "",
    min_rating: Optional[float] = Query(None, ge=0, le=10),
    min_votes: Optional[int] = Query(None, ge=0),
    cast: str = "",
    keywords: str = "",
    sort: str = "popularity.desc",
    page: int = Query(1, ge=1, le=500),
):
    f = {
        "kind": kind,
        "genres": _split(genres),
        "year_from": year_from,
        "year_to": year_to,
        "languages": _split(languages),
        "countries": _split(countries),
        "min_rating": min_rating,
        "min_votes": min_votes,
        "cast": _split(cast),
        "keywords": _split(keywords),
        "sort": sort,
        "page": page,
    }
    t0 = time.time()
    try:
        out = discover(f)
    except TMDBError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        # Unexpected bug: return JSON (not a bare 500) so the frontend can show it
        return JSONResponse(
            status_code=500,
            content={"error": type(e).__name__, "detail": str(e)[:200]},
        )
    return {
        "meta": {
            "kind": out["kind"],
            "page": out["page"],
            "total_pages": out["total_pages"],
            "total_results": out["total_results"],
            "sort": sort,
            "ms": int((time.time() - t0) * 1000),
        },
        "notes": out["notes"],
        "results": out["results"],
        "cache_error": db.last_error,
    }

from fastapi import Request


def debug_catch(full_path: str, request: Request):
    return {"saw_path": request.url.path, "full_path": full_path, "build": BUILD}

class RestorePath:
    """On Vercel the rewrite hides the real path; put it back from ?__p=."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].rstrip("/") == "/api/index":
            qs = parse_qs(scope.get("query_string", b"").decode())
            orig = qs.pop("__p", [None])[0]
            if orig is not None:
                scope["path"] = "/api/" + orig
                scope["raw_path"] = scope["path"].encode()
                scope["query_string"] = urlencode(qs, doseq=True).encode()
        await self.inner(scope, receive, send)

@app.get("/api/ask")
def api_ask(q: str = Query(..., min_length=2, max_length=300)):
    try:
        return ask_router(q)
    except TMDBError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": type(e).__name__, "detail": str(e)[:200]},
        )


@app.get("/api/groq-models")
def api_groq_models():
    """Temporary helper: which model ids does this key see?"""
    try:
        r = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": "Bearer " + os.environ.get("GROQ_API_KEY", "")},
            timeout=8,
        )
        return {"status": r.status_code,
                "models": sorted(m["id"] for m in r.json().get("data", []))}
    except Exception as e:
        return {"error": type(e).__name__}
        
app = RestorePath(app)
