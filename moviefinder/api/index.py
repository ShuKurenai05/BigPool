from lib import db
import traceback
from lib.router import ask as ask_router, find as find_router
from fastapi.responses import JSONResponse, PlainTextResponse
import time
import os
import sys
from urllib.parse import parse_qs, urlencode
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Optional
from fastapi import FastAPI, HTTPException, Query, Request

from lib import db
from lib.tmdb import TMDBError, discover, meta, title_details, trending


import httpx

try:  # local dev only; on Vercel the env vars come from project settings
    from dotenv import load_dotenv
    load_dotenv(".env.local")
except ImportError:
    pass

BUILD = "step8"

app = FastAPI()

@app.get("/api/health")
def health():
    return {"ok": True, "build": BUILD}

def _split(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


@app.get("/api/meta")
def api_meta(kind: str = "movie"):
    try:
        return meta(kind)
    except TMDBError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/api/search")
def api_search(
    request: Request,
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
    _limit(request, "search", 60, 1500)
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

@app.get("/api/find")
def api_find(
    request: Request,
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
    _limit(request, "find", 12, 150)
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
def api_ask(request: Request, q: str = Query(..., min_length=2, max_length=300)):
    _limit(request, "ask", 12, 150)
    try:
        return ask_router(q)
    except TMDBError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": type(e).__name__, "detail": str(e)[:200]},
        )

def _client_ip(request: Request):
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _limit(request: Request, bucket, per_minute, per_day):
    ip = _client_ip(request)
    if (db.hit("%s:%s:m" % (bucket, ip), 60) > per_minute
            or db.hit("%s:%s:d" % (bucket, ip), 86400) > per_day):
        raise HTTPException(status_code=429, detail="Too many searches. Please wait a minute and try again.")


@app.get("/api/trending")
def api_trending(request: Request):
    region = (request.headers.get("x-vercel-ip-country") or "IN").upper()[:2]
    try:
        return {"region": region, "items": trending()}
    except TMDBError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/api/title")
def api_title(
    request: Request,
    kind: str = Query("movie", pattern="^(movie|tv)$"),
    id: int = Query(..., ge=1),
    region: str = Query("IN", min_length=2, max_length=2),
):
    _limit(request, "title", 60, 1500)
    try:
        return title_details(kind, id, region)
    except TMDBError as e:
        raise HTTPException(status_code=502, detail=str(e))
        
app = RestorePath(app)
