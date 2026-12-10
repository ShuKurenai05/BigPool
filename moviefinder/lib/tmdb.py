import re
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import time
from lib import db
import httpx
import unicodedata


BASE = "https://api.themoviedb.org/3"
IMG = "https://image.tmdb.org/t/p/w342"


class TMDBError(Exception):
    pass


_client = None


def _get_client():
    global _client
    if _client is None:
        _client = httpx.Client(timeout=10)
    return _client


def _reset_client():
    global _client
    try:
        if _client is not None:
            _client.close()
    except Exception:
        pass
    _client = None


def tmdb_get(path, params=None, retries=3):
    p = dict(params or {})
    p["api_key"] = os.environ.get("TMDB_API_KEY", "")
    last = "unknown"
    for attempt in range(retries):
        try:
            r = _get_client().get(BASE + path, params=p)
        except httpx.TransportError as e:
            last = type(e).__name__
            _reset_client()  # a dead connection must not be reused
            time.sleep(0.4 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            last = "HTTP %d" % r.status_code
            time.sleep(0.5 * (attempt + 1))
            continue
        if r.status_code != 200:
            raise TMDBError("TMDB returned %d for %s" % (r.status_code, path))
        return r.json()
    raise TMDBError("TMDB unreachable after %d tries (%s)" % (retries, last))


TTL_REF = 30 * 24 * 3600       # genre / country / language lists
TTL_NAME = 7 * 24 * 3600       # person and keyword lookups
TTL_DISCOVER = 6 * 3600        # discover results

_mem = {}


def cached(key, ttl, loader, persist=True):
    now = time.time()
    hit = _mem.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    ok, val = False, None
    if persist:
        try:
            ok, val = db.cache_get(key, ttl)
        except Exception:
            ok, val = False, None
    if not ok:
        val = loader()
        if persist:
            db.cache_set(key, val)
    if len(_mem) > 300:
        _mem.clear()
    _mem[key] = (now, val)
    return val


def genre_map(kind):
    def load():
        data = tmdb_get("/genre/%s/list" % kind)
        return {g["name"].lower(): g["id"] for g in data["genres"]}
    return cached("genres:" + kind, TTL_REF, load)


def country_map():
    def load():
        m = {}
        for c in tmdb_get("/configuration/countries"):
            code = c["iso_3166_1"]
            m[code.lower()] = code
            m[c["english_name"].lower()] = code
        return m
    return cached("countries", TTL_REF, load)


def language_map():
    def load():
        m = {}
        for l in tmdb_get("/configuration/languages"):
            code = l["iso_639_1"]
            m[code.lower()] = code
            m[l["english_name"].lower()] = code
            if l.get("name"):
                m[l["name"].lower()] = code
        return m
    return cached("languages", TTL_REF, load)


def find_person(name):
    def load():
        data = tmdb_get("/search/person", {"query": name})
        res = data.get("results") or []
        return res[0]["id"] if res else None
    return cached("person:" + name.strip().lower(), TTL_NAME, load)


def find_keywords(text, limit=3):
    def load():
        data = tmdb_get("/search/keyword", {"query": text})
        return [{"id": k["id"], "name": k["name"]} for k in (data.get("results") or [])[:limit]]
    return cached("keywords:" + text.strip().lower(), TTL_NAME, load)


SORTS = {
    "popularity.desc", "popularity.asc",
    "vote_average.desc", "vote_average.asc",
    "vote_count.desc", "date.desc", "date.asc", "revenue.desc",
}


def build_discover(f):
    """Turn our internal filter dict into TMDB params.
    Returns (params, notes). Notes list anything we could not apply."""
    notes = []
    kind = f.get("kind") if f.get("kind") in ("movie", "tv") else "movie"
    date_field = "primary_release_date" if kind == "movie" else "first_air_date"

    try:
        page = int(f.get("page", 1))
    except (TypeError, ValueError):
        page = 1
    p = {"page": max(1, min(page, 500)), "include_adult": "false"}

    # sort
    sort = f.get("sort") or "popularity.desc"
    if sort not in SORTS:
        notes.append("unknown sort '%s', using popularity" % sort)
        sort = "popularity.desc"
    if sort.startswith("revenue") and kind == "tv":
        notes.append("revenue sort is movies only, using popularity")
        sort = "popularity.desc"
    if sort.startswith("date."):
        sort = date_field + sort[4:]
    p["sort_by"] = sort

    # genres: AND (every genre must match)
    ids = []
    gm = genre_map(kind)
    for g in f.get("genres") or []:
        gid = gm.get(g.strip().lower())
        if gid:
            ids.append(str(gid))
        else:
            notes.append("genre not found: %s" % g)
    if ids:
        p["with_genres"] = ",".join(ids)

    # years
    if f.get("year_from"):
        p[date_field + ".gte"] = "%d-01-01" % int(f["year_from"])
    if f.get("year_to"):
        p[date_field + ".lte"] = "%d-12-31" % int(f["year_to"])

    # rating is always paired with a minimum vote count
    if f.get("min_rating") is not None:
        p["vote_average.gte"] = f["min_rating"]
        if f.get("min_votes"):
            floor = int(f["min_votes"])
        else:
            floor = 100 if sort.startswith("vote_average") else 25
            notes.append(
                "Counting only titles with at least %d votes (set Min votes to change)" % floor
            )
        p["vote_count.gte"] = floor
    elif f.get("min_votes"):
        p["vote_count.gte"] = f["min_votes"]

    # language / country: TMDB takes a single value for each
    for key, mapper, param in (
        ("languages", language_map, "with_original_language"),
        ("countries", country_map, "with_origin_country"),
    ):
        vals = f.get(key) or []
        if vals:
            code = mapper().get(vals[0].strip().lower())
            if code:
                p[param] = code
            else:
                notes.append("%s not found: %s" % (key[:-1], vals[0]))
            if len(vals) > 1:
                notes.append("only the first %s was used" % key[:-1])

    # cast: AND (all people must appear). Movies only for now.
    cast = f.get("cast") or []
    if cast and kind == "tv":
        notes.append("cast filter for TV is not supported yet")
    elif cast:
        pids = []
        for name in cast:
            pid = find_person(name)
            if pid:
                pids.append(str(pid))
            else:
                notes.append("person not found: %s" % name)
        if pids:
            p["with_cast"] = ",".join(pids)

    # keywords: OR across the top few TMDB matches per term
    kids = []
    for k in f.get("keywords") or []:
        found = find_keywords(k)
        if found:
            kids.extend(str(x["id"]) for x in found)
            notes.append("'%s' matched TMDB keywords: %s" % (k, ", ".join(x["name"] for x in found)))
        else:
            notes.append("keyword not found: %s" % k)
    if kids:
        p["with_keywords"] = "|".join(dict.fromkeys(kids))

    return kind, p, notes


def _slim(item):
    date = item.get("release_date") or item.get("first_air_date") or ""
    poster = item.get("poster_path")
    return {
        "id": item.get("id"),
        "title": item.get("title") or item.get("name"),
        "year": date[:4] or None,
        "rating": item.get("vote_average"),
        "votes": item.get("vote_count"),
        "overview": item.get("overview"),
        "poster": (IMG + poster) if poster else None,
        "lang": item.get("original_language"),
        "genre_ids": item.get("genre_ids"),
    }


def discover(f):
    kind, params, notes = build_discover(f)
    digest = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()
    data = cached(
        "discover:%s:%s" % (kind, digest),
        TTL_DISCOVER,
        lambda: tmdb_get("/discover/" + kind, params),
    )
    return {
        "kind": kind,
        "page": data.get("page"),
        "total_pages": min(data.get("total_pages") or 0, 500),
        "total_results": data.get("total_results"),
        "notes": notes,
        "results": [_slim(x) for x in data.get("results") or []],
        "cache_error": db.last_error,
    }

def meta(kind):
    kind = kind if kind in ("movie", "tv") else "movie"

    def load_genres():
        data = tmdb_get("/genre/%s/list" % kind)
        return sorted(g["name"] for g in data["genres"])

    def load_countries():
        items = tmdb_get("/configuration/countries")
        return sorted(
            [{"code": c["iso_3166_1"], "name": c["english_name"]} for c in items],
            key=lambda x: x["name"],
        )

    def load_languages():
        items = tmdb_get("/configuration/languages")
        return sorted(
            [{"code": l["iso_639_1"], "name": l["english_name"]}
             for l in items if l.get("english_name") and l["english_name"] != "No Language"],
            key=lambda x: x["name"],
        )

    return {
        "genres": cached("genrelist:" + kind, TTL_REF, load_genres),
        "countries": cached("countrylist", TTL_REF, load_countries),
        "languages": cached("languagelist", TTL_REF, load_languages),
        "sorts": sorted(SORTS),
    }

def norm(s):
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


def _with_kind(item, kind=None):
    d = _slim(item)
    d["kind"] = kind or item.get("media_type")
    return d


def search_titles(query):
    def load():
        data = tmdb_get("/search/multi", {"query": query, "include_adult": "false"})
        return [
            _with_kind(x) for x in data.get("results") or []
            if x.get("media_type") in ("movie", "tv")
        ]
    return cached("title:" + norm(query), TTL_DISCOVER, load)


def verify_candidate(title, year, kind):
    """Return the TMDB entry only if title and year really match. Else None."""
    def load():
        path = "/search/movie" if kind == "movie" else "/search/tv"
        data = tmdb_get(path, {"query": title, "include_adult": "false"})
        want = norm(title)
        for x in (data.get("results") or [])[:5]:
            names = (x.get("title"), x.get("name"), x.get("original_title"), x.get("original_name"))
            if want not in [norm(n) for n in names if n]:
                continue
            d = (x.get("release_date") or x.get("first_air_date") or "")[:4]
            if year and d.isdigit() and abs(int(d) - int(year)) > 1:
                continue
            return _with_kind(x, kind)
        return None
    return cached("verify:%s:%s:%s" % (kind, norm(title), year), TTL_NAME, load)


def franchise(name):
    key = norm(name)

    def load():
        found = {}
        cols = tmdb_get("/search/collection", {"query": name}).get("results") or []
        for c in cols[:3]:
            if key and key.split()[0] not in norm(c.get("name")):
                continue
            det = tmdb_get("/collection/%d" % c["id"])
            for p in det.get("parts") or []:
                found[p["id"]] = _with_kind(p, "movie")
        for page in (1, 2):
            data = tmdb_get("/search/movie", {"query": name, "page": page, "include_adult": "false"})
            for x in data.get("results") or []:
                if key and (key in norm(x.get("title")) or key in norm(x.get("original_title"))):
                    found.setdefault(x["id"], _with_kind(x, "movie"))
        items = list(found.values())
        items.sort(key=lambda r: r["year"] or "9999")
        return items

    return cached("franchise:" + key, TTL_NAME, load)

def discover_pool(f, pages=5):
    """Fetch several discover pages in parallel and cache the combined list."""
    kind, params, notes = build_discover(f)
    base = {k: v for k, v in params.items() if k != "page"}
    digest = hashlib.sha1(json.dumps(base, sort_keys=True).encode()).hexdigest()
    _get_client()   # create the shared client before threads start

    def load():
        def one(pg):
            p = dict(base)
            p["page"] = pg
            try:
                return tmdb_get("/discover/" + kind, p).get("results") or []
            except TMDBError:
                return None

        with ThreadPoolExecutor(max_workers=5) as ex:
            lists = list(ex.map(one, range(1, pages + 1)))
        if all(x is None for x in lists):
            raise TMDBError("TMDB discover failed")   # raising means: do not cache
        return [_slim(x) for lst in lists if lst for x in lst]

    items = cached("pool:%s:%d:%s" % (kind, pages, digest), TTL_DISCOVER, load, persist=False)
    return kind, [dict(x, kind=kind) for x in items], notes


_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "and", "for", "with", "that", "who", "his", "her", "into", "from", "are",
         "was", "has", "have", "this", "their", "them", "when", "but", "not", "all", "one"}


def _stem(w):
    if len(w) > 6:
        return w[:6]
    if len(w) > 3 and w.endswith("s"):
        return w[:-1]
    return w


def text_stems(text):
    t = norm(text).replace("'", "").replace("\u2019", "")
    return [_stem(w) for w in _WORD.findall(t) if w not in _STOP and len(w) > 1]


def lexical_score(doc_stems, terms):
    """0..1, with diminishing returns for each extra matching theme term."""
    hits = []
    for t in terms:
        ts = text_stems(t)
        if ts and all(s in doc_stems for s in ts):
            hits.append(t)
    return ((1.0 - 0.5 ** len(hits)) if hits else 0.0), hits

LOGO = "https://image.tmdb.org/t/p/w92"
BACKDROP = "https://image.tmdb.org/t/p/w1280"
PROFILE = "https://image.tmdb.org/t/p/w185"
TTL_DETAIL = 12 * 3600


def _prio(p):
    v = p.get("display_priority")
    return v if v is not None else 99


def _provider_list(items):
    return [
        {"name": p.get("provider_name"),
         "logo": (LOGO + p["logo_path"]) if p.get("logo_path") else None}
        for p in sorted(items or [], key=_prio)
    ]


def _providers(block, region):
    results = (block or {}).get("results") or {}
    r = results.get(region) or {}
    others = sorted(
        k for k, v in results.items()
        if k != region and (v.get("flatrate") or v.get("free") or v.get("ads"))
    )
    return {
        "region": region,
        "link": r.get("link"),
        "stream": _provider_list(r.get("flatrate")),
        "free": _provider_list((r.get("free") or []) + (r.get("ads") or [])),
        "rent": _provider_list(r.get("rent")),
        "buy": _provider_list(r.get("buy")),
        "other_regions": others[:40],
    }


def title_details(kind, tid, region):
    kind = kind if kind in ("movie", "tv") else "movie"
    region = (region or "IN").upper()[:2]

    def load():
        d = tmdb_get("/%s/%d" % (kind, tid), {
            "append_to_response": "credits,videos,watch/providers",
            "include_video_language": "en,hi,ta,te,ml,kn,null",
        })
        wp = d.get("watch/providers")
        if wp is None:
            try:
                wp = tmdb_get("/%s/%d/watch/providers" % (kind, tid))
            except TMDBError:
                wp = {}
        date = d.get("release_date") or d.get("first_air_date") or ""
        vids = [v for v in (d.get("videos") or {}).get("results", []) if v.get("site") == "YouTube"]
        vids.sort(key=lambda v: (v.get("type") != "Trailer", not v.get("official")))
        cast = [
            {"name": c.get("name"), "character": c.get("character"),
             "photo": (PROFILE + c["profile_path"]) if c.get("profile_path") else None}
            for c in ((d.get("credits") or {}).get("cast") or [])[:10]
        ]
        runtime = d.get("runtime") or ((d.get("episode_run_time") or [None])[0])
        return {
            "id": d.get("id"), "kind": kind,
            "title": d.get("title") or d.get("name"),
            "tagline": d.get("tagline") or "",
            "overview": d.get("overview") or "",
            "year": date[:4] or None,
            "runtime": runtime,
            "seasons": d.get("number_of_seasons"),
            "genres": [g.get("name") for g in d.get("genres") or []],
            "rating": d.get("vote_average"), "votes": d.get("vote_count"),
            "poster": (IMG + d["poster_path"]) if d.get("poster_path") else None,
            "backdrop": (BACKDROP + d["backdrop_path"]) if d.get("backdrop_path") else None,
            "trailer": {"key": vids[0]["key"], "name": vids[0].get("name")} if vids else None,
            "cast": cast,
            "providers": _providers(wp, region),
        }

    return cached("detail:v1:%s:%d:%s" % (kind, tid, region), TTL_DETAIL, load)


def trending():
    def load():
        out = []
        for x in tmdb_get("/trending/all/week").get("results") or []:
            if x.get("media_type") in ("movie", "tv") and x.get("poster_path"):
                out.append({
                    "id": x["id"], "kind": x["media_type"],
                    "title": x.get("title") or x.get("name"),
                    "poster": IMG + x["poster_path"],
                })
        return out[:20]
    return cached("trending:v1", 6 * 3600, load)
