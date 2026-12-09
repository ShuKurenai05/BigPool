import json
import os
import datetime
import httpx

URL = "https://api.groq.com/openai/v1/chat/completions"
# Used only when GROQ_MODEL is not set. Tried in order.
CANDIDATES = ["llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]

INTENTS = ("title", "franchise", "filters", "describe")
SORTS = ("popularity.desc", "vote_average.desc", "date.desc", "date.asc", "revenue.desc")


class LLMError(Exception):
    pass


def _base_system(genres):
    return (
        "You convert a search request about movies or TV shows into ONE JSON object "
        "for a TMDB-backed search tool. Output JSON only, no prose.\n\n"
        "Fields:\n"
        '- "intent": "title" (the user names a specific title), '
        '"franchise" (the user wants every entry of a franchise or series, e.g. "all Pokemon movies"), '
        '"filters" (the user states attributes: genre, year, language, country, rating, actors), '
        '"describe" (the user describes a plot, scene or character to identify a title they cannot name).\n'
        '- "kind": "tv" if the user asks for shows, series or anime series, otherwise "movie".\n'
        '- "title": for title and franchise, only the title or franchise name. Otherwise "".\n'
        '- "candidates": only for describe. Up to 5 objects '
        '{"title": official English title, "year": release year as integer, "confidence": 0 to 1}, '
        "best match first. If the description fits a well-known film or show you recognise, put it first. "
        "Include ONLY real titles you are sure exist; never invent. If you do not recognise it, return [].\n"
        '- "filters": object with optional keys genres, languages, countries, cast (arrays of strings), '
        "year_from, year_to (integers), min_rating (number 0-10), sort, keywords. "
        "Fill only what the user stated or clearly implies. Use English names for languages and countries. "
        "For genres use ONLY these names: " + ", ".join(genres) + ". "
        "sort is one of: " + ", ".join(SORTS) + ". "
        "keywords: REQUIRED for describe. 4 to 6 short English theme words or synonyms "
        '(for example "time loop", "reincarnation").\n\n'
        "Examples:\n"
        'Q: Inception\n'
        'A: {"intent":"title","kind":"movie","title":"Inception","candidates":[],"filters":{}}\n'
        'Q: entire pokemon movies\n'
        'A: {"intent":"franchise","kind":"movie","title":"Pokemon","candidates":[],"filters":{}}\n'
        'Q: korean thrillers after 2015 rated above 7.5 with song kang-ho\n'
        'A: {"intent":"filters","kind":"movie","title":"","candidates":[],"filters":'
        '{"genres":["Thriller"],"languages":["Korean"],"year_from":2015,"min_rating":7.5,"cast":["Song Kang-ho"]}}\n'
        'Q: movie about a man who does not know his whole life is a TV show\n'
        'A: {"intent":"describe","kind":"movie","title":"","candidates":'
        '[{"title":"The Truman Show","year":1998,"confidence":0.95}],'
        '"filters":{"keywords":["reality show","surveillance","fake world","hidden cameras"]}}'
    )

def build_system(genres):
    today = datetime.date.today()
    extra = (
        "\n\nToday's date is %s. Interpret time words relative to it:\n"
        '- "new", "latest", "recent": set year_from to %d and sort to "date.desc".\n'
        '- "old", "classic": set year_to to 1995.\n'
        '- "best", "top", "highest rated": set sort to "vote_average.desc".\n'
        '- "popular", "famous": set sort to "popularity.desc".\n'
        "- A person named with no other attribute is a cast filter (intent filters). "
        "Expand initials and nicknames of people to their full names.\n"
    ) % (today.isoformat(), today.year - 2)
    return _base_system(genres) + extra

def _models():
    m = os.environ.get("GROQ_MODEL", "").strip()
    return [m] if m else CANDIDATES


def chat_json(system, user):
    """Returns (parsed_json, model_used). Raises LLMError."""
    key = os.environ.get("GROQ_API_KEY", "")
    last = "no model tried"
    for model in _models():
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 1200,
            "response_format": {"type": "json_object"},
        }
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        try:
            r = httpx.post(URL, headers={"Authorization": "Bearer " + key}, json=body, timeout=12)
        except httpx.TransportError as e:
            last = type(e).__name__
            continue
        if r.status_code in (400, 404):
            # model unavailable to this account, or a parameter it does not accept
            last = "HTTP %d on %s: %s" % (r.status_code, model, r.text[:120])
            continue
        if r.status_code != 200:
            raise LLMError("Groq HTTP %d" % r.status_code)
        try:
            content = r.json()["choices"][0]["message"]["content"]
            return json.loads(content), model
        except Exception:
            last = "unparseable reply from " + model
    raise LLMError(last)


def _str_list(v, limit=6):
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return []
    return [str(x).strip()[:60] for x in v[:limit] if x and str(x).strip()]


def _num(v, lo, hi, cast):
    try:
        n = cast(v)
    except (TypeError, ValueError):
        return None
    return n if lo <= n <= hi else None


def clean(obj):
    """LLM output is untrusted. Keep only what our own code understands."""
    if not isinstance(obj, dict):
        obj = {}
    intent = obj.get("intent") if obj.get("intent") in INTENTS else "title"
    kind = "tv" if obj.get("kind") == "tv" else "movie"

    cands = []
    for c in (obj.get("candidates") or [])[:5]:
        if isinstance(c, dict) and c.get("title"):
            cands.append({
                "title": str(c["title"]).strip()[:100],
                "year": _num(c.get("year"), 1870, 2100, int),
                "confidence": _num(c.get("confidence"), 0, 1, float),
            })

    fl = obj.get("filters") if isinstance(obj.get("filters"), dict) else {}
    f = {}
    for k in ("genres", "languages", "countries", "cast", "keywords"):
        f[k] = _str_list(fl.get(k))
    f["year_from"] = _num(fl.get("year_from"), 1870, 2100, int)
    f["year_to"] = _num(fl.get("year_to"), 1870, 2100, int)
    f["min_rating"] = _num(fl.get("min_rating"), 0, 10, float)
    f["sort"] = fl.get("sort") if fl.get("sort") in SORTS else None

    return {
        "intent": intent,
        "kind": kind,
        "title": str(obj.get("title") or "").strip()[:100],
        "candidates": cands,
        "filters": f,
    }
