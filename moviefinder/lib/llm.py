import datetime
import json
import os

import httpx

URL = "https://api.groq.com/openai/v1/chat/completions"
# Used only when GROQ_MODEL is not set. Tried in order.
CANDIDATES = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]

INTENTS = ("title", "franchise", "search")
SORTS = ("popularity.desc", "vote_average.desc", "date.desc", "date.asc", "revenue.desc")


class LLMError(Exception):
    pass


def build_system(genres):
    today = datetime.date.today()
    recent = str(today.year - 2)
    return (
        "You convert a search request about movies or TV shows into ONE JSON object for a TMDB-backed "
        "search tool. Output JSON only, no prose.\n"
        "Today's date is " + today.isoformat() + ".\n\n"
        "Fields:\n"
        '- "intent": "title" (the user names one specific title), '
        '"franchise" (every entry of a franchise or series, e.g. "all Pokemon movies"), '
        '"search" (everything else: attributes, actors, plots, scenes, characters, themes).\n'
        '- "kind": "tv" if the user asks for shows, series or anime series, otherwise "movie".\n'
        '- "title": for title and franchise, only the title or franchise name. Otherwise "".\n'
        '- "candidates": for search requests that describe a plot, scene, character or theme: up to 8 real '
        'titles it could be, best first, as {"title": official English title, "year": integer, '
        '"confidence": 0 to 1}. If you recognise the film, put it first with high confidence. Include only '
        "titles you are sure exist; never invent. Use [] for pure attribute requests.\n"
        '- "filters": optional keys genres, languages, countries, cast (arrays of strings), year_from, '
        "year_to (integers), min_rating (0-10), sort. Fill only what the user stated or clearly implies. "
        "Use English names for languages and countries. For genres use ONLY: " + ", ".join(genres) + ". "
        "sort is one of: " + ", ".join(SORTS) + ".\n"
        '- "themes": 4 to 10 short English words or phrases likely to appear in the plot summary of the '
        "title the user wants: key concepts, distinctive nouns and synonyms. Correct spelling mistakes. "
        "Use [] when the request is only attributes (genre, year, language, country, rating, actors). "
        "Never put a language, country, genre, year or person's name in themes; those belong in filters.\n\n"
        "Rules:\n"
        '- "new", "latest", "recent": year_from ' + recent + ' and sort "date.desc".\n'
        '- "old", "classic": year_to 1995.\n'
        '- "best", "top", "highest rated": sort "vote_average.desc".\n'
        "- A person's name alone means a cast filter. Expand initials and nicknames to the full name.\n\n"
        "Examples:\n"
        "Q: Inception\n"
        'A: {"intent":"title","kind":"movie","title":"Inception","candidates":[],"filters":{},"themes":[]}\n'
        "Q: entire pokemon movies\n"
        'A: {"intent":"franchise","kind":"movie","title":"Pokemon","candidates":[],"filters":{},"themes":[]}\n'
        "Q: korean thrillers after 2015 rated above 7.5 with song kang-ho\n"
        'A: {"intent":"search","kind":"movie","title":"","candidates":[],"filters":{"genres":["Thriller"],'
        '"languages":["Korean"],"year_from":2015,"min_rating":7.5,"cast":["Song Kang-ho"]},"themes":[]}\n'
        "Q: new tom hanks movies\n"
        'A: {"intent":"search","kind":"movie","title":"","candidates":[],"filters":{"cast":["Tom Hanks"],'
        '"year_from":' + recent + ',"sort":"date.desc"},"themes":[]}\n'
        "Q: movie about a man who does not know his whole life is a TV show\n"
        'A: {"intent":"search","kind":"movie","title":"","candidates":[{"title":"The Truman Show",'
        '"year":1998,"confidence":0.95}],"filters":{},"themes":["reality show","television",'
        '"surveillance","hidden cameras","fake world"]}\n'
        "Q: anime series about pirates searching for treasure\n"
        'A: {"intent":"search","kind":"tv","title":"","candidates":[{"title":"One Piece","year":1999,'
        '"confidence":0.9}],"filters":{"genres":["Animation"],"languages":["Japanese"]},'
        '"themes":["pirates","treasure","crew","sea","adventure"]}\n'
    )


def _models():
    first = os.environ.get("GROQ_MODEL", "").strip()
    out = [first] if first else []
    for m in CANDIDATES:
        if m not in out:
            out.append(m)
    return out

def _extract_json(text):
    if not isinstance(text, str):
        return None
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1])
    except ValueError:
        return None

def chat_json(system, user, max_tokens=2500):
    """Returns (parsed_json, model_used). Raises LLMError listing every failure."""
    key = os.environ.get("GROQ_API_KEY", "")
    errors = []
    for model in _models():
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        try:
            r = httpx.post(URL, headers={"Authorization": "Bearer " + key}, json=body, timeout=20)
        except httpx.TransportError as e:
            errors.append("%s: %s" % (model, type(e).__name__))
            continue
        if r.status_code != 200:
            msg, failed = r.text, None
            try:
                err = r.json()["error"]
                msg, failed = err.get("message", msg), err.get("failed_generation")
            except Exception:
                pass
            salvaged = _extract_json(failed)
            if salvaged is not None:
                return salvaged, model + " (salvaged)"
            errors.append("%s HTTP %d: %s" % (model, r.status_code, str(msg)[:110]))
            continue
        try:
            content = r.json()["choices"][0]["message"]["content"]
        except Exception:
            errors.append("%s: unreadable reply" % model)
            continue
        parsed = _extract_json(content)
        if parsed is None:
            errors.append("%s: no JSON in reply" % model)
            continue
        return parsed, model
    raise LLMError(" | ".join(errors) or "no model tried")
    
def _str_list(v, limit=6, maxlen=60):
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return []
    return [str(x).strip()[:maxlen] for x in v[:limit] if x and str(x).strip()]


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
    intent = obj.get("intent")
    if intent in ("filters", "describe"):
        intent = "search"
    if intent not in INTENTS:
        intent = "title"
    kind = "tv" if obj.get("kind") == "tv" else "movie"

    cands = []
    for c in (obj.get("candidates") or [])[:8]:
        if isinstance(c, dict) and c.get("title"):
            cands.append({
                "title": str(c["title"]).strip()[:100],
                "year": _num(c.get("year"), 1870, 2100, int),
                "confidence": _num(c.get("confidence"), 0, 1, float),
            })

    fl = obj.get("filters") if isinstance(obj.get("filters"), dict) else {}
    f = {"keywords": []}
    for k in ("genres", "languages", "countries", "cast"):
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
        "themes": _str_list(obj.get("themes"), limit=10, maxlen=40),
    }


def rerank(query, items):
    """Ask the model to score each candidate 0-10 against the search.
    items: dicts with title, year, overview. Returns {1-based index: score}."""
    lines = []
    for i, it in enumerate(items, 1):
        ov = (it.get("overview") or "")[:200].replace("\n", " ")
        lines.append("%d | %s (%s) | %s" % (i, it.get("title"), it.get("year") or "?", ov))
    system = (
        "You judge how well each movie or TV show matches a user's search. Score each 0-10: "
        "10 = clearly the title the user describes, 7-9 = strong match on the main details, "
        "4-6 = partial match, 0-3 = weak or unrelated. Use the title, year and description given, "
        "plus your own knowledge of the title. Output JSON only: "
        '{"scores":[{"id":<number from the list>,"score":<0-10>}]} covering every id.'
    )
    parsed, _model = chat_json(system, "Search: %s\n\nCandidates:\n%s" % (query, "\n".join(lines)),
                               max_tokens=3000)
    out = {}
    scores = parsed.get("scores") if isinstance(parsed, dict) else None
    for s in scores or []:
        if isinstance(s, dict):
            i = _num(s.get("id"), 1, len(items), int)
            sc = _num(s.get("score"), 0, 10, float)
            if i is not None and sc is not None:
                out[i] = sc
    if not out:
        raise LLMError("empty rerank")
    return out
