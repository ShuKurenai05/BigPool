import hashlib
import json
import math
import time

from lib import db, llm, tmdb

TTL_LLM = 30 * 24 * 3600
TTL_FIND = 6 * 3600
PLAN_V = "v5"   # bump when the prompt or ranking logic changes


def interpret(q):
    digest = hashlib.sha1(tmdb.norm(q).encode()).hexdigest()

    def load():
        genres = sorted(set(tmdb.meta("movie")["genres"]) | set(tmdb.meta("tv")["genres"]))
        parsed, model = llm.chat_json(llm.build_system(genres), q)
        plan = llm.clean(parsed)
        plan["model"] = model
        return plan

    return tmdb.cached("llm:%s:%s" % (PLAN_V, digest), TTL_LLM, load)


def _hard(f):
    return any(f.get(k) for k in ("genres", "languages", "countries", "cast", "year_from", "year_to")) \
        or f.get("min_rating") is not None


def _passes(item, f):
    """Hard checks for AI-recalled titles (pool results already satisfy the filters)."""
    y = item.get("year")
    if y and str(y).isdigit():
        y = int(y)
        if f.get("year_from") and y < f["year_from"]:
            return False
        if f.get("year_to") and y > f["year_to"]:
            return False
    langs = f.get("languages") or []
    if langs and item.get("lang"):
        code = tmdb.language_map().get(langs[0].strip().lower())
        if code and code != item["lang"]:
            return False
    return True


def _relaxations(f):
    yield "", f
    g = dict(f)
    if g.get("min_rating") is not None or g.get("min_votes"):
        g = dict(g, min_rating=None, min_votes=None)
        yield "Ignored the minimum rating to find enough titles", g
    if g.get("genres"):
        g = dict(g, genres=[])
        yield "Ignored the genre filter to find enough titles", g
    if g.get("year_from") or g.get("year_to"):
        g = dict(g, year_from=None, year_to=None)
        yield "Ignored the year range to find enough titles", g


def _prelim(it):
    tag = 0.15 if "tag" in it["src"] else 0.0
    votes = min(math.log10((it.get("votes") or 0) + 1), 5) / 50.0
    return it["lex"] * 0.6 + (it.get("prior") or 0) * 0.3 + tag + votes


def _rank(plan, query):
    notes = []
    kind = plan["kind"]
    themes = plan["themes"]
    base = dict(plan["filters"])
    base["kind"] = kind
    base["keywords"] = []
    pool = {}

    def add(items, src, prior=None):
        for it in items:
            key = (it.get("kind") or kind, it["id"])
            cur = pool.get(key)
            if cur is None:
                cur = dict(it)
                cur["src"] = []
                cur["prior"] = None
                pool[key] = cur
            if src not in cur["src"]:
                cur["src"].append(src)
            if prior is not None and (cur["prior"] is None or prior > cur["prior"]):
                cur["prior"] = prior

    # 1. titles the AI recalled, verified against TMDB
    for c in plan["candidates"][:6]:
        try:
            hit = tmdb.verify_candidate(c["title"], c.get("year"), kind)
        except tmdb.TMDBError:
            hit = None
        if hit and _passes(hit, base):
            conf = c.get("confidence")
            add([hit], "recall", conf if conf is not None else 0.5)

    # 2. everything matching the hard filters (relaxed step by step if too few)
    used = base
    if _hard(base):
        pages = 8 if base.get("cast") else 5
        last_items, last_note, first_notes = [], "", None
        for note, g in _relaxations(base):
            g = dict(g, sort="vote_count.desc")
            try:
                _k, items, n = tmdb.discover_pool(g, pages)
            except tmdb.TMDBError as e:
                notes.append(str(e))
                break
            if first_notes is None:
                first_notes = n
            last_items, last_note, used = items, note, g
            if len(items) >= 8:
                break
        notes.extend(first_notes or [])
        if last_note:
            notes.append(last_note)
        add(last_items, "filter")

    # 3. titles carrying TMDB keyword tags for the themes
    if themes:
        g = dict(used, keywords=themes[:6], sort="vote_count.desc")
        try:
            _k, items, _n = tmdb.discover_pool(g, 2)
            add(items, "tag")
        except tmdb.TMDBError:
            pass

    # Phase B hook: full-text index results get added here.

    if not pool:
        notes.append("Nothing matched. Try fewer filters or different words.")
        return {"results": [], "notes": notes, "degraded": False}

    # 4. text-overlap score
    for it in pool.values():
        stems = set(tmdb.text_stems((it.get("title") or "") + " " + (it.get("overview") or "")))
        it["lex"], it["hits"] = tmdb.lexical_score(stems, themes)

    top = sorted(pool.values(), key=_prelim, reverse=True)[:18]

    # 5. AI re-rank over the descriptions
    rr, degraded = None, False
    if themes or plan["candidates"]:
        try:
            rr = llm.rerank(query, top)
        except llm.LLMError:
            degraded = True
            notes.append("AI re-ranking unavailable; ordered by text match")

    out = []
    for i, it in enumerate(top, 1):
        if rr is not None:
            s = 0.75 * rr.get(i, 0) / 10.0 + 0.15 * it["lex"] + 0.10 * (it.get("prior") or 0)
        else:
            s = min(_prelim(it), 1.0)
        why = []
        if it["hits"]:
            why.append("matches: " + ", ".join(it["hits"][:4]))
        if rr is not None and i in rr:
            why.append("AI fit %d/10" % round(rr[i]))
        if "recall" in it["src"]:
            why.append("recalled by AI")
        elif "tag" in it["src"]:
            why.append("TMDB tag match")
        out.append({
            "id": it["id"], "title": it["title"], "year": it.get("year"),
            "rating": it.get("rating"), "votes": it.get("votes"),
            "overview": it.get("overview"), "poster": it.get("poster"),
            "kind": it.get("kind") or kind,
            "score": int(round(s * 100)), "why": why,
        })
    out.sort(key=lambda r: r["score"], reverse=True)
    keep = [r for r in out if r["score"] >= 25]
    if len(keep) < 6:
        keep = out[:10]
    return {"results": keep, "notes": notes, "degraded": degraded}


def ranked_cached(plan, query):
    sig = json.dumps({
        "q": query, "k": plan["kind"], "f": plan["filters"], "t": plan["themes"],
        "c": [(c["title"], c.get("year")) for c in plan["candidates"]],
    }, sort_keys=True)
    key = "find:%s:%s" % (PLAN_V, hashlib.sha1(sig.encode()).hexdigest())
    ok, val = db.cache_get(key, TTL_FIND)
    if ok and val:
        return val
    val = _rank(plan, query)
    if not val.get("degraded"):       # never cache a degraded answer
        db.cache_set(key, val)
    return val


def _pack(plan, intent, results, notes, t0, total=None, pages=1):
    return {
        "meta": {
            "intent": intent,
            "kind": plan["kind"],
            "total_results": total if total is not None else len(results),
            "total_pages": pages,
            "ms": int((time.time() - t0) * 1000),
        },
        "interpretation": {
            "intent": intent, "kind": plan["kind"], "title": plan.get("title", ""),
            "filters": plan["filters"], "themes": plan.get("themes", []),
            "candidates": plan.get("candidates", []), "model": plan.get("model"),
        },
        "notes": notes,
        "results": results,
        "cache_error": db.last_error,
    }

def _title_key(s):
    words = tmdb._WORD.findall(tmdb.norm(s))
    if words and words[0] in ("the", "a", "an"):
        words = words[1:]
    return " ".join(words)


def _exact_title_hits(q):
    """If the text is exactly a known title, answer without calling the AI."""
    if len(q.split()) > 8:
        return None
    try:
        results = tmdb.search_titles(q)
    except tmdb.TMDBError:
        return None
    key = _title_key(q)
    if not key:
        return None
    exact = [r for r in results if _title_key(r.get("title")) == key]
    if not exact:
        return None
    return exact + [r for r in results if r not in exact]

_FILLER = {"new", "newest", "latest", "recent", "movie", "movies", "film", "films", "show",
           "shows", "series", "best", "top", "good", "popular"}


def _tidy(plan):
    """Drop 'themes' that only repeat a filter, so attribute searches stay exact and paged."""
    f = plan["filters"]
    known = set()
    for key in ("genres", "languages", "countries", "cast"):
        for v in f.get(key) or []:
            known.update(tmdb._WORD.findall(tmdb.norm(v)))
    keep = []
    for t in plan["themes"]:
        words = tmdb._WORD.findall(tmdb.norm(t))
        if words and all(w in _FILLER or w in known for w in words):
            continue
        keep.append(t)
    plan["themes"] = keep
    if _hard(f) and not keep:
        plan["candidates"] = []   # an attribute search has no title to recall
    return plan

def ask(q):
    t0 = time.time()
    q = " ".join(q.split())[:300]
    notes = []
    hits = _exact_title_hits(q)
    if hits:
        plan = {"intent": "title", "kind": "movie", "title": q, "candidates": [],
                "themes": [], "filters": {"keywords": []}, "model": None}
        return _pack(plan, "title", hits, notes, t0)
    try:
        plan = interpret(q)
        plan = _tidy(dict(plan, themes=list(plan["themes"]), candidates=list(plan["candidates"])))
    except llm.LLMError as e:
        words = [w for w in tmdb._WORD.findall(tmdb.norm(q)) if len(w) > 3 and w not in tmdb._STOP][:8]
        long_q = len(q.split()) >= 4 and bool(words)
        plan = {"intent": "search" if long_q else "title", "kind": "movie", "title": q,
                "candidates": [], "themes": words if long_q else [],
                "filters": {"keywords": []}, "model": None}
        notes.append("AI step unavailable (%s); matched on your words only" % str(e)[:400])

    intent = plan["intent"]

    if intent == "franchise":
        results = tmdb.franchise(plan["title"] or q)
        if not results:
            notes.append("No titles found for that franchise")
        return _pack(plan, "franchise", results, notes, t0)

    if intent == "search":
        f = dict(plan["filters"])
        f["kind"] = plan["kind"]
        if not plan["themes"] and not plan["candidates"]:
            # pure attributes: exact, paged TMDB search
            out = tmdb.discover(f)
            return _pack(plan, "filters", out["results"], notes + out["notes"], t0,
                         out["total_results"], out["total_pages"])
        val = ranked_cached(plan, q)
        return _pack(plan, "search", val["results"], notes + val["notes"], t0)

    results = tmdb.search_titles(plan["title"] or q)
    return _pack(plan, "title", results, notes, t0)


def find(f, themes):
    """Ranked search driven by the filter form (themes typed by the user)."""
    t0 = time.time()
    plan = {"intent": "search", "kind": f["kind"], "title": "", "candidates": [],
            "themes": themes, "filters": f, "model": None}
    q = ", ".join(themes)
    if f.get("cast"):
        q += " ; actors: " + ", ".join(f["cast"])
    val = ranked_cached(plan, q)
    return _pack(plan, "search", val["results"], val["notes"], t0)
