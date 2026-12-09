import hashlib
import time

from lib import db, llm, tmdb

TTL_LLM = 30 * 24 * 3600


def interpret(q):
    digest = hashlib.sha1(tmdb.norm(q).encode()).hexdigest()

    def load():
        genres = sorted(set(tmdb.meta("movie")["genres"]) | set(tmdb.meta("tv")["genres"]))
        parsed, model = llm.chat_json(llm.build_system(genres), q)
        plan = llm.clean(parsed)
        plan["model"] = model
        return plan

    return tmdb.cached("llm:v2:" + digest, TTL_LLM, load)


def _has_filters(f):
    return any(f.get(k) for k in ("keywords", "genres", "cast", "languages", "countries"))


def ask(q):
    t0 = time.time()
    q = " ".join(q.split())[:300]
    notes = []

    try:
        plan = interpret(q)
    except llm.LLMError as e:
        plan = {"intent": "title", "kind": "movie", "title": q,
                "candidates": [], "filters": {}, "model": None}
        notes.append("AI step unavailable (%s); used a plain title search" % str(e)[:120])

    intent, kind = plan["intent"], plan["kind"]
    results = []
    total_results, total_pages = None, 1

    if intent == "franchise":
        results = tmdb.franchise(plan["title"] or q)
        if not results:
            notes.append("No titles found for that franchise")

    elif intent == "filters":
        f = dict(plan["filters"])
        f["kind"] = kind
        out = tmdb.discover(f)
        results, total_results, total_pages = out["results"], out["total_results"], out["total_pages"]
        notes += out["notes"]

    elif intent == "describe":
        seen = set()
        for c in plan["candidates"]:
            hit = tmdb.verify_candidate(c["title"], c.get("year"), kind)
            if hit and hit["id"] not in seen:
                hit["confidence"] = c.get("confidence")
                results.append(hit)
                seen.add(hit["id"])
        if not results:
            f = dict(plan["filters"])
            f["kind"] = kind
            if _has_filters(f):
                out = tmdb.discover(f)
                results = out["results"]
                total_results, total_pages = out["total_results"], out["total_pages"]
                notes += out["notes"]
                notes.append("No verified title match, showing theme matches instead")
            else:
                notes.append("Could not identify a title from that description")

    else:  # title
        results = tmdb.search_titles(plan["title"] or q)

    return {
        "meta": {
            "intent": intent,
            "kind": kind,
            "total_results": total_results if total_results is not None else len(results),
            "total_pages": total_pages,
            "ms": int((time.time() - t0) * 1000),
        },
        "interpretation": {
            "intent": intent, "kind": kind, "title": plan["title"],
            "filters": plan["filters"], "model": plan.get("model"),
            "candidates": plan["candidates"],
        },
        "notes": notes,
        "results": results,
        "cache_error": db.last_error,
    }
