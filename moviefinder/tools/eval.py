import json
import sys
import time
import unicodedata

import httpx

BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://moviefinder-chi.vercel.app").rstrip("/")
PAUSE = 6   # seconds between queries, to stay under the Groq rate limits


def norm(s):
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def main():
    with open("tools/queries.json", encoding="utf-8") as fh:
        qs = json.load(fh)
    ranks = []
    for item in qs:
        want = [norm(e) for e in item["expect"]]
        try:
            r = httpx.get(BASE + "/api/ask", params={"q": item["q"]}, timeout=60)
            data, status = r.json(), r.status_code
        except Exception as e:
            data, status = {}, type(e).__name__
        results = data.get("results", []) if isinstance(data, dict) else []
        titles = [norm(x.get("title")) for x in results]
        rank = next((i + 1 for i, t in enumerate(titles) if any(w in t for w in want)), None)
        ranks.append(rank)
        print("%-4s %s" % ("#%d" % rank if rank else "MISS", item["q"][:90]))
        if not rank:
            it = data.get("interpretation") or {}
            print("       status:", status, "| intent:", it.get("intent"), "| model:", it.get("model"))
            print("       filters:", {k: v for k, v in (it.get("filters") or {}).items() if v})
            print("       candidates:", [c.get("title") for c in it.get("candidates", [])][:6])
            print("       themes:", it.get("themes"))
            print("       notes:", data.get("notes") or data.get("detail") or data.get("error"))
            print("       got:", [x.get("title") for x in results][:5])
        time.sleep(PAUSE)
    n = len(ranks)
    top = lambda k: sum(1 for r in ranks if r and r <= k)
    print("\ntop-1: %d/%d   top-5: %d/%d   top-10: %d/%d" % (top(1), n, top(5), n, top(10), n))


main()
