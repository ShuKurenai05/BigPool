import json
import sys
import time
import unicodedata

import httpx

BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://moviefinder-chi.vercel.app").rstrip("/")


def norm(s):
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def main():
    with open("tools/queries.json", encoding="utf-8") as fh:
        qs = json.load(fh)
    ranks = []
    for item in qs:
        want = [norm(e) for e in item["expect"]]
        titles = []
        try:
            r = httpx.get(BASE + "/api/ask", params={"q": item["q"]}, timeout=60)
            titles = [norm(x.get("title")) for x in r.json().get("results", [])]
        except Exception as e:
            print("  error:", type(e).__name__)
        rank = next((i + 1 for i, t in enumerate(titles) if any(w in t for w in want)), None)
        ranks.append(rank)
        print("%-4s %s" % ("#%d" % rank if rank else "MISS", item["q"][:90]))
        time.sleep(1.5)
    n = len(ranks)
    top = lambda k: sum(1 for r in ranks if r and r <= k)
    print("\ntop-1: %d/%d   top-5: %d/%d   top-10: %d/%d" % (top(1), n, top(5), n, top(10), n))


main()