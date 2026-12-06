"""
Step 1 of the claim-experience pipeline: download consumer commission judgments
from Indian Kanoon and cache them on disk.

Nothing is fetched twice: search pages and documents are saved under data/kanoon/,
and a document already on disk is never downloaded again (each API call costs money).
Every call is logged in data/kanoon/spend.json and calls stop at the budget in kanoon_client.py.

The raw judgments contain names, addresses and policy numbers. data/ is gitignored;
never commit it or share it.

Usage:
    python fetch_cases.py --pages 1                    # first results page per query (counts + a sample)
    python fetch_cases.py --pages 10 --max-docs 150    # up to 10 pages per query, 150 new docs per insurer
    python fetch_cases.py --insurer "Star Health" ...  # only one insurer
"""

import argparse
import json
import re
from pathlib import Path

from insurers import BY_NAME, INSURERS
from kanoon_client import BudgetExceeded, KanoonError, document, search, spent

DATA_DIR = Path(__file__).parent / "data" / "kanoon"
SEARCH_DIR = DATA_DIR / "search"
DOC_DIR = DATA_DIR / "docs"
RESULTS_PER_PAGE = 10


def queries_for(insurer):
    # "title:" restricts results to judgments with the insurer in the case title, i.e. as a party.
    # It must come LAST in the query: combined with ORR it stops filtering.
    return [
        f'mediclaim doctypes: consumer title: "{insurer.search}"',
        f'"health insurance" doctypes: consumer title: "{insurer.search}"',
    ]


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def cached_search(query, page):
    path = SEARCH_DIR / f"{slug(query)}__p{page}.json"
    if path.exists():
        return json.loads(path.read_text())
    result = search(query, page=page)
    path.write_text(json.dumps(result))
    return result


def total_found(result):
    match = re.search(r"of (\d+)", result.get("found") or "")
    return int(match.group(1)) if match else 0


def candidates_for(insurer, max_pages):
    """Doc ids where this insurer is a party, in search-rank order."""
    pattern = re.compile(insurer.title_re, re.I)
    found, totals = {}, []
    for query in queries_for(insurer):
        first = cached_search(query, 0)
        totals.append(total_found(first))
        pages = min(max_pages, -(-totals[-1] // RESULTS_PER_PAGE))
        for page in range(pages):
            docs = (first if page == 0 else cached_search(query, page)).get("docs", [])
            if not docs:
                break
            for d in docs:
                if pattern.search(re.sub(r"<[^>]+>", "", d.get("title", ""))):
                    found.setdefault(str(d["tid"]), None)
    return list(found), totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=1, help="max search result pages per query")
    parser.add_argument("--max-docs", type=int, default=10_000, help="max NEW documents per insurer this run")
    parser.add_argument("--insurer", help="only this insurer (name as in insurers.py)")
    args = parser.parse_args()

    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    targets = [BY_NAME[args.insurer]] if args.insurer else INSURERS

    try:
        for insurer in targets:
            ids, totals = candidates_for(insurer, args.pages)
            new = 0
            for doc_id in ids:
                path = DOC_DIR / f"{doc_id}.json"
                if path.exists():
                    continue
                if new >= args.max_docs:
                    break
                try:
                    doc = document(doc_id)
                except BudgetExceeded:
                    raise
                except KanoonError as error:
                    print(f"  skipped {doc_id}: {error}")
                    continue
                doc["_insurer"] = insurer.name  # which insurer's search found it
                path.write_text(json.dumps(doc))
                new += 1
            print(f"{insurer.name:22} search totals {totals} | {len(ids)} party cases seen | {new} new downloaded"
                  f" | spent ₹{spent():.2f}")
    except BudgetExceeded as error:
        print(f"STOPPED: {error}")

    print(f"{len(list(DOC_DIR.glob('*.json')))} judgments cached in total, spent ₹{spent():.2f}")


if __name__ == "__main__":
    main()
