"""
Phase 4, Step 1: label one past week for the digest eval.

The question for every paper: "Would I want this in my weekly digest under this topic?"
Yes only if the topic is the paper's MAIN subject (or a main part of it). A paper that
merely uses RAG, or mentions agents once, is a no.

Pooling (the Phase 2 lesson): candidates come from vector search AND BM25, so the labels
don't quietly favour the retriever that produced them. The pool is
    vector top 50  (everything the digest could ever pick: it reranks exactly these)
  + BM25 top 30    (relevant papers vector search missed, so recall is honest)
shown in arXiv-ID order, not ranked order, so the list order can't nudge your judgement.

    python scripts/eval_digest_label.py                    # create evals/digest_v1.jsonl, then label
    python scripts/eval_digest_label.py --review rag-eval  # re-check one topic (all judged papers)
    python scripts/eval_digest_label.py --dump evals/digest_pools_v1.jsonl   # pools + abstracts, to label elsewhere

A topic added to app/digest_topics.json later gets a new row automatically (same week).

While labelling: type numbers to toggle them (1 4 7), "a 12" shows paper 12's abstract,
Enter saves the topic and moves on, q quits WITHOUT saving the current topic.
* = currently marked relevant.
Needs a fresh local BM25 index first: python scripts/build_bm25.py
"""
import argparse
import json
import textwrap
from pathlib import Path

from arxiv_rag.bm25 import get_index
from arxiv_rag.config import BM25_KEY, BM25_LOCAL_PATH
from arxiv_rag.digest import candidates, load_topics
from arxiv_rag.retrieval import _fetch

EVAL_PATH = Path("evals/digest_v1.jsonl")
# Sun Nov 23 - Sat Nov 29 2026: closed, fully ingested
WEEK = (20261123, 20261129)
VECTOR_POOL, BM25_POOL = 50, 30
# A topic nothing in cs.CL/cs.AI/cs.IR is about. The digest must send it 0 papers.
CONTROL = {"id": "control-sourdough", "name": "Sourdough baking (control)",
           "query": "Sourdough bread fermentation and baking techniques.", "control": True}

parser = argparse.ArgumentParser()
parser.add_argument("--eval", default=str(EVAL_PATH))
parser.add_argument("--review", help="topic id: show every judged paper again")
parser.add_argument(
    "--dump", help="write unjudged pools (with abstracts) here and stop")
args = parser.parse_args()
path = Path(args.eval)


def init_rows() -> list[dict]:
    topics = list(load_topics()["topics"].values()) + [CONTROL]
    return [{"id": t["id"], "name": t["name"], "query": t["query"],
             "control": t.get("control", False), "since": WEEK[0], "until": WEEK[1],
             "judged": [], "relevant": []} for t in topics]


rows = ([json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if path.exists() else init_rows())


def save():
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


if not path.exists():
    save()
    print(f"Created {path} for {WEEK[0]}-{WEEK[1]} with {len(rows)} topics")
else:
    # A topic added to app/digest_topics.json after this file was made gets its own row,
    # same week as the rest. Rows of retired topics stay, so old results stay explained.
    have = {r["id"] for r in rows}
    since, until = rows[0]["since"], rows[0]["until"]
    added = [t for t in load_topics()["topics"].values()
             if t["id"] not in have]
    for t in added:
        rows.insert(len(rows) - 1 if rows[-1].get("control") else len(rows),
                    {"id": t["id"], "name": t["name"], "query": t["query"], "control": False,
                     "since": since, "until": until, "judged": [], "relevant": []})
        print(f"Added new topic '{t['id']}' to {path} ({since}-{until})")
    if added:
        save()


def bm25_in_window(query: str, since: int, until: int) -> list[str]:
    idx = get_index(None, BM25_KEY, BM25_LOCAL_PATH)
    if idx is None:
        raise SystemExit(
            f"No BM25 index at {BM25_LOCAL_PATH}. Run: python scripts/build_bm25.py")
    date_of = dict(zip(idx.ids, idx.dates))
    hits = [pid for pid, _ in idx.search(query, 2000, since=since)
            if date_of[pid] <= until]
    if not hits and max(idx.dates) < until:
        print(
            f"  ! local BM25 index ends at {max(idx.dates)}: rebuild it (scripts/build_bm25.py)")
    return hits[:BM25_POOL]


def pool_for(row) -> list[dict]:
    vec = [h["key"] for h in candidates(
        row["query"], row["since"], row["until"], VECTOR_POOL)]
    kw = bm25_in_window(row["query"], row["since"], row["until"])
    keys = sorted(set(vec) | set(kw))
    meta = _fetch(keys)
    return [{"key": k, "metadata": meta[k]["metadata"]} for k in keys if k in meta]


def show_abstract(hit):
    m = hit["metadata"]
    print(f"\n  [{hit['key']}] {m['title']}")
    print(textwrap.indent(textwrap.fill(m["abstract"], 100), "    "), "\n")


def label(row, hits) -> bool:
    """Returns False if the user quit."""
    relevant = set(row["relevant"])

    def show_list():
        print(f"\n=== {row['id']}: {row['name']}\n    {row['query']}")
        for i, h in enumerate(hits, 1):
            mark = "*" if h["key"] in relevant else " "
            print(f" {mark}{i:>3}. [{h['key']}] {h['metadata']['title'][:95]}")

    show_list()
    while True:
        answer = input(
            "Toggle numbers | a N = abstract | l = list | Enter = save | q = quit: ")
        answer = answer.strip().lower()
        if answer == "q":
            print(
                f"  quit: {row['id']} NOT saved (it will come up again next run)")
            return False
        if answer == "":
            break
        if answer == "l":
            show_list()
            continue
        if answer.startswith("a "):
            n = answer[2:].strip()
            if n.isdigit() and 1 <= int(n) <= len(hits):
                show_abstract(hits[int(n) - 1])
            continue
        for n in answer.replace(",", " ").split():
            if n.isdigit() and 1 <= int(n) <= len(hits):
                relevant ^= {hits[int(n) - 1]["key"]}
        marked = [str(i) for i, h in enumerate(
            hits, 1) if h["key"] in relevant]
        print(f"  marked: {', '.join(marked) or 'none'}")
    row["judged"] = sorted(set(row["judged"]) | {h["key"] for h in hits})
    row["relevant"] = sorted(relevant)
    save()
    print(
        f"  saved: {len(row['relevant'])} relevant of {len(row['judged'])} judged")
    return True


if args.dump:
    with open(args.dump, "w", encoding="utf-8") as f:
        for row in rows:
            if row["control"]:
                continue
            hits = [h for h in pool_for(
                row) if h["key"] not in set(row["judged"])]
            f.write(json.dumps({"id": row["id"], "name": row["name"], "query": row["query"],
                                "pool": [{"id": h["key"], "title": h["metadata"]["title"],
                                          "abstract": h["metadata"]["abstract"]} for h in hits]},
                               ensure_ascii=False) + "\n")
            print(f"{row['id']}: {len(hits)} to judge")
    raise SystemExit(f"Wrote pools to {args.dump}")

for row in rows:
    if row["control"]:
        continue              # relevant is empty by definition: nothing to judge
    if args.review and row["id"] != args.review:
        continue
    if args.review:
        hits = list(_fetch(row["judged"]).values())
        hits.sort(key=lambda h: h["key"])
    else:
        hits = [h for h in pool_for(row) if h["key"] not in set(row["judged"])]
    if not hits:
        print(
            f"{row['id']}: nothing new to judge ({len(row['relevant'])} relevant)")
        continue
    if not label(row, hits):
        break

print(f"\nDone. Next: python scripts/eval_digest.py {path}")
