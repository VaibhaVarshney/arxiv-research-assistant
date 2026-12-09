"""
Phase 4, Step 3: can the LLM write the digest text without making things up?

    python scripts/eval_digest_write.py evals/digest_v1.jsonl --runs 3 --show

For each current topic it picks this week's papers exactly as the digest would (vector
search + LLM judge), has digest_write.write_topic() write the overview and one-liners, and
counts what the code checks catch BEFORE the safety net swaps anything out:
  invalid citations  - the overview cites, or a line is keyed to, a paper not in the topic
  invented numbers   - a number in the text that is in none of the source abstracts
  too long           - one-liner > 35 words, overview > 60 words
  missing            - a paper with no line, a topic with no overview
  call failures      - the LLM call itself failed
Run 1 is also saved as evals/digest_write_review_v1.jsonl: every overview and one-liner that
would be EMAILED, next to the abstracts it is about, for an independent reviewer.

SHIP RULE (written 2026-12-09, before the writer has ever run):
  Over 3 runs on the dev week (4 topics, ~24 papers, ~72 one-liners + 12 overviews):
    1. 0 invalid citations,
    2. 0 call failures,
    3. writer problems of any other kind (invented numbers, too long, missing) in at most
       2 of the ~84 items: the safety net works, but a writer that needs it often is a
       writer that also gets wrong what the net can't see,
  And on run 1, reviewed by an independent reviewer (not the writer model, not Claude in
  this chat) against the abstracts, every emailed overview and one-liner:
    4. 0 unsupported claims (a claim the paper's abstract does not make).
  Pass all 4 -> DIGEST_WRITE on. Fail any -> the email ships with abstract excerpts and no
  overview (DIGEST_WRITE stays off), and the prompt is not tuned on these same papers.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

from arxiv_rag.config import DIGEST_CANDIDATES
from arxiv_rag.digest import candidates, judged_select, load_topics
from arxiv_rag.digest_write import write_topic

REVIEW_PATH = Path("evals/digest_write_review_v1.jsonl")

parser = argparse.ArgumentParser()
parser.add_argument("evalset")
parser.add_argument("--runs", type=int, default=3)
parser.add_argument("--show", action="store_true",
                    help="print run 1 as the email would read")
parser.add_argument("--no-review-file", action="store_true")
args = parser.parse_args()

current = load_topics()["topics"]
rows = [json.loads(l) for l in Path(args.evalset).read_text(encoding="utf-8").splitlines()
        if l.strip()]
rows = [r for r in rows if not r.get("control") and r["id"] in current]

# Selection once: the judge is deterministic at temperature 0 (3 identical runs in Step 2b),
# and this step measures the writer, not the picks.
picks = {}
for r in rows:
    hits = candidates(r["query"], r["since"], r["until"], DIGEST_CANDIDATES)
    sel = judged_select(r, hits)
    if sel["selected_by"] != "judge":
        raise SystemExit(
            f"Judge failed for {r['id']}: fix that before measuring the writer.")
    picks[r["id"]] = sel["papers"]
print("Picked: " + ", ".join(f"{k} {len(v)}" for k, v in picks.items()))

RULE_KINDS = {"invalid_citation", "call_failed"}
runs = []
for i in range(1, args.runs + 1):
    t0, kinds, tokens, items, outputs = time.perf_counter(), Counter(), 0, 0, {}
    for r in rows:
        out = write_topic(r, picks[r["id"]])
        outputs[r["id"]] = out
        items += len(out["lines"]) + 1
        kinds.update(p["kind"] for p in out["problems"])
        if out["usage"]:
            tokens += out["usage"]["input_tokens"] + \
                out["usage"]["output_tokens"]
    other = sum(n for k, n in kinds.items() if k not in RULE_KINDS)
    runs.append({"kinds": dict(kinds), "other": other, "items": items, "tokens": tokens,
                 "outputs": outputs})
    print(f"run {i}: items {items}  problems {dict(kinds) or 'none'}  tokens {tokens:,}  "
          f"{time.perf_counter() - t0:.1f} s")

first = runs[0]["outputs"]
if args.show:
    for r in rows:
        out = first[r["id"]]
        print(f"\n=== {r['name']}")
        print(f"  {out['overview'] or '(no overview)'}")
        for p in picks[r["id"]]:
            line = out["lines"][p["key"]]
            print(f"  - {p['metadata']['title'][:80]}\n    {line['text']}"
                  + ("" if line["by"] == "llm" else "   [excerpt]"))
        for prob in out["problems"]:
            print(f"  ! {prob}")

if not args.no_review_file:
    with REVIEW_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            out, papers = first[r["id"]], picks[r["id"]]
            src = [{"id": p["key"], "title": p["metadata"]["title"],
                    "abstract": p["metadata"]["abstract"]} for p in papers]
            if out["overview"]:
                f.write(json.dumps({"topic": r["id"], "kind": "overview", "text": out["overview"],
                                    "sources": src}, ensure_ascii=False) + "\n")
            for s in src:
                line = out["lines"][s["id"]]
                f.write(json.dumps({"topic": r["id"], "kind": "line", "id": s["id"],
                                    "by": line["by"], "text": line["text"], "sources": [s]},
                                   ensure_ascii=False) + "\n")
    print(
        f"\nSaved run 1's emailed text for independent review: {REVIEW_PATH}")

total = Counter()
for run in runs:
    total.update(run["kinds"])
other = sum(run["other"] for run in runs)
n_items = sum(run["items"] for run in runs)
rules = {"1 zero invalid citations": total["invalid_citation"] == 0,
         "2 zero call failures": total["call_failed"] == 0,
         f"3 other writer problems <= 2 of {n_items}": other <= 2}
print(f"\nOver {len(runs)} runs: {dict(total) or 'no problems'}")
for name, ok in rules.items():
    print(f"  rule {name}: {'PASS' if ok else 'FAIL'}")
print("  rule 4 zero unsupported claims: PENDING (independent review of "
      f"{REVIEW_PATH})")
auto_pass = all(rules.values())
print("AUTOMATIC CHECKS:", "PASS -> now the independent review (rule 4)" if auto_pass
      else "FAIL -> no ship: the email uses abstract excerpts")

out = Path("evals/results") / \
    f"digest_write_{time.strftime('%Y%m%d_%H%M')}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"rules": rules, "total": dict(total), "runs": runs}, indent=1,
                          default=str))
print(f"Saved {out}")
