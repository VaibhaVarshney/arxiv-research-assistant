"""
Phase 4, Step 2: which threshold, and is the reranker worth it for the digest?

    python scripts/eval_digest.py evals/digest_v1.jsonl
    python scripts/eval_digest.py evals/digest_v1.jsonl --show rerank:0.40   # what each topic would send

For every topic it pulls the same 50 candidates the digest would, scores them two ways
(cosine similarity, and Cohere rerank against the topic description), then sweeps the bar.

Metrics, summed over the real topics (micro-averaged):
  precision  = sent papers that are relevant / sent papers
  coverage   = relevant papers sent / min(relevant, cap)
               "Of the slots this topic could fill with relevant papers, how many did it?"
               Plain recall would punish a busy topic (25 relevant papers, cap 6) for the cap.
  recall     = relevant papers above the bar / all relevant (ignores the cap; info only)
  control    = papers the off-topic control would send (must be 0)

SHIP RULE (written 2026-12-02, before any labels or numbers):
  1. Each scorer's operating point = the LOWEST bar where precision >= 0.80 and the
     off-topic control sends 0 papers.
  2. A scorer passes if coverage >= 0.60 at that bar.
  3. Both pass: rerank ships only if its coverage is >= 0.10 higher; otherwise cosine
     (simpler, one fewer API call). One passes: that one. Neither: no ship, rethink.
  The cosine bar ships either way, as the fallback for when the reranker is down.
"""
import argparse
import json
import time
from pathlib import Path

from arxiv_rag.config import DIGEST_CANDIDATES, DIGEST_MAX_PER_TOPIC
from arxiv_rag.digest import candidates, score

GRIDS = {"vector": [round(0.20 + 0.02 * i, 2) for i in range(26)],   # 0.20 .. 0.70
         # 0.05 .. 0.90
         "rerank": [round(0.05 * i, 2) for i in range(1, 19)]}
MIN_PRECISION, MIN_COVERAGE, RERANK_MARGIN = 0.80, 0.60, 0.10

parser = argparse.ArgumentParser()
parser.add_argument("evalset")
parser.add_argument("--cap", type=int, default=DIGEST_MAX_PER_TOPIC)
parser.add_argument(
    "--show", help="scorer:bar, e.g. rerank:0.40 - list what each topic sends")
args = parser.parse_args()

rows = [json.loads(l) for l in Path(args.evalset).read_text(encoding="utf-8").splitlines()
        if l.strip()]
real = [r for r in rows if not r.get("control")]
controls = [r for r in rows if r.get("control")]

# ------------------------------------------------------------------ score once, sweep offline
scored = {}     # (topic id, scorer) -> hits best first
t0 = time.perf_counter()
for r in rows:
    hits = candidates(r["query"], r["since"], r["until"], DIGEST_CANDIDATES)
    scored[r["id"], "vector"] = score(r["query"], hits, use_rerank=False)
    reranked = score(r["query"], hits, use_rerank=True)
    if reranked and reranked[0]["scored_by"] != "rerank":
        raise SystemExit(
            "Reranker failed (see digest_rerank_failed above): results would be cosine.")
    scored[r["id"], "rerank"] = reranked
    unjudged = [h["key"] for h in hits if h["key"] not in set(r["judged"])]
    if unjudged and not r.get("control"):
        print(f"! {r['id']}: {len(unjudged)} candidates were never judged (counted as not "
              f"relevant). Re-run eval_digest_label.py to judge them.")
print(
    f"Scored {len(rows)} topics x 2 scorers in {time.perf_counter() - t0:.1f} s\n")


def at_bar(scorer: str, bar: float) -> dict:
    tp = n_sent = slots = above_rel = n_rel = 0
    per_topic = {}
    for r in real:
        rel = set(r["relevant"])
        above = [h for h in scored[r["id"], scorer] if h["score"] >= bar]
        sent = above[: args.cap]
        hit = sum(h["key"] in rel for h in sent)
        tp, n_sent, slots = tp + hit, n_sent + \
            len(sent), slots + min(len(rel), args.cap)
        above_rel += sum(h["key"] in rel for h in above)
        n_rel += len(rel)
        per_topic[r["id"]] = {"relevant": len(rel), "sent": len(sent), "hits": hit,
                              "more": len(above) - len(sent)}
    ctrl = sum(min(args.cap, sum(h["score"] >= bar for h in scored[c["id"], scorer]))
               for c in controls)
    return {"bar": bar, "precision": tp / n_sent if n_sent else None,
            "coverage": tp / slots if slots else None,
            "recall": above_rel / n_rel if n_rel else None,
            "sent": n_sent, "control": ctrl, "per_topic": per_topic}


def fmt(x):
    return "   -" if x is None else f"{x:.2f}"


results = {}
for scorer, grid in GRIDS.items():
    print(f"--- {scorer}  (top candidate scores: " + ", ".join(
        f"{r['id']} {scored[r['id'], scorer][0]['score']:.2f}" for r in rows
        if scored[r["id"], scorer]) + ")")
    print("   bar  precision  coverage  recall  sent  control")
    sweep = [at_bar(scorer, b) for b in grid]
    for s in sweep:
        print(f"  {s['bar']:.2f}     {fmt(s['precision'])}      {fmt(s['coverage'])}    "
              f"{fmt(s['recall'])}   {s['sent']:>3}   {s['control']:>4}")
    point = next((s for s in sweep if s["precision"] is not None
                  and s["precision"] >= MIN_PRECISION and s["control"] == 0), None)
    passed = bool(point and point["coverage"] >= MIN_COVERAGE)
    results[scorer] = {"point": point, "passed": passed, "sweep": sweep}
    if point:
        print(f"  operating point {point['bar']:.2f}: precision {point['precision']:.2f}, "
              f"coverage {point['coverage']:.2f} -> "
              f"{'PASS' if passed else 'FAIL'}")
        for tid, t in point["per_topic"].items():
            print(f"    {tid:<14} relevant {t['relevant']:>3}  sent {t['sent']}  "
                  f"relevant sent {t['hits']}  +{t['more']} more above the bar")
    else:
        print(
            f"  never reaches precision {MIN_PRECISION:.2f} with control 0 -> FAIL")
    print()

v, rr = results["vector"], results["rerank"]
if v["passed"] and rr["passed"]:
    gain = rr["point"]["coverage"] - v["point"]["coverage"]
    verdict = (f"SHIP rerank (coverage +{gain:.2f} >= {RERANK_MARGIN})" if gain >= RERANK_MARGIN
               else f"SHIP cosine (rerank coverage gain {gain:+.2f} < {RERANK_MARGIN})")
elif rr["passed"] or v["passed"]:
    verdict = f"SHIP {'rerank' if rr['passed'] else 'cosine'} (only one passes)"
else:
    verdict = "NO SHIP: neither scorer passes the rule"
print("VERDICT:", verdict)
for scorer in ("rerank", "vector"):
    if results[scorer]["point"]:
        print(f"  {scorer} bar: {results[scorer]['point']['bar']:.2f}")

if args.show:
    scorer, bar = args.show.split(":")
    for r in real:
        rel = set(r["relevant"])
        above = [h for h in scored[r["id"], scorer]
                 if h["score"] >= float(bar)]
        print(f"\n=== {r['id']} ({len(above)} above {bar})")
        for i, h in enumerate(above[: args.cap], 1):
            print(f"  {'Y' if h['key'] in rel else '-'} {h['score']:.2f} [{h['key']}] "
                  f"{h['metadata']['title'][:85]}")

out = Path("evals/results") / f"digest_{time.strftime('%Y%m%d_%H%M')}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"evalset": args.evalset, "cap": args.cap, "verdict": verdict,
                           "results": results}, indent=1))
print(f"\nSaved {out}")
