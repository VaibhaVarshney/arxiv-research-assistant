"""
Phase 4, Step 2b: does the LLM judge make the digest pick the right papers?

Dev week (the labelled Nov 23-29 set, every candidate judged by hand):
    python scripts/eval_digest_judge.py evals/digest_v1.jsonl --runs 3 --show

Held-out week (run ONCE, after the week is fully ingested):
    python scripts/eval_digest_judge.py --heldout evals/digest_v3_heldout.jsonl --since 20261207 --until 20261213
        1st run: runs the judge once, saves what it would SEND, and stops.
        Then label just those papers:
            python scripts/eval_digest_label.py --eval evals/digest_v2_heldout.jsonl --review <topic>
        2nd run (same command): scores the saved picks against your labels.

Same metrics as eval_digest.py: precision (sent papers that are relevant), coverage
(relevant sent / min(relevant, cap)), control (papers the sourdough topic sends).

SHIP RULE (written 2026-12-05, before the judge has ever run):
  Dev week, 3 runs:
    1. mean precision >= 0.80 and mean coverage >= 0.60,
    2. the control sends 0 papers in every run,
    3. 0 judge failures (an unparseable reply falls back to cosine, so it hides problems).
  Held-out week, 1 run (only the sent papers are labelled, so precision only):
    4. precision >= 0.80 and the control sends 0.
  Ship (DIGEST_JUDGE on) only if 1-4 all hold. The judge prompt was written knowing the
  dev-week failure (RAG methods sent for "RAG evaluation"), which is why a week it has never
  seen has the final say. The prompt is frozen: a change after seeing numbers means a new
  held-out week.

ROUND 1 RESULT (2026-12-07): dev PASS (0.95), held-out Nov 30-Dec 6 FAIL (0.75, 18/24).
  rag-eval 2/6 (new RAG methods sent as "evaluation"), clinical-nlp 4/6 (a video benchmark
  and a Bayesian network: medical, not text), agents-tools 6/6, long-context 6/6.

ROUND 2 (rule written 2026-12-07, before any round-2 run). ONE change: VV decided he wants
  RAG method papers too (a product decision, made as what he wants in his inbox), so topic
  rag-eval is retired and replaced by "rag" (RAG and retrieval). Judge prompt, model, K and
  cap are unchanged. Rules 1-4 as above, with:
    - dev week = evals/digest_v1.jsonl, scored on the CURRENT topics only (retired rows are
      skipped); the new "rag" row is labelled on its full pool by an independent labeller,
    - held-out week = Dec 7-13 (fresh, run once after it is fully ingested, ~Dec 15),
      sent papers labelled by an independent labeller from the abstracts.
  clinical-nlp is NOT changed in this round, so its round-1 errors may repeat; that is the
  honest test of the one change.
"""
import argparse
import json
import time
from pathlib import Path

from arxiv_rag.config import DIGEST_CANDIDATES, DIGEST_JUDGE_K, DIGEST_MAX_PER_TOPIC
from arxiv_rag.digest import candidates, judged_select, load_topics

MIN_PRECISION, MIN_COVERAGE = 0.80, 0.60
CONTROL = {"id": "control-sourdough", "name": "Sourdough baking (control)",
           "query": "Sourdough bread fermentation and baking techniques.", "control": True}

parser = argparse.ArgumentParser()
parser.add_argument("evalset", nargs="?",
                    help="labelled dev set, e.g. evals/digest_v1.jsonl")
parser.add_argument("--runs", type=int, default=3)
parser.add_argument("--show", action="store_true",
                    help="list what each topic sends (Y/-)")
parser.add_argument("--heldout", help="held-out file (created on the 1st run)")
parser.add_argument("--since", type=int, default=20261207)
parser.add_argument("--until", type=int, default=20261213)
args = parser.parse_args()
cap = DIGEST_MAX_PER_TOPIC


def run_once(rows) -> dict:
    """One judge pass over every row. Returns per-topic picks + totals."""
    out, tokens, failures = {}, 0, 0
    for r in rows:
        hits = candidates(r["query"], r["since"],
                          r["until"], DIGEST_CANDIDATES)
        picked = judged_select(r, hits, cap=cap, k=DIGEST_JUDGE_K)
        if picked["selected_by"] != "judge":
            failures += 1
        else:
            tokens += picked["usage"]["input_tokens"] + \
                picked["usage"]["output_tokens"]
        out[r["id"]] = {"sent": picked["papers"], "more": picked["more"],
                        "by": picked["selected_by"]}
    return {"topics": out, "tokens": tokens, "failures": failures}


def score_run(rows, run) -> dict:
    tp = n_sent = slots = 0
    per = {}
    for r in rows:
        if r.get("control"):
            continue
        rel = set(r["relevant"])
        t = run["topics"][r["id"]]
        hit = sum(h["key"] in rel for h in t["sent"])
        tp, n_sent, slots = tp + hit, n_sent + \
            len(t["sent"]), slots + min(len(rel), cap)
        per[r["id"]] = f"{hit}/{len(t['sent'])}" + \
            ("" if t["by"] == "judge" else " (FALLBACK)")
    control = sum(len(run["topics"][r["id"]]["sent"])
                  for r in rows if r.get("control"))
    return {"precision": tp / n_sent if n_sent else None,
            "coverage": tp / slots if slots else None,
            "control": control, "failures": run["failures"], "tokens": run["tokens"],
            "per_topic": per}


def show(rows, run):
    for r in rows:
        rel = set(r.get("relevant", []))
        t = run["topics"][r["id"]]
        print(
            f"\n=== {r['id']} ({t['by']}, sent {len(t['sent'])}, +{t['more']} more)")
        for h in t["sent"]:
            print(f"  {'Y' if h['key'] in rel else '-'} {h['similarity']:.2f} [{h['key']}] "
                  f"{h['metadata']['title'][:85]}")


def save_result(name, payload):
    out = Path("evals/results") / f"{name}_{time.strftime('%Y%m%d_%H%M')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, default=str))
    print(f"\nSaved {out}")


# ------------------------------------------------------------------ held-out week (Step 2c)
if args.heldout:
    path = Path(args.heldout)
    if not path.exists():
        topics = list(load_topics()["topics"].values()) + [CONTROL]
        rows = [{"id": t["id"], "name": t["name"], "query": t["query"],
                 "control": t.get("control", False), "since": args.since, "until": args.until}
                for t in topics]
        run = run_once(rows)
        for r in rows:
            r["judged"] = sorted(h["key"]
                                 for h in run["topics"][r["id"]]["sent"])
            r["relevant"] = []
            r["selected_by"] = run["topics"][r["id"]]["by"]
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                        encoding="utf-8")
        show(rows, run)
        print(
            f"\nSaved the judge's picks to {path} ({run['failures']} judge failures).")
        print("Now label them, one topic at a time (mark the ones that belong):")
        for r in rows:
            if not r["control"]:
                print(
                    f"  python scripts/eval_digest_label.py --eval {path} --review {r['id']}")
        print("Then run this command again to score them.")
        raise SystemExit
    rows = [json.loads(l) for l in path.read_text(
        encoding="utf-8").splitlines() if l.strip()]
    tp = sum(len(set(r["judged"]) & set(r["relevant"]))
             for r in rows if not r["control"])
    n = sum(len(r["judged"]) for r in rows if not r["control"])
    control = sum(len(r["judged"]) for r in rows if r["control"])
    failures = sum(r.get("selected_by") != "judge" for r in rows)
    precision = tp / n if n else None
    for r in rows:
        if not r["control"]:
            print(
                f"  {r['id']:<14} {len(set(r['judged']) & set(r['relevant']))}/{len(r['judged'])}")
    ok = precision is not None and precision >= MIN_PRECISION and control == 0 and failures == 0
    print(f"\nHeld-out {rows[0]['since']}-{rows[0]['until']}: precision "
          f"{precision if precision is None else round(precision, 2)} ({tp}/{n}), control {control}, "
          f"judge failures {failures} -> {'PASS' if ok else 'FAIL'} (rule 4)")
    save_result("digest_judge_heldout", {"precision": precision, "control": control,
                                         "failures": failures, "pass": ok})
    raise SystemExit

# ------------------------------------------------------------------ dev week, N runs
if not args.evalset:
    raise SystemExit(
        "Give the labelled dev set (evals/digest_v1.jsonl) or --heldout FILE")
rows = [json.loads(l) for l in Path(args.evalset).read_text(encoding="utf-8").splitlines()
        if l.strip()]
current = set(load_topics()["topics"])
retired = [r["id"]
           for r in rows if not r.get("control") and r["id"] not in current]
rows = [r for r in rows if r.get("control") or r["id"] in current]
if retired:
    print(
        f"Skipping retired topics (not in app/digest_topics.json): {', '.join(retired)}")
missing = [r["id"] for r in rows if not r.get("control") and not r["judged"]]
missing += sorted(current - {r["id"] for r in rows})
if missing:
    raise SystemExit(f"No labels yet for: {', '.join(missing)}. Label them first "
                     f"(scripts/eval_digest_label.py --dump ...).")
results = []
for i in range(1, args.runs + 1):
    t0 = time.perf_counter()
    run = run_once(rows)
    s = score_run(rows, run)
    results.append(s)
    print(f"run {i}: precision {s['precision']:.2f}  coverage {s['coverage']:.2f}  "
          f"control {s['control']}  failures {s['failures']}  tokens {s['tokens']:,}  "
          f"{time.perf_counter() - t0:.1f} s  | " +
          "  ".join(f"{k} {v}" for k, v in s["per_topic"].items()))
    if args.show and i == 1:
        show(rows, run)
        print()

mean_p = sum(s["precision"] or 0 for s in results) / len(results)
mean_c = sum(s["coverage"] or 0 for s in results) / len(results)
control_ok = all(s["control"] == 0 for s in results)
failures = sum(s["failures"] for s in results)
rules = {"1 precision >= 0.80 and coverage >= 0.60": mean_p >= MIN_PRECISION and mean_c >= MIN_COVERAGE,
         "2 control sends 0 in every run": control_ok,
         "3 zero judge failures": failures == 0}
print(f"\nMean over {len(results)} runs: precision {mean_p:.2f}, coverage {mean_c:.2f}, "
      f"judge failures {failures}")
for name, ok in rules.items():
    print(f"  rule {name}: {'PASS' if ok else 'FAIL'}")
dev_pass = all(rules.values())
print("DEV WEEK:", "PASS -> now the held-out week (rule 4)" if dev_pass else "FAIL -> no ship")
save_result("digest_judge_dev", {"runs": results, "mean_precision": mean_p,
                                 "mean_coverage": mean_c, "rules": rules, "pass": dev_pass})
