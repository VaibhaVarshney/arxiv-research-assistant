"""
Where does the right passage rank? Reranks EVERY chunk of one paper against one or more
queries and prints the order. For diagnosing passage misses: is the answer chunk ranked
low (a ranking problem), or does it score fine and get lost somewhere else?

    python scripts/rank_chunks.py 2610.26211 7 "refusal judgment model name"
    python scripts/rank_chunks.py 2610.26211 7 "query one" "query two" --top 10

Arguments: paper id, gold chunk number (marked with <<< in the output), then queries.
Reads from S3 Vectors and calls the reranker once per query. Changes nothing.
"""
import argparse

from arxiv_rag.config import (CHUNK_INDEX_NAME, MAX_PASSAGES_PER_PAPER, MIN_PASSAGE_RELEVANCE,
                              VECTOR_BUCKET, s3vectors)
from arxiv_rag.evidence import passage_text
from arxiv_rag.rerank import rerank

BATCH = 100     # get_vectors takes at most 100 keys per call


def all_chunks(arxiv_id: str) -> list[dict]:
    found, start = [], 0
    while True:
        keys = [f"{arxiv_id}#{i:03d}" for i in range(start, start + BATCH)]
        resp = s3vectors.get_vectors(vectorBucketName=VECTOR_BUCKET, indexName=CHUNK_INDEX_NAME,
                                     keys=keys, returnData=False, returnMetadata=True)
        got = [{"key": v["key"], "metadata": v.get(
            "metadata") or {}} for v in resp.get("vectors", [])]
        found += got
        if len(got) < BATCH:
            return found
        start += BATCH


parser = argparse.ArgumentParser()
parser.add_argument("paper")
parser.add_argument("gold", type=int, help="the chunk that holds the answer")
parser.add_argument("queries", nargs="+")
parser.add_argument("--top", type=int, default=8)
args = parser.parse_args()

chunks = all_chunks(args.paper)
if not chunks:
    raise SystemExit(f"No chunks for {args.paper}.")
print(f"{args.paper}: {len(chunks)} chunks. A paper gets at most {MAX_PASSAGES_PER_PAPER} passages, "
      f"each needs score >= {MIN_PASSAGE_RELEVANCE}.")
gold = next((c for c in chunks if int(
    c["metadata"].get("chunk", -1)) == args.gold), None)
if gold:
    print(f"gold chunk #{args.gold:03d} [{gold['metadata'].get('section', '')}]:\n  "
          f"{gold['metadata'].get('text', '')[:400]!r}")

for q in args.queries:
    ranked = rerank(q, chunks, len(chunks), text_fn=passage_text)
    pos = next((i for i, h in enumerate(ranked, 1) if int(
        h["metadata"].get("chunk", -1)) == args.gold), None)
    print(f"\nquery: {q!r}\n  gold chunk #{args.gold:03d} ranks {pos} of {len(ranked)}"
          + (f" (score {ranked[pos - 1]['rerank_score']:.3f})" if pos else ""))
    for i, h in enumerate(ranked[:args.top], 1):
        m = h["metadata"]
        mark = "  <<< gold" if int(m.get("chunk", -1)) == args.gold else ""
        print(f"  {i:>2}. {h['rerank_score']:.3f}  #{int(m.get('chunk', 0)):03d} "
              f"[{m.get('section', '')[:30]:<30}] {m.get('text', '')[:70]!r}{mark}")
