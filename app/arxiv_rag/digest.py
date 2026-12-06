"""
Phase 4: weekly email digest on followed topics.

Steps 1-2 build the SELECTION: for each topic, which of this week's papers belong in the email?

    vector search over abstracts, inside a date window  ->  top 50
    Cohere rerank against the topic description          ->  scores 0..1
    keep papers above DIGEST_MIN_RERANK, best first, at most DIGEST_MAX_PER_TOPIC

Why not reuse run_query()? A topic is not a question.
  - No passage nomination: a digest topic is about a paper's MAIN contribution, and the
    abstract is exactly where a paper states that. Nomination exists for details buried
    in the body, which is the opposite case.
  - No decomposition: a topic is one subject, never a comparison.
  - A different threshold: 0.15 answers "could this help answer my question?". A digest
    asks "would I want to read this paper this week?", which is a stricter bar.

Every stage degrades: if the reranker fails, papers are scored by cosine similarity
against a separately calibrated bar (DIGEST_MIN_SIMILARITY).
"""
import json
from pathlib import Path

from .config import (DIGEST_CANDIDATES, DIGEST_MAX_PER_TOPIC, DIGEST_MIN_RERANK,
                     DIGEST_MIN_SIMILARITY, INDEX_NAME, VECTOR_BUCKET, log, s3vectors)
from .embeddings import embed_query
from .rerank import rerank

# app/digest_topics.json: packaged with the Lambda code (CodeUri: app/)
TOPICS_PATH = Path(__file__).resolve().parent.parent / "digest_topics.json"


def load_topics(path: Path = TOPICS_PATH) -> dict:
    """{"topics": {id: topic}, "subscribers": [...]}, topics keyed by id."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"topics": {t["id"]: t for t in data["topics"]},
            "subscribers": data.get("subscribers", [])}


def window_filter(since: int, until: int | None = None) -> dict:
    """S3 Vectors metadata filter for published_date in [since, until] (YYYYMMDD ints)."""
    lower = {"published_date": {"$gte": int(since)}}
    if not until:
        return lower
    return {"$and": [lower, {"published_date": {"$lte": int(until)}}]}


def candidates(query: str, since: int, until: int | None = None,
               k: int = DIGEST_CANDIDATES) -> list[dict]:
    """The k abstracts nearest to the topic, published inside the window.
    Each hit gets 'similarity' (cosine, 1 - distance)."""
    resp = s3vectors.query_vectors(
        vectorBucketName=VECTOR_BUCKET, indexName=INDEX_NAME,
        queryVector={"float32": list(embed_query(query))}, topK=k,
        filter=window_filter(since, until), returnDistance=True, returnMetadata=True)
    return [{**h, "similarity": 1 - h["distance"]} for h in resp["vectors"]]


def score(query: str, hits: list[dict], use_rerank: bool = True) -> list[dict]:
    """Best first. Each hit gets 'score' and 'scored_by' ("rerank" or "vector"),
    so select() knows which bar applies."""
    if use_rerank and hits:
        try:
            ranked = rerank(query, hits, top_n=len(hits))
            return [{**h, "score": h["rerank_score"], "scored_by": "rerank"} for h in ranked]
        except Exception as e:
            log("digest_rerank_failed", error=repr(e))
    ranked = sorted(hits, key=lambda h: h["similarity"], reverse=True)
    return [{**h, "score": h["similarity"], "scored_by": "vector"} for h in ranked]


def passes(hit: dict, min_rerank: float = DIGEST_MIN_RERANK,
           min_similarity: float = DIGEST_MIN_SIMILARITY) -> bool:
    bar = min_rerank if hit["scored_by"] == "rerank" else min_similarity
    return hit["score"] >= bar


def select(scored: list[dict], cap: int = DIGEST_MAX_PER_TOPIC, exclude=(),
           min_rerank: float = DIGEST_MIN_RERANK,
           min_similarity: float = DIGEST_MIN_SIMILARITY) -> dict:
    """Papers for one topic. 'exclude' = IDs already sent in an earlier digest (Step 4).
    Returns {"papers": the best `cap`, "more": how many else passed the bar}."""
    skip = set(exclude)
    above = [h for h in scored
             if h["key"] not in skip and passes(h, min_rerank, min_similarity)]
    return {"papers": above[:cap], "more": max(0, len(above) - cap)}


def topic_papers(topic: dict, since: int, until: int | None = None, exclude=(),
                 use_rerank: bool = True) -> dict:
    """Everything above for one topic. Used by the digest run (Step 4) and digest_preview."""
    scored = score(topic["query"], candidates(
        topic["query"], since, until), use_rerank)
    picked = select(scored, exclude=exclude)
    log("digest_topic", topic=topic["id"], candidates=len(scored), sent=len(picked["papers"]),
        more=picked["more"], scored_by=scored[0]["scored_by"] if scored else None,
        top_score=round(scored[0]["score"], 3) if scored else None)
    return picked
