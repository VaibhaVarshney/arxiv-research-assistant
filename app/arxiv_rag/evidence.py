"""
Phase 2, Step 4c: two-level retrieval.

    Level 1 (papers):    abstracts + reranker pick the top papers        (Steps 1-3, unchanged)
    Level 2 (passages):  search the full-text chunks of ONLY those papers,
                         rerank the passages, keep the best few per paper

Why two levels instead of searching all ~170k chunks directly?
  - Ranking stays on abstracts, which the eval shows work well (hit@1 0.95 on specific
    questions). Chunks from 3,700 papers would bring back the score-bunching problem,
    because many papers have near-identical "we evaluate on..." paragraphs.
  - A filter on arxiv_id makes level 2 a small, precise search: 5 papers x ~45 chunks.
  - The LLM gets the abstract (the paper's own summary) PLUS the passages with the
    specifics: numbers from result tables, method details, limitations.

Papers without full text (no HTML, or not processed yet) simply keep abstract-only evidence.

Phase 3, Step 4b (USE_PER_PAPER_CHUNKS): one vector search per source paper instead of one
shared search. With a shared search, the top-k slots go to whichever chunks are most similar
to the question across ALL sources, so when two sources cover the same topic, one can take
nearly every slot and the other's answer chunk never reaches the reranker. Per-paper searches
give every source the same number of candidates; they run in parallel, so the wait is about
one search. The total budget is the SAME as the shared pool (pool_size), split evenly: 2 papers
get 20 each (not 16: a flat 16 shrank the most common 2-source case from 40 to 32 and lost
b08's answer chunk), 5 papers get 16 each.
"""
import time
from concurrent.futures import ThreadPoolExecutor

from .config import (CHUNK_CANDIDATES, CHUNK_INDEX_NAME, CHUNKS_PER_SOURCE, MAX_PASSAGES,
                     MAX_PASSAGES_PER_PAPER, MIN_PASSAGE_RELEVANCE, USE_PER_PAPER_CHUNKS,
                     VECTOR_BUCKET, log, s3vectors)
from .embeddings import embed_query
from .rerank import rerank


def passage_text(hit: dict) -> str:
    """What the reranker reads for a chunk: where it sits in the paper, then the passage."""
    m = hit["metadata"]
    return f"{m.get('title', '')} > {m.get('section', '')}\n\n{m.get('text', '')}"


def pool_size(n_sources: int) -> int:
    """Chunk candidates for n source papers: 1-2 papers keep 40, 5 papers get 80, never over 100."""
    return min(100, max(CHUNK_CANDIDATES, CHUNKS_PER_SOURCE * n_sources))


def _query_chunks(vector: list[float], flt: dict, k: int) -> list[dict]:
    return s3vectors.query_vectors(
        vectorBucketName=VECTOR_BUCKET, indexName=CHUNK_INDEX_NAME,
        queryVector={"float32": vector}, topK=k, filter=flt,
        returnDistance=True, returnMetadata=True,
    )["vectors"]


def per_paper_k(n_sources: int) -> int:
    """The shared pool's budget split evenly, rounded up: 2 -> 20, 3 -> 16, 5 -> 16."""
    return -(-pool_size(n_sources) // n_sources)


def per_paper_search(question: str, paper_ids: list[str], k: int | None = None) -> list[dict]:
    """Step 4b: top k chunks of EACH paper, all searches in parallel, one embedding.
    A paper whose search fails just contributes nothing (logged), the others still count."""
    vector = list(embed_query(question))
    k = k or per_paper_k(len(paper_ids))

    def one(pid: str) -> list[dict]:
        try:
            return _query_chunks(vector, {"arxiv_id": {"$eq": pid}}, k)
        except Exception as e:
            log("paper_chunk_search_failed", paper=pid, error=repr(e))
            return []

    with ThreadPoolExecutor(max_workers=len(paper_ids)) as pool:
        return [h for hits in pool.map(one, paper_ids) for h in hits]


def chunk_search(question: str, paper_ids: list[str], k: int | None = None) -> list[dict]:
    if not paper_ids:
        return []
    if USE_PER_PAPER_CHUNKS and len(paper_ids) > 1:
        return per_paper_search(question, paper_ids)
    k = k or pool_size(len(paper_ids))
    return s3vectors.query_vectors(
        vectorBucketName=VECTOR_BUCKET, indexName=CHUNK_INDEX_NAME,
        queryVector={"float32": list(embed_query(question))}, topK=k,
        filter={"arxiv_id": {"$in": paper_ids}},
        returnDistance=True, returnMetadata=True,
    )["vectors"]


def select_passages(ranked: list[dict], max_total: int = MAX_PASSAGES,
                    per_paper: int = MAX_PASSAGES_PER_PAPER, min_score: float = MIN_PASSAGE_RELEVANCE) -> dict:
    """Best-first, with a per-paper cap. Returns {arxiv_id: [passage, ...]} in reading order."""
    picked: dict[str, list[dict]] = {}
    total = 0
    for h in ranked:
        score = h.get("rerank_score", 1 - h.get("distance", 1))
        if total >= max_total or score < min_score:
            break
        pid = h["metadata"]["arxiv_id"]
        if len(picked.get(pid, [])) >= per_paper:
            continue
        m = h["metadata"]
        picked.setdefault(pid, []).append({"chunk": int(m.get("chunk", 0)), "section": m.get("section", ""),
                                           "text": m.get("text", ""), "score": round(score, 3)})
        total += 1
    for passages in picked.values():
        # read them in the paper's own order
        passages.sort(key=lambda p: p["chunk"])
    return picked


def gather_evidence(question: str, sources: list[dict], extra: list[dict] | None = None,
                    max_total: int = MAX_PASSAGES) -> dict:
    """Returns {"passages": {arxiv_id: [...]}, "timings_ms": {...}, "chunk_hits": n}.

    extra: chunk hits already found for these papers (Phase 3 nomination). Merged in by key,
    so a passage that nominated its paper always competes for a slot.
    """
    t0 = time.perf_counter()
    hits = chunk_search(question, [s["key"] for s in sources])
    if extra:
        seen = {h["key"] for h in hits}
        hits += [h for h in extra if h["key"] not in seen]
    t_search = round((time.perf_counter() - t0) * 1000)
    if not hits:
        return {"passages": {}, "chunk_hits": 0, "timings_ms": {"chunks": t_search}}
    try:
        ranked = rerank(question, hits, len(hits), text_fn=passage_text)
    except Exception as e:
        # fall back to vector order
        log("passage_rerank_failed", error=repr(e))
        ranked = sorted(hits, key=lambda h: h["distance"])
    return {"passages": select_passages(ranked, max_total=max_total), "chunk_hits": len(hits),
            "timings_ms": {"chunks": t_search,
                           "chunk_rerank": round((time.perf_counter() - t0) * 1000) - t_search}}
