"""
The RAG pipeline as a LangGraph graph.

    START -> retrieve --(enough evidence?)--> evidence -> generate -> check_citations -> END
                     \\--(no)--> no_evidence -> END

Step 4c: "evidence" searches the full-text chunks of the papers retrieve picked, and
hands the best passages to generate alongside each abstract (two-level retrieval).

Phase 3, Step 5: with USE_DECOMPOSE, an LLM call (in parallel with retrieval) decides whether
the question is several questions about different papers. If so, each sub-question gets its
own retrieval and its own passage ranking, and the original question is answered once with
everything found. See decompose.py.

Phase 3, Step 4: with USE_RETRY, the graph has its first loop. If the answer ends with
"MISSING: <query>" (the passages didn't state the detail asked for), refine searches the
SAME papers' chunks again with that focused query, adds a few fresh passages, and generate
runs once more. At most one retry:

    retrieve -> evidence -> generate -> [MISSING?] -> refine -> generate -> check_citations

Phase 3, Step 3: with USE_REWRITE, the LLM also writes a few paper-style phrasings of the
question (in parallel with the searches below); each one searches the abstracts too, and
the pooled candidates are reranked against the ORIGINAL question. See rewrite.py.

Phase 3, Step 2: with USE_NOMINATION, retrieve also searches full-text chunks of every
paper (in parallel) and lets a strong passage nominate its paper. See nominate.py.

Phase 2: retrieve is now multi-stage.
    Step 3: hybrid search casts the net. Vector top 50 + BM25 top 50, fused with RRF.
    Step 2: the reranker re-scores the fused 50; we keep those above MIN_RELEVANCE.
If the reranker is down, we fall back to the vector hits with the cosine floor, so the
API still answers (BM25-only hits have no comparable score, so they're dropped then).
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .config import (CANDIDATES_K, DECOMPOSE_MAX_SOURCES, DECOMPOSE_PASSAGES_PER_SUB,
                     USE_DECOMPOSE, LLM_MODEL_ID, MAX_SOURCES, MIN_NOMINATION, MIN_RELEVANCE,
                     MIN_SIMILARITY, RERANK_CANDIDATES, MAX_RETRIES, RETRY_PASSAGES,
                     RETRY_PER_PAPER, USE_FULLTEXT, USE_HYBRID, USE_NOMINATION, USE_RERANK,
                     USE_RETRY, USE_REWRITE, log)
from .embeddings import embed_query
from .decompose import decompose, take_in_turns
from .evidence import chunk_search, gather_evidence, passage_text, select_passages
from .llm import generate_answer
from .nominate import merge, nominate
from .rerank import rerank
from .rewrite import pool_candidates, rewrite_queries, search_rewrites
from .retrieval import hybrid_search, search

CITATION_PATTERN = re.compile(r"\[(\d{4}\.\d{4,5})\]")

# Eval-only: restrict retrieval to a frozen set of paper IDs (evals/snapshot_ids.txt), so
# papers indexed after the labels were written can't push the gold paper out of the top 5.
# Always None in production.
ALLOWED_IDS: set[str] | None = None


def _restrict(hits: list[dict]) -> list[dict]:
    return hits if ALLOWED_IDS is None else [h for h in hits if h["key"] in ALLOWED_IDS]


class RAGState(TypedDict, total=False):
    question: str
    category: str | None
    since: int | None
    candidates: list[dict]
    sources: list[dict]
    answer: str
    cited_ids: list[str]
    invalid_citations: list[str]
    usage: dict
    timings_ms: dict
    reranked: bool
    # {arxiv_id: [{chunk, section, text, score}]} from the full text
    passages: dict
    # Step 2: {arxiv_id: [chunk hits]} that nominated each source (only papers that are sources)
    nominated: dict
    # Step 3: the LLM's alternative phrasings of the question ([] if off or failed)
    rewrites: list
    rewrite_tokens: dict
    # Step 4: the detail the answer said was missing, how many retries ran, what they found
    missing: str | None
    retries: int
    retry: dict
    first_answer: str
    # Step 5: sub-questions ([] = not split), and which sub-question found each source
    subquestions: list
    sub_owner: dict
    decompose_tokens: dict


def _similarity(hit: dict) -> float | None:
    # BM25-only hits have no cosine score
    return 1 - hit["distance"] if "distance" in hit else None


def _gather(q, cat, since, k):
    if USE_HYBRID:
        try:
            return hybrid_search(q, k, cat, since)
        except Exception as e:
            log("hybrid_failed", error=repr(e))
    return search(q, k, cat, since)


def _ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


def _rewrite(q) -> dict:
    """Step 3: alternative phrasings from the LLM. Never fatal: an error means no rewrites."""
    t0 = time.perf_counter()
    try:
        out = rewrite_queries(q)
    except Exception as e:
        log("rewrite_failed", error=repr(e))
        out = {"queries": [], "input_tokens": 0, "output_tokens": 0}
    return {**out, "ms": _ms(t0)}


def _abstract_level(q, cat, since, rewrite_future=None) -> dict:
    """Level 1: candidates by abstract, reranked. ranked=None if the reranker failed.

    With a rewrite_future (Step 3), it waits for the rewrites once its own search is done,
    searches with each of them too, and reranks the pooled candidates against q itself.
    """
    t0 = time.perf_counter()
    candidates = _restrict(_gather(q, cat, since, RERANK_CANDIDATES))
    t_search = _ms(t0)
    timings, rewrites = {"search": t_search}, None
    if rewrite_future is not None:
        rewrites = rewrite_future.result()      # usually already done or nearly done
        timings["rewrite_wait"] = _ms(t0) - t_search
        t1 = time.perf_counter()
        extra = search_rewrites(rewrites["queries"],
                                lambda rq, k: _restrict(_gather(rq, cat, since, k)))
        candidates = pool_candidates(candidates, extra)
        timings["rewrite_search"] = _ms(t1)
    t_rerank = time.perf_counter()
    try:
        # Score all candidates, not just the top 5. Same price (Cohere is billed per
        # query of up to 100 docs, not per result), and Phase 3 needs the full ranking:
        # where did the right paper land, and what's just below the cut?
        # always the ORIGINAL question
        ranked = rerank(q, candidates, len(candidates))
    except Exception as e:
        # Degrade, don't fail: a vector-only answer beats a 500 error.
        log("rerank_failed", error=repr(e))
        ranked = None
    return {"candidates": candidates, "ranked": ranked, "rewrites": rewrites,
            "timings_ms": {**timings, "rerank": _ms(t_rerank)}}


def _passage_level(q, cat, since) -> dict:
    """Step 2: which papers have a passage that answers this? Never fatal."""
    t0 = time.perf_counter()
    try:
        nominated = nominate(q, cat, since, ALLOWED_IDS)
    except Exception as e:
        log("nomination_failed", error=repr(e))
        nominated = {}
    return {"nominated": nominated, "timings_ms": {"nominate": _ms(t0)}}


def _decompose(q) -> dict:
    """Step 5: SINGLE or sub-questions. Never fatal: an error means SINGLE."""
    t0 = time.perf_counter()
    try:
        out = decompose(q)
    except Exception as e:
        log("decompose_failed", error=repr(e))
        out = {"subquestions": [], "input_tokens": 0, "output_tokens": 0}
    return {**out, "ms": _ms(t0)}


def _papers_for(q, cat, since) -> dict | None:
    """Step 5: the full paper-level retrieval (abstract level + passage level + merge) for one
    sub-question. None if its reranker failed."""
    embed_query(q)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(_abstract_level, q, cat, since)
        fut_p = pool.submit(_passage_level, q, cat,
                            since) if USE_NOMINATION else None
        level1 = fut_a.result()
        level_p = fut_p.result() if fut_p else {"nominated": {}}
    if level1["ranked"] is None:
        return None
    _, sources = merge(level1["ranked"], level_p["nominated"])
    return {"sources": sources, "nominated": level_p["nominated"]}


def _split_retrieval(subs, cat, since) -> dict | None:
    """Step 5: retrieve for every sub-question in parallel, then take sources in turns so each
    sub-question's best paper gets in. None if nothing came back (caller keeps the original)."""
    with ThreadPoolExecutor(max_workers=len(subs)) as pool:
        results = list(pool.map(lambda sq: _papers_for(sq, cat, since), subs))
    rankings = [r["sources"] if r else [] for r in results]
    sources, owner = take_in_turns(rankings, DECOMPOSE_MAX_SOURCES)
    if not sources:
        return None
    nominated = {}
    for r in results:
        for pid, hits in (r["nominated"] if r else {}).items():
            if pid in owner:
                nominated.setdefault(pid, []).extend(hits)
    return {"sources": sources, "owner": owner, "nominated": nominated}


def retrieve(state: RAGState) -> RAGState:
    t0 = time.perf_counter()
    q, cat, since = state["question"], state.get(
        "category"), state.get("since")
    if USE_RERANK:
        no_passages = {"nominated": {}, "timings_ms": {}}
        if USE_NOMINATION or USE_REWRITE or USE_DECOMPOSE:
            # embed once here; every search of q below hits the cache
            embed_query(q)
            # Everything that doesn't depend on something else starts at once: the decompose
            # and rewrite LLM calls, the abstract level and the passage level.
            with ThreadPoolExecutor(max_workers=4) as pool:
                fut_d = pool.submit(_decompose, q) if USE_DECOMPOSE else None
                fut_r = pool.submit(_rewrite, q) if USE_REWRITE else None
                fut_a = pool.submit(_abstract_level, q, cat, since, fut_r)
                fut_p = pool.submit(_passage_level, q, cat,
                                    since) if USE_NOMINATION else None
                level1 = fut_a.result()
                level_p = fut_p.result() if fut_p else no_passages
                dec = fut_d.result() if fut_d else None
        else:
            dec = None
            level1, level_p = _abstract_level(q, cat, since), no_passages
        timings = {**level1["timings_ms"], **level_p["timings_ms"]}
        rw = level1.get("rewrites")
        if rw:
            timings["rewrite"] = rw["ms"]
        if dec:
            timings["decompose"] = dec["ms"]
        if level1["ranked"] is not None:
            ordered, sources = merge(level1["ranked"], level_p["nominated"])
            nominated = level_p["nominated"]
            split = {}
            subs = dec["subquestions"] if dec else []
            if subs:
                t1 = time.perf_counter()
                sr = _split_retrieval(subs, cat, since)
                timings["split_retrieve"] = _ms(t1)
                if sr:
                    sources, nominated = sr["sources"], sr["nominated"]
                    picked = {s["key"] for s in sources}
                    ordered = sources + \
                        [c for c in ordered if c["key"] not in picked]
                    split = {"subquestions": subs, "sub_owner": sr["owner"]}
            keep = {s["key"] for s in sources}
            return {"candidates": ordered, "sources": sources, "reranked": True, **split,
                    "decompose_tokens": {"input_tokens": dec["input_tokens"],
                                         "output_tokens": dec["output_tokens"]} if dec else None,
                    "nominated": {pid: hits for pid, hits in nominated.items() if pid in keep},
                    "rewrites": rw["queries"] if rw else [],
                    "rewrite_tokens": {"input_tokens": rw["input_tokens"],
                                       "output_tokens": rw["output_tokens"]} if rw else None,
                    "timings_ms": {**timings, "retrieve": _ms(t0)}}
        candidates = level1["candidates"]
    else:
        candidates = _restrict(search(q, CANDIDATES_K, cat, since))
    candidates = sorted((c for c in candidates if "distance" in c),
                        key=lambda c: c["distance"])[:CANDIDATES_K]
    sources = [c for c in candidates if _similarity(
        c) >= MIN_SIMILARITY][:MAX_SOURCES]
    return {"candidates": candidates, "sources": sources, "reranked": False,
            "timings_ms": {"search": round((time.perf_counter() - t0) * 1000)}}


def route_after_retrieve(state: RAGState) -> str:
    return "evidence" if state["sources"] else "no_evidence"


def evidence(state: RAGState) -> RAGState:
    """Level 2: best full-text passages from the chosen papers. Never fatal: abstracts still work."""
    if not USE_FULLTEXT:
        return {"passages": {}}
    # The chunks that nominated a paper are added to its chunk search, so the passage that
    # got the paper in is always considered for the LLM.
    extra = [h for hits in (state.get("nominated") or {}).values()
             for h in hits]
    subs, owner = state.get("subquestions") or [], state.get("sub_owner") or {}
    try:
        if subs and owner:
            ev = _split_evidence(
                subs, owner, state["sources"], state.get("nominated") or {})
        else:
            ev = gather_evidence(state["question"], state["sources"], extra)
    except Exception as e:
        log("evidence_failed", error=repr(e))
        return {"passages": {}}
    return {"passages": ev["passages"], "timings_ms": {**state["timings_ms"], **ev["timings_ms"]}}


def _split_evidence(subs, owner, sources, nominated) -> dict:
    """Step 5: each sub-question ranks the passages of the papers IT found, in parallel."""
    t0 = time.perf_counter()
    groups = [[s for s in sources if owner.get(
        s["key"]) == j] for j in range(len(subs))]

    def one(j):
        if not groups[j]:
            return {"passages": {}, "timings_ms": {}}
        extra = [h for s in groups[j] for h in nominated.get(s["key"], [])]
        return gather_evidence(subs[j], groups[j], extra, max_total=DECOMPOSE_PASSAGES_PER_SUB)

    with ThreadPoolExecutor(max_workers=len(subs)) as pool:
        results = list(pool.map(one, range(len(subs))))
    passages = {}
    for r in results:
        for pid, ps in r["passages"].items():
            passages.setdefault(pid, []).extend(ps)
    return {"passages": passages, "timings_ms": {"split_evidence": _ms(t0)}}


def _can_retry(state: RAGState) -> bool:
    return USE_RETRY and USE_FULLTEXT and state.get("retries", 0) < MAX_RETRIES


def generate(state: RAGState) -> RAGState:
    t0 = time.perf_counter()
    retrying = state.get("retries", 0) > 0
    result = generate_answer(
        state["question"], state["sources"], state.get("passages") or {},
        ask_missing=_can_retry(state))
    usage = {k: result[k]
             for k in ("input_tokens", "output_tokens", "stop_reason")}
    if retrying:        # the answer we return cost both calls
        prev = state.get("usage") or {}
        usage["input_tokens"] += prev.get("input_tokens", 0)
        usage["output_tokens"] += prev.get("output_tokens", 0)
    out = {"answer": result["text"], "missing": result["missing"], "usage": usage,
           "timings_ms": {**state["timings_ms"],
                          "generate_retry" if retrying else "generate": _ms(t0)}}
    if result["missing"] and not retrying:
        out["first_answer"] = result["text"]
    return out


def route_after_generate(state: RAGState) -> str:
    return "refine" if state.get("missing") and _can_retry(state) else "check_citations"


def refine(state: RAGState) -> RAGState:
    """Step 4: search the SAME papers' chunks again, ranked against the missing detail alone.

    Why it works: a question like "In the paper on overrefusal by small on-premises LLMs in
    criminal legal contexts, which model judged refusals?" is mostly words that identify the
    paper, so ranking passages against it favours the intro. The MISSING query is just the
    detail ("LLM judge model used for refusal detection"), so the methods passage can win.
    Never fatal: on any error the first answer stands.
    """
    t0 = time.perf_counter()
    query, retries = state["missing"], state.get("retries", 0) + 1
    passages = state.get("passages") or {}
    try:
        hits = chunk_search(query, [s["key"] for s in state["sources"]])
        ranked = rerank(query, hits, len(hits),
                        text_fn=passage_text) if hits else []
    except Exception as e:
        log("refine_failed", error=repr(e))
        return {"retries": retries, "retry": {"query": query, "added": 0, "error": True},
                "timings_ms": {**state["timings_ms"], "refine": _ms(t0)}}
    shown = {(pid, p["chunk"]) for pid, ps in passages.items() for p in ps}
    fresh = [h for h in ranked
             if (h["metadata"]["arxiv_id"], int(h["metadata"].get("chunk", 0))) not in shown]
    added = select_passages(
        fresh, max_total=RETRY_PASSAGES, per_paper=RETRY_PER_PAPER)
    merged = {pid: list(ps) for pid, ps in passages.items()}
    for pid, ps in added.items():
        merged[pid] = sorted(merged.get(pid, []) + ps,
                             key=lambda x: x["chunk"])
    n = sum(len(ps) for ps in added.values())
    log("retry", query=query, added=n)
    return {"passages": merged, "retries": retries,
            "retry": {"query": query, "added": n,
                      "chunks": {pid: [p["chunk"] for p in ps] for pid, ps in added.items()}},
            "timings_ms": {**state["timings_ms"], "refine": _ms(t0)}}


def route_after_refine(state: RAGState) -> str:
    # nothing new to read means a second answer would just repeat the first
    return "generate" if (state.get("retry") or {}).get("added") else "check_citations"


def check_citations(state: RAGState) -> RAGState:
    cited = list(dict.fromkeys(CITATION_PATTERN.findall(state["answer"])))
    allowed = {s["key"] for s in state["sources"]}
    return {"cited_ids": cited, "invalid_citations": [c for c in cited if c not in allowed]}


def no_evidence(state: RAGState) -> RAGState:
    return {
        "answer": ("I couldn't find papers in the index that cover this well enough to answer. "
                   "Try rephrasing, widening your filters, or indexing more days of papers."),
        "cited_ids": [], "invalid_citations": [],
    }


def build_graph():
    g = StateGraph(RAGState)
    g.add_node("retrieve", retrieve)
    g.add_node("evidence", evidence)
    g.add_node("generate", generate)
    g.add_node("refine", refine)
    g.add_node("check_citations", check_citations)
    g.add_node("no_evidence", no_evidence)
    g.add_edge(START, "retrieve")
    g.add_conditional_edges("retrieve", route_after_retrieve, [
                            "evidence", "no_evidence"])
    g.add_edge("evidence", "generate")
    g.add_conditional_edges("generate", route_after_generate, [
                            "refine", "check_citations"])
    g.add_conditional_edges("refine", route_after_refine, [
                            "generate", "check_citations"])
    g.add_edge("check_citations", END)
    g.add_edge("no_evidence", END)
    return g.compile()


_app = None


def run_query(question: str, category: str | None = None, since: int | None = None,
              debug: bool = False) -> dict:
    """Run the graph and return a JSON-friendly result (used by Lambda and the CLI).

    debug=True adds "ranking": every candidate paper in final order with its score
    (used by the evals; the public API never sets it)."""
    global _app
    if _app is None:            # compile once per container, reuse when warm
        _app = build_graph()
    t0 = time.perf_counter()
    state = _app.invoke(
        {"question": question, "category": category, "since": since})
    cited = set(state.get("cited_ids", []))
    passages = state.get("passages") or {}

    def summarize(hit):
        m = hit["metadata"]
        return {"id": hit["key"], "title": m["title"], "url": m["abs_url"],
                "published_date": m["published_date"],
                "similarity": round(_similarity(hit), 3) if "distance" in hit else None,
                "found_by": [name for name, key in (("vector", "vector_rank"), ("bm25", "bm25_rank"),
                                                    ("rewrite", "rewrite_only"))
                             if hit.get(key)] or None,
                "relevance": round(hit["rerank_score"], 3) if "rerank_score" in hit else None,
                # Step 2: how the paper got in. "passage" = its abstract alone wouldn't have.
                "via": "abstract" if hit.get("via_abstract", True) else "passage",
                "passage_relevance": round(hit["passage_score"], 3) if hit.get("passage_score") else None,
                # Which parts of the full text backed the answer (short snippets, not the paper).
                "passages": [{"chunk": p["chunk"], "section": p["section"], "score": p["score"],
                              "snippet": p["text"][:240]}
                             for p in passages.get(hit["key"], [])],
                "cited": hit["key"] in cited}

    out = {
        "question": question,
        "answer": state["answer"],
        "sources": [summarize(s) for s in state.get("sources", [])],
        "closest_below_threshold": [summarize(c) for c in state.get("candidates", [])
                                    if c.get("metadata")][:3]
        if not state.get("sources") else [],
        "invalid_citations": state.get("invalid_citations", []),
        "usage": state.get("usage", {}),
        "timings_ms": {**state.get("timings_ms", {}), "total": round((time.perf_counter() - t0) * 1000)},
        "model": LLM_MODEL_ID,
        "reranked": state.get("reranked", False),
        "fulltext_papers": sum(1 for s in state.get("sources", []) if passages.get(s["key"])),
        "min_similarity": MIN_SIMILARITY,
        "min_relevance": MIN_RELEVANCE,
        "nomination": {"enabled": USE_NOMINATION, "min_passage_relevance": MIN_NOMINATION,
                       "papers_via_passage": sum(1 for s in state.get("sources", [])
                                                 if not s.get("via_abstract", True))},
        "decompose": {"enabled": USE_DECOMPOSE, "subquestions": state.get("subquestions") or [],
                      "usage": state.get("decompose_tokens")},
        "retry": {"enabled": USE_RETRY, "ran": state.get("retries", 0) > 0,
                  **({k: v for k, v in (state.get("retry") or {}).items() if k != "chunks"})},
        "rewrite": {"enabled": USE_REWRITE, "queries": state.get("rewrites", []),
                    "usage": state.get("rewrite_tokens"),
                    # sources that only a rewrite found (the original question's search missed them)
                    "papers_via_rewrite": sum(1 for s in state.get("sources", [])
                                              if s.get("rewrite_only"))},
    }
    if debug:
        out["first_answer"] = state.get("first_answer")
        out["retry_chunks"] = (state.get("retry") or {}).get("chunks")
        out["ranking"] = [{"id": c["key"],
                           "score": round(c.get("score", c.get("rerank_score", _similarity(c) or 0)), 3),
                           "abstract": c.get("abstract_score"), "passage": c.get("passage_score"),
                           "rewrite_only": bool(c.get("rewrite_only"))}
                          for c in state.get("candidates", [])]
    return out
