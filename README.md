# arXiv Research Assistant

**A serverless RAG system that reads new AI papers from arXiv every night, full text included, and answers questions about them with citations.**

**[Try it live](https://vaibhavarshney.github.io/arxiv-research-assistant/)**

Ask something like *"What's new in RAG evaluation?"* or *"What retention did Gemini-3.1-Pro get on StateTrack-Bench?"* and get a short answer where every claim links to the paper it came from, with the sections of the paper that backed it. If the index doesn't contain enough evidence, it says so instead of guessing.

![Python](https://img.shields.io/badge/Python-3.13-3776AB) ![AWS Lambda](https://img.shields.io/badge/AWS-Lambda-FF9900) ![Bedrock](https://img.shields.io/badge/Amazon-Bedrock-232F3E) ![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C) ![IaC](https://img.shields.io/badge/IaC-AWS%20SAM-232F3E)

> **Status:** Phase 3 complete. Passage nomination, per-paper evidence search and question decomposition are live (detail answers ~73% → 91%, comparisons 75% → 83%). Query rewriting and an evidence-retry loop were built, measured, and left switched off. See the [roadmap](#roadmap).

---

## Highlights

- **Runs itself.** A nightly schedule pulls new papers from cs.CL, cs.AI and cs.IR. Abstracts are indexed as soon as the file lands in S3, and full text follows through a rate-limited queue within the hour.
- **Reads the whole paper.** arXiv's HTML versions are parsed into sections and chunked along section boundaries, so answers can quote numbers from result tables, not just the abstract.
- **Two-stage ranking.** Vector search casts a wide net of 50 papers, then a cross-encoder reranker (Cohere Rerank 3.5) picks the ones that actually answer the question.
- **Finds details buried in the body.** If a question asks about something only a paper's methods section mentions, a strong passage can pull that paper in even when its abstract doesn't match.
- **Answers comparisons.** A question about two papers is split into one sub-question per paper, each retrieved on its own, then answered once with everything found.
- **Measured, not guessed.** Three labelled eval sets (45 retrieval questions, 38 answer questions over 6 papers, 8 two-paper comparisons) drove every change, with the ship rule written down before each run. Three features were built, measured, and deliberately left switched off because they didn't earn their cost.
- **Says "I don't know."** A calibrated relevance threshold stops weak matches from reaching the LLM. If nothing passes, the model is never called.
- **Grounded answers.** The model may only use retrieved abstracts and passages, must cite paper IDs, and every citation is checked in code.
- **Cheap to run.** Full text for ~4,000 papers cost **under $1** to embed. A normal night costs a few cents.
- **Fails loudly.** Failed runs retry, then land in dead-letter queues that trigger an email alarm.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (nightly)"]
        S[EventBridge Scheduler<br/>10 pm ET, Sun-Thu] --> F[Fetch Lambda]
        F -->|JSONL| R[(S3 raw bucket)]
        R -->|ObjectCreated event| I[Index Lambda]
        I -->|Titan Embeddings V2| V[(S3 Vectors<br/>abstracts-v1)]
        I -->|rebuild| B[(S3: BM25 index)]
        I -->|new paper IDs| FQ[[SQS full-text queue]]
    end

    subgraph FullText["Full text (every 15 min)"]
        FQ --> W[FullText Lambda<br/>1 page per 15 s]
        W -->|arxiv.org/html| AX((arXiv))
        W --> H[(S3: raw HTML<br/>+ status per paper)]
        W -->|Titan Embeddings V2| C[(S3 Vectors<br/>chunks-v1)]
    end

    subgraph Query["Query (on demand)"]
        U[Web page<br/>GitHub Pages] -->|POST /ask| G[API Gateway]
        G --> Q[Query Lambda<br/>LangGraph]
        Q --> V
        Q --> C
        Q --> RR[Cohere Rerank 3.5]
        Q --> L[Nova 2 Lite]
    end

    F -. fails 3x .-> D[(SQS dead-letter queues)]
    I -. fails 3x .-> D
    FQ -. fails 3x .-> D
    D --> A[CloudWatch alarms] --> E[Email via SNS]
```

### The query pipeline

```mermaid
flowchart TD
    START([start]) --> retrieve
    retrieve -->|"a paper passes on abstract or passage"| evidence
    retrieve -->|"nothing relevant"| no_evidence
    evidence --> generate
    generate -->|"answer complete"| check_citations
    generate -.->|"MISSING: detail (flag off)"| refine
    refine -.-> generate
    check_citations --> END([end])
    no_evidence --> END
```

| Node | What it does |
|---|---|
| `retrieve` | Two searches side by side. **Abstract level:** the 50 nearest abstracts, reranked. **Passage level:** the 25 nearest full-text chunks from *any* paper, reranked. A paper becomes a source if its abstract scores at least 0.15 **or** its best passage scores at least 0.25. Up to 5 sources; at most 2 on a passage alone, unless abstracts leave seats empty. In parallel, an LLM call checks whether the question is about several different papers; if so, each sub-question runs this whole step separately and sources are taken from each in turn (up to 6) |
| `evidence` | Searches the full-text chunks of **each source separately**, reranks the passages, and keeps the best 8 (at most 3 per paper). For a split question, passages are ranked against the sub-question that found each paper (6 per sub-question) |
| `generate` | Sends each abstract plus its passages, labelled by section, to the LLM with strict grounding and citation rules |
| `refine` | *(Built, switched off.)* If the answer reports a missing detail, searches the same papers once more with a focused query and answers again. At most one retry |
| `check_citations` | Flags any cited paper ID that wasn't among the retrieved papers |
| `no_evidence` | Returns an honest "couldn't find enough" message without calling the LLM |

Every stage degrades instead of failing. If the decomposition call fails, the question is treated as a single question. If the reranker is down, retrieval falls back to cosine similarity. If the passage-level search fails, retrieval uses abstracts only. If the chunk index is unavailable, answers use abstracts only.

---

## Phase 2: what changed and what it measured

Phase 1 had one main weakness. For broad questions, every retrieved paper scored within a few hundredths of the others (0.42 to 0.47), so the right paper didn't stand out. Phase 2 set out to fix that, and to let answers use the whole paper.

### The eval set came first

Before changing anything, I built a labelled retrieval eval so every step could be measured.

- **45 questions:** 20 *specific* (one paper, paraphrased so no title words leak in), 10 *broad* (many acceptable papers), 10 *keyword* (using the paper's own term, like "StateTrack-Bench") and 5 *off-topic* (sourdough, bike chains), which should score low.
- **Fair labels.** Broad questions were labelled by pooling candidates from **both** vector search and BM25 and judging every abstract. Pooling from one retriever only would have quietly favoured it: re-pooling found 25 relevant papers that vector search's top 25 had missed.
- **A frozen corpus.** The live index grows every night, and unjudged new papers were pushing labelled ones down overnight. The eval now scores against a fixed snapshot of the 3,398 papers it was labelled on.
- **Metrics:** hit@1, recall@5, MRR, and an off-topic check that calibrates the "is this relevant enough?" threshold.

### Reranking: the fix for bunched scores

| | Vector only | + Cohere rerank | + BM25 hybrid + rerank |
|---|---|---|---|
| **Specific** hit@1 / MRR | 0.80 / 0.87 | **0.95 / 0.96** | 0.95 / 0.95 |
| **Broad** recall@5 / MRR | 0.37 / 0.73 | **0.51 / 0.78** | 0.51 / 0.83 |
| **Keyword** hit@1 / MRR | 0.90 / 0.91 | **1.00 / 1.00** | 1.00 / 1.00 |
| Median latency (laptop) | 197 ms | 603 ms | 900 ms |

*40 answerable questions, same index state for all three runs.*

A vector embedding squeezes each abstract into a single point *before* it sees the question. A cross-encoder reads the question and the abstract *together*, so it can tell "about this topic" apart from "answers this question." The scores also spread out. The same broad question that used to return 0.42 to 0.47 now returns 0.85 down to 0.71, so the best paper visibly stands out.

That spread made a better threshold possible. Off-topic questions top out at **0.053** in rerank score, while the best relevant paper for a real question never drops below **0.253**. The threshold sits at **0.15**, well inside the gap. One query shows the difference: asked how to replace a bike chain, vector search returned *Chain-of-Thought* papers because of the shared word, and the reranker scored them 0.01 to 0.02.

### Hybrid search: built, measured, left off

BM25 keyword search (my own inverted index in S3, rebuilt nightly, fused with vectors using Reciprocal Rank Fusion) surfaced genuinely relevant papers that vector search missed. But after reranking, the final top 5 was the same on **39 of 40 questions**, for about 300 ms more per query.

I set the decision rule *before* seeing the result: ship hybrid only if it wins on keyword questions, BM25's home turf. It tied (both 1.00), so it ships behind a flag (`USE_HYBRID`), switched off. The index still rebuilds nightly in about 6 seconds, so turning it on is one config change. At 4,000 papers the reranker's 50-paper candidate window already holds what matters. As the corpus grows, that window gets crowded, and BM25 is worth re-testing.

### Full text: two-level retrieval

| Detail questions (8, from table values and method results) | Abstracts only | + Full-text passages |
|---|---|---|
| Correct answers | **1 / 8** | **6 / 8** |
| Avg input tokens | 758 | 1,427 |
| Median latency (laptop) | 1.35 s | 1.75 s |

Every full-text answer quoted the exact value from the paper, such as "Gemini-3.1-Pro: 62.4%", "Cohen's κ 0.87" and "prepending recovers 62% of lost compliance". With abstracts only, the model mostly said, correctly, that the detail wasn't given. The one abstracts-only pass is a value that really is in the abstract.

The two full-text misses happened at the **paper** level. Their details (which model was the judge, how many outputs were scored) aren't in the abstract, so the paper never reached the top 5, and passage search only looks inside the top 5. That's the known cost of two-level retrieval, and the next thing to fix.

*Scope:* the 8 questions come from one paper and were written to target details outside its abstract. They show the capability, not overall answer accuracy. Expanding this set is on the roadmap.

### The full-text pipeline in numbers

| Metric | Result |
|---|---|
| Papers with full text | 3,968 processed; about **93% have an HTML version** in the runs sampled (the rest stay abstract-only) |
| Chunks per paper | ~44 (median chunk ~1,070 characters) |
| Embedding tokens per paper | ~13,600 |
| Backfill of 3,717 papers | ~18 hours unattended, **under $1**, 0 errors in every run checked, **0 rate limits** |
| Throughput | ~47 papers per 15-minute run, one arXiv request every 15 s |
| Nightly new papers | queued automatically, done within about 1.5 hours |

---

## Phase 3: agentic retrieval, one measured step at a time

Phase 2 left two known gaps: a paper whose abstract misses the point never reaches the top 5, and questions worded differently from the paper rank it low. Phase 3 tried five changes against them, then one comparison feature, then fixed a bug the frozen eval had hidden. Each one shipped behind a flag, with a ship rule written down before the eval ran.

| Step | Change | Result | Decision |
|---|---|---|---|
| 1 | Bigger answer eval, with misses labelled by stage | 38 questions over 6 papers; baseline **~73%** | Foundation |
| 2 | **Passage nomination** | **~73% → 90%**, paper-level misses 6 → 0 per run | **Shipped** |
| 3 | Query rewriting (multi-query) | Identical on every retrieval metric; 90% vs 90% | Off |
| 4 | Evidence retry loop | 0 of 3 target misses fixed | Off |
| 4b | **Per-paper evidence search** | **90% → 91%**, one more question fixed, +75 ms | **Shipped** |
| 5 | **Question decomposition** | Comparisons **75% → 83%**, 0 false splits on 38 single-paper questions, +102 ms | **Shipped** |
| fix | **Nomination fill** (found in production) | Live index **87% → 89%**, the production bug's question 0/3 → 3/3 | **Shipped** |

*Answer accuracy is the share of 38 detail questions answered correctly, averaged over 3 runs each. Comparisons are always same-day runs, because the score moves by about ±2 questions between days.*

### An answer eval that says *where* an answer broke

Phase 2's answer eval had 8 questions from one paper. Phase 3 grew it to **38 questions across 6 papers** (a benchmark, a method paper, empirical studies), written with a small tool that pulls every number from a paper's body that isn't in its abstract. Each question is tagged by how it's phrased (*named*: uses the paper's own term; *described*: describes the topic like a real user) and where the answer lives (results, setup, table, appendix). Each one also records which chunks hold the answer.

That label is what makes the eval useful. Every miss is put in exactly one bucket, in pipeline order:

- **Paper miss:** the right paper never became a source (split into *cut* by the threshold, *near* at rank 6 to 50, or *far* outside the 50 candidates)
- **Passage miss:** the paper was a source, but the passage with the answer never reached the LLM
- **Generation miss:** the answer was in front of the LLM and it still got it wrong

The baseline said exactly what to fix first: **6 of ~10 misses per run were paper misses**, all on details that live only in the paper body. And *near* was 0, so a bigger candidate window would fix nothing.

### Passage nomination: shipped

Asked *"Which model did the StateTrack-Bench authors use as their primary judge?"*, the old pipeline answered "couldn't find papers". The question's embedding is mostly about *LLM judges*, so vector search returned papers about LLM-as-a-judge, and StateTrack's abstract (about constraint retention) never made the top 50.

The fix adds a second door into the sources. Alongside the abstract search, a second search runs over **every paper's full-text chunks**, reranked. If a paper has a passage that answers the question well, that passage can **nominate** the paper even when its abstract scores low. Chunk 18 literally says "The primary automated judge uses GPT-5.4".

- **Paper misses went from 6 per run to 0,** and answer accuracy from ~73% to 90%.
- **The passage threshold (0.25) was calibrated, not guessed.** Off-topic questions top out at a passage score of 0.098; real questions start at 0.15.
- **At most 2 of the 5 sources can push out abstract-qualified papers,** so broad questions, which abstracts serve better, aren't swamped. (The first version capped passage-only papers at 2 even when no abstract qualified. That was a bug; see [below](#a-bug-the-frozen-eval-hid).)
- **Cost:** the two searches run in parallel. Reranking 25 nominating chunks instead of 50 halves the text the reranker reads at the same accuracy, so the passage level now finishes alongside the abstract level. In an interleaved off/on test, nomination added ~0.2 s to retrieval.
- **The trade-off, measured:** specific-question recall@5 rose from 0.90 to 0.95, while broad-question recall@5 fell from 0.50 to 0.46. Nomination also moved the vocabulary-mismatch example ("early-exit predictors" vs the paper's "halting heads") from rank 8 into the top 3, because the paper's *body* used the user's words.

### Query rewriting: built, measured, left off

Before searching, the LLM writes three paper-style phrasings of the question. Each searches the abstracts, and the pooled results are reranked against the **original** question, so a rewrite can only widen what's found, never decide what counts as relevant.

It tied: identical hit@1, recall@5 and MRR, to three decimals, and 90% vs 90% on answers, for one extra LLM call and ~0.4 s per query. The rewrites showed why. The LLM can't supply vocabulary it doesn't know: for the "halting heads" question it only reshuffled the user's own words. Some rewrites were confidently wrong ("StateTrack-Bench" became *multi-object tracking in video*; a bike-chain question became *model compression techniques*). Off-topic scores didn't move at all, which is the design working: reranking against the original question made bad rewrites harmless.

### Evidence retry loop: built, measured, left off

With paper misses gone, every remaining miss was a passage miss. The idea: let the answering model end with `MISSING: <query>` when the detail isn't in its passages, then search the same papers once more with that focused query and answer again. This was the first loop in the LangGraph pipeline, capped at one retry.

It fixed **0 of the 3** target questions. A small diagnostic (`scripts/rank_chunks.py`, which reranks every chunk of a paper against a query) showed why: the three misses had three different causes, and only one was something a retry could reach.

| Miss | Where the answer chunk ranks | Real cause |
|---|---|---|
| Which model judged refusals? | 10th of 21, even for a focused query | **Chunking:** the one relevant sentence sits at the end of a chunk about something else |
| Which GPT-5.5 snapshot? | 1st for a focused query | **Trigger:** the model answered "GPT-5.5" and considered that complete, so it never asked |
| FP4 loss gap to BF16 | 1st under the reranker, yet never shown | **Candidate pool:** the shared chunk search filled up with chunks from a similar paper |

It also caught a small-model habit: answers ending with `MISSING: None` when nothing was missing, which would have paid for a second LLM call on correct answers.

### Per-paper evidence search: shipped

The third row pointed to a structural fix. The evidence step ran **one** vector search across all source papers, so when two sources cover the same topic, one can take every slot. Now each source gets its **own** search, run in parallel, with the same total budget split evenly (2 papers: 20 chunks each; 5 papers: 16 each).

The FP4 question went from 0/3 to 3/3, and accuracy from 90% to 91%, for ~75 ms on Lambda. One question went the other way: better coverage let a plausible but wrong table outrank the right passage for one of a paper's 3 slots. That's a ranking weakness the old pool happened to hide, so it's recorded as a limitation rather than tuned away.

### Question decomposition: shipped

Every earlier step was measured on single-paper questions. A new 8-question comparison eval (4 pairs of papers, each question needing a fact from both) scored **6/8**. The two misses showed the same problem: retrieval scores everything against the *whole* sentence, so each half of a comparison is diluted by the other. In one, the right paper was found but cut; in the other, a paper's best passage lost to weaker ones when ranked against a question about two methods at once.

The fix: a small LLM call, started in parallel with normal retrieval, answers `SINGLE` or writes 2 to 3 self-contained sub-questions. Each sub-question runs the whole retrieval step on its own, so each half competes only with itself. Sources are taken in turns from each sub-question's ranking, passages are ranked against the sub-question that found their paper, and the LLM answers the **original** question once.

- **Comparisons went from 75% to 83%** in same-day runs, and the 38 single-paper questions were split **0 times**.
- **Cost: +102 ms** at the median, because the call runs alongside retrieval. A question that stays single waits only for whatever part of the call outlasts retrieval.
- **Several asks about one paper stay single.** "Which model, and with what score?" would only get slower if split.
- **A stricter prompt was tried and rejected.** Telling the model that two names always mean a split, with a worked example, broke single-paper questions into sub-questions like "What does it measure?", where *it* refers to nothing.
- **Production showed one parser bug.** The model sometimes opened with a statement ("X and Y differ in how they evaluate agents.") before the real sub-questions, and the parser kept it as a third sub-question, costing a third of the sources. When any line is a question, only questions are kept now.

### A bug the frozen eval hid

After Step 5 shipped, the smoke-test question *"Which model did the StateTrack-Bench authors use as their primary automated judge?"* got a confident, wrong answer in production. It came from two November papers that had nominated themselves through their passages (0.36 and 0.34). StateTrack's own passage scored 0.29, above the 0.25 bar, and was turned away.

The cause was the cap from Step 2: at most 2 papers may enter on a passage alone. The cap exists to protect abstract-qualified papers from being pushed out. Here no abstract qualified, so 3 of the 5 seats were empty and the cap protected nobody. The eval couldn't see it because it runs on a frozen October snapshot, where StateTrack had no newer neighbours competing for those 2 seats.

The fix (**nomination fill**): passage-only papers may also take seats that abstracts leave empty. With 5 abstract-qualified papers, at most 2 can still be displaced, exactly as before. The off-topic guard is unchanged, since every passage-only paper still needs a passage score of 0.25 and off-topic questions top out under 0.1.

- **First run against the live index:** 87% without fill, **89% with it**. The production bug's twin in the eval went from 0/3 to 3/3, and paper misses from 1 per run to 0.
- **Retrieval eval identical to three decimals,** off-topic scores included. On the snapshot, abstracts always fill the seats, so fill never fires there.
- **The live index scored a little below the snapshot's ~90%.** New papers do erode answers, and a frozen eval alone won't show it, so both now get measured.

### A production bug no eval could catch

Nomination worked on my laptop and silently did nothing in production. The logs showed why: S3 Vectors requires `s3vectors:GetVectors`, not just `QueryVectors`, for any search that returns metadata. The Lambda role had it for the abstract index but not the chunk index, so nomination failed and fell back to abstracts, exactly as designed, and invisibly. Every eval had run under my developer credentials. One line in `template.yaml` fixed it, and every deploy now ends with a smoke test that checks the response content, not just the status code.

---

## Measured performance

All numbers below come from real runs of this system, not estimates.

| Metric | Result |
|---|---|
| Papers per day (cs.CL + cs.AI + cs.IR) | ~285 |
| Abstract embedding cost | ~$0.006 per 1,000 papers |
| Full-text embedding cost | ~$0.27 per 1,000 papers |
| Re-indexing 236 papers already in the index | 0 embedded, 0.6 s, $0 (incremental skip) |
| BM25 index rebuild, 3,717 papers | 5.5 s, 124 MB memory, 1.0 MB gzipped |
| Query latency, Phase 1 (warm Lambda) | ~1.3 s (retrieve ~290 ms, generate ~1.0 s) |
| Query latency, Phase 2 (laptop, end to end) | ~3.6 to 4.9 s (search, paper rerank, chunk search, passage rerank, generate) |
| Query latency, Phase 3 (warm Lambda, end to end) | ~2.2 to 3.8 s; retrieval ~0.7 s with both levels in parallel, the rest is mostly generation |
| Answer accuracy, 38 detail questions | ~73% (Phase 2 pipeline) → 90% (nomination) → 91% (per-paper evidence); 89% against the live index |
| Answer accuracy, 8 two-paper comparisons | 75% → 83% (question decomposition) |
| Tokens per query, Phase 2 | ~1,400 to 3,600 in / ~100 out |
| Query latency, cold start | ~6.2 s (1.1 s container init + ~3.5 s importing LangGraph) |
| Failure to alert email | ~2 min after the final retry |

**Laptop vs Lambda:** in Phase 1, retrieval dropped from ~1,300 ms on a laptop to ~290 ms in a warm Lambda, because the function sits inside AWS's network next to Bedrock and S3 Vectors. Phase 2's laptop numbers are an upper bound for the same reason.

---

## Key design decisions

### Retrieval

**Two-stage ranking: a wide net, then a precise judge.** Vector search is fast but coarse. A cross-encoder is precise but too slow for the whole index. Pulling 50 candidates by vector and reranking them gets most of the cross-encoder's precision at a fraction of the cost. Cohere Rerank 3.5 was the only Bedrock reranker available in `us-east-1`.

**Two-level retrieval instead of searching every chunk.** Ranking papers by abstract already works (hit@1 0.95 on specific questions). Searching ~160,000 chunks directly would bring back the bunched-score problem, because many papers share near-identical paragraphs like "we evaluate on...". So abstracts pick the papers, and a filtered search (`arxiv_id in [top 5]`) finds the best passages inside them. The LLM gets each paper's own summary plus the specifics.

**A threshold calibrated from data.** The relevance cut-off comes from the eval's off-topic questions, not from intuition, and the eval script reports it on every run.

**Hybrid search ships off by default.** It tied on the eval. Keeping it behind a flag, with its index maintained, means the decision is cheap to revisit as the corpus grows.

### Full text

**HTML, not PDF.** arXiv converts LaTeX to HTML (LaTeXML), which keeps sections, paragraphs, captions and formulas as tags. PDFs lose all of that: two columns, hyphenated words, and headers mixed into the text.

**Section-aware chunks with contextual headers.** Chunks are built from whole paragraphs (~350 to 400 tokens), never cross a section boundary, and carry a header like `Paper title > 5 Results > 5.2 Ablations` into the embedding. Tiny subsections merge with their neighbours. Tables are flattened into readable rows so their numbers are searchable. References, acknowledgments, checklists and prompt templates are dropped, and appendices are capped at 15 chunks per paper.

**A queue and a polite worker, not a long loop.** arXiv's robots.txt asks for 15 s between requests, which makes the backfill ~16 hours and a normal night ~70 minutes, far beyond Lambda's 15-minute limit. An SQS queue holds the backlog, and a scheduled worker takes ~50 papers per run and stops. Papers that fail 3 times go to a dead-letter queue instead of blocking the rest. A `429` from arXiv ends the run immediately.

**Never ask arXiv twice.** Raw HTML is kept in S3 (gzipped), so improving the chunker means re-chunking from S3, not re-crawling. A status file per paper makes every step idempotent: duplicate messages, retries and repeat backfills never fetch or index anything twice.

### Infrastructure (Phase 1, still true)

**S3 Vectors instead of a vector database cluster.** Storage is billed like S3, and nothing runs when nobody is searching. The tradeoff is fewer search features, such as no built-in keyword search, which is why BM25 is a small index of its own.

**Idempotent, incremental indexing.** Vectors are keyed by arXiv ID (chunks by `id#nnn`), so re-running any step overwrites instead of duplicating, and only new papers or newer versions are embedded.

**Single-purpose functions with least-privilege roles.** Fetch, index, full text and query each get their own timeout, memory and permissions. The query function can search the indexes but never write to them.

**Model-agnostic generation.** The LLM is called through Bedrock's Converse API with the model ID as a config value.

**Defense at every layer of the public API:** throttling (1 request per second, bursts of 5), input validation, generic public errors, output rendered as text (never HTML), a prompt rule that abstracts and passages are data rather than instructions, and a one-command kill switch.

---

## What I learned

### Phase 3

- **Label where an answer breaks, not just whether.** Splitting misses into paper, passage and generation turned "73%" into a to-do list, and showed that a bigger candidate window would have fixed nothing.
- **A diagnosis beats a fix.** The retry loop failed on three questions for three different reasons. Ten minutes with a script that ranks every chunk of a paper explained more than another round of tuning would have.
- **Design for the LLM being wrong.** Some query rewrites were confidently wrong. Because the reranker always judges against the original question, they cost nothing.
- **A tie means no.** Rewriting looked smart and tied on every metric. With the rule written down first, that read as "don't pay for it", not "almost".
- **Your laptop is not production.** Evals ran under my permissions, so a missing IAM action only showed up as a silent fallback in production logs.
- **Latency moves more than accuracy.** The same reranker call took 0.3 s one day and 2.9 s another. Only compare latency within one run that alternates the settings.
- **Better recall can expose ranking errors.** Giving every paper fair candidates fixed one question and broke another, because a plausible wrong table finally reached the reranker.
- **A frozen eval hides drift in both directions.** Freezing the eval fixed noisy scores in Phase 2, and it also hid a production bug that only appeared once newer papers competed for the same seats. The eval now runs against both the snapshot and the live index.
- **A guard rail should protect something.** The passage-only cap was written to protect abstract papers. When there were none, it only wasted seats.
- **Narrow triggers beat clever ones.** The decomposition prompt that split more often looked better on paper and broke single-paper questions. The plain one shipped.

### Phase 2

- **An eval quietly favours whichever retriever produced its labels.** Labelling broad questions from vector search's results alone made vector search look better than it was. Pooling from BM25 too added 25 relevant papers.
- **A live index makes evals drift.** Scores changed overnight with no code change, because new papers outranked labelled ones. Freezing the eval to a snapshot fixed it.
- **Decide the rule before you see the number.** Hybrid search improved exactly one question. With the ship rule set in advance, "one question" read as noise, not as a win to rationalise.
- **Cross-encoders understand, embeddings match.** "How do I replace a bike chain?" retrieved Chain-of-Thought papers by vector and was scored near zero by the reranker. That one example explains two-stage retrieval better than any diagram.
- **The reranker can only reorder what it's given.** Questions using different words from the paper ("early-exit predictors" vs "halting heads") fail before reranking ever runs. That's a query-rewriting problem for Phase 3.
- **Naive answer scoring lies.** "The paper does not specify the score... it ranges from 62.4% to 100%" contains 62.4 and passed the first version of the answer eval. Scoring now requires every expected value and rejects hedged answers.
- **Small models echo their prompt.** Nova Lite sometimes cited as `<id>` or copied the `<paper>` tags into its answer. A small post-processor fixes both, so citation checks keep working.
- **Measure tokens, don't estimate them.** Word count times 1.3 predicted 8,700 tokens per paper. Titan counted ~13,600.

### Phase 1

- **Top-k returns junk without a threshold.** One relevant paper scored 0.53 and the next four, all unrelated, scored around 0.23.
- **Prompt fixes can overcorrect.** Telling the model to admit thin evidence made it cite only 2 of 5 relevant papers until the rule was reworded.
- **Most cold-start time was my own imports.** About 3.5 s of the 6.2 s cold start was importing LangGraph.
- **CloudFormation circular dependencies are easy to create.** A bucket that triggers a function, plus a function that references the bucket, is a cycle.
- **arXiv's API follows its announcement schedule,** so the fetch window has to cover weekends and publication lag.

---

## Known limitations

- **Sentences buried in off-topic chunks.** If the one relevant sentence sits inside a chunk about something else, no query surfaces it. Smaller chunks or sentence-level scoring would help.
- **Partial answers the model believes are complete.** Asked for a model *snapshot*, it answers with the model *name*. Catching that needs a separate grader call on every query.
- **Plausible wrong passages.** With 3 passages per paper, a related table can outrank the passage that holds the answer.
- **Vocabulary mismatch is only partly solved.** Nomination helps when the paper's body uses the user's words; query rewriting didn't help when it doesn't.
- **Broad questions:** recall@5 is 0.43 to 0.46 depending on the day. Nomination traded a little broad recall for much better detail answers.
- **The answer eval is 38 questions over 6 papers, plus 8 comparisons.** It shows clear differences, not small ones.
- **Some comparisons stay single.** "Which X did paper A use, and which Y did paper B use?" can read as one question to the decomposition call, and then one paper gets cut.
- **Facts can be credited to the wrong paper.** Asked about a paper the sources don't contain, the model may attach another source's fact to the paper named in the question. The citation check only verifies that cited IDs were retrieved, not that the cited paper says what the sentence claims.
- **Split questions can carry extra sources.** Sources are filled up to 6 in turns, so a two-paper comparison usually brings in a few related papers the answer doesn't cite.
- **About 7% of papers have no HTML version** and stay abstract-only.
- **Long appendices are capped** at 15 chunks per paper, so some proofs and extra tables aren't searchable.
- **Latency is ~2 to 4 s** in production, mostly generation. Streaming is planned for Phase 5.
- **Coverage is limited** to three arXiv categories and to papers indexed since the project started.

---

## Project structure

```
arxiv-research-assistant/
├── app/                         # Everything that runs in Lambda
│   ├── handlers.py              # Entry points: fetch, index, full text, query
│   ├── requirements.txt
│   └── arxiv_rag/               # Shared package (also used by the local scripts)
│       ├── config.py            # Settings, feature flags, AWS clients, logging
│       ├── arxiv_client.py      # arXiv API client with rate limiting and backoff
│       ├── embeddings.py        # Titan Embeddings V2 (+ cached query embedding)
│       ├── indexer.py           # Incremental upserts, index setup, BM25 rebuild
│       ├── retrieval.py         # Vector search, BM25 search, RRF fusion
│       ├── rerank.py            # Cohere Rerank 3.5 via the Bedrock Rerank API
│       ├── bm25.py              # Pure-Python BM25 inverted index (S3 or local)
│       ├── fulltext.py          # arXiv HTML fetch, LaTeXML parser, section-aware chunker
│       ├── fulltext_worker.py   # Queue worker: polite fetching, chunk indexing, backfill
│       ├── nominate.py          # Passage nomination: full-text chunks can nominate papers
│       ├── rewrite.py           # Query rewriting (built, off by default)
│       ├── decompose.py         # Splits comparisons into per-paper sub-questions
│       ├── evidence.py          # Best passages from the source papers, one search per paper
│       ├── llm.py               # Grounded prompt, Bedrock Converse call, answer cleanup
│       └── graph.py             # LangGraph pipeline (incl. the retry loop, off by default)
├── scripts/                     # Local CLI
│   ├── fetch.py, index.py, search.py, ask.py
│   ├── build_bm25.py            # Build the keyword index locally
│   ├── probe_fulltext.py        # Inspect how real papers parse and chunk
│   ├── fulltext_local.py        # Index cached papers' full text from a laptop
│   ├── eval_seed.py, eval_label.py, eval_snapshot.py
│   ├── eval_retrieval.py        # Retrieval eval: vector | bm25 | hybrid | rerank | rerank_nominate | ...
│   ├── eval_answers.py          # Answer eval: every miss bucketed as paper / passage / generation
│   ├── eval_draft.py            # Build answer-eval questions from a paper's indexed text
│   ├── time_stages.py           # Per-stage latency, feature off vs on, interleaved
│   └── rank_chunks.py           # Where does the right passage rank? (passage-miss diagnosis)
├── evals/                       # Labelled question sets, frozen corpus snapshot, results
├── docs/index.html              # Web UI (served by GitHub Pages)
├── events/                      # Test events (incl. BM25 rebuild and full-text backfill)
├── infra/iam-dev-policy.json    # Least-privilege policy for local development
├── template.yaml                # All infrastructure (AWS SAM)
├── samconfig.toml
└── pyproject.toml
```

---

## Run it yourself

### Prerequisites

- An AWS account with Amazon Bedrock access in `us-east-1`: Titan Text Embeddings V2, Nova 2 Lite, and Cohere Rerank 3.5 (a Marketplace model, subscribed automatically on first use if your role allows `aws-marketplace:Subscribe`)
- [AWS CLI](https://aws.amazon.com/cli/) and [AWS SAM CLI](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html)
- Python 3.13

### Local setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e .
```

Set `CONTACT_EMAIL` in `app/arxiv_rag/config.py` (arXiv asks automated clients to identify themselves), and attach `infra/iam-dev-policy.json` to your dev user. It includes `bedrock:Rerank`, which the Rerank API needs on top of `InvokeModel`.

```bash
python scripts/index.py --setup                     # vector bucket + abstract and chunk indexes
python scripts/fetch.py --days 3 --max 300          # pull recent abstracts
python scripts/index.py                             # embed and store them
python scripts/build_bm25.py                        # optional: keyword index for hybrid search
python scripts/ask.py "What's new in RAG evaluation?"
```

### Deploy to AWS

Edit `samconfig.toml` and set `ContactEmail` and `AlertEmail`, then:

```bash
sam build
sam deploy
sam remote invoke IndexFunction --event-file events/backfill-fulltext.json   # queue full text for existing papers
```

Confirm the SNS subscription email so failure alerts reach you. Then put the `ApiUrl` from the deploy outputs into `API_URL` in `docs/index.html`, and add your site's address to the `AllowedOrigins` parameter.

Feature flags on the query function (all `"true"`/`"false"`): `USE_RERANK`, `USE_FULLTEXT`, `USE_NOMINATION` and `USE_PER_PAPER_CHUNKS` are on; `USE_HYBRID`, `USE_REWRITE` and `USE_RETRY` are off. Plus the `MinRelevance` template parameter. After a deploy, ask a question that needs full text and check the response's sources and passages, not just the status code.

### Evaluate

```bash
python scripts/eval_retrieval.py evals/retrieval_v1.jsonl --mode rerank_nominate
python scripts/eval_answers.py evals/answers_v2.jsonl --repeat 3 --nominate --per-paper --decompose --show
python scripts/eval_answers.py evals/answers_v2.jsonl --repeat 3 --nominate --per-paper --decompose --snapshot off   # live index
python scripts/eval_answers.py evals/compare_v1.jsonl --repeat 3 --nominate --per-paper --decompose
python scripts/time_stages.py evals/answers_v2.jsonl --toggle perpaper --nominate
python scripts/rank_chunks.py <arxiv_id> <answer_chunk> "<question>"
```

### API

```bash
curl -X POST "$API_URL" \
  -H "content-type: application/json" \
  -d '{"question": "How do agents avoid bad tool calls?", "category": "cs.AI", "since": "2026-10-15"}'
```

The response includes the answer, and for each source its rerank relevance, whether it was cited, and which sections of the full text backed it (with short snippets). It also includes any invalid citations, token usage and per-stage timings.

### Emergency stop

```bash
aws lambda put-function-concurrency --function-name <QueryFunctionName> --reserved-concurrent-executions 0
```

---

## Roadmap

- [x] **Phase 1:** Abstracts-only RAG with citations, nightly ingestion, public API and web UI
- [x] **Phase 2:** Full paper text with structure-aware chunking, reranking, hybrid search (built and evaluated, off by default), retrieval and answer evals
- [x] **Phase 3:** Agentic retrieval: bigger answer eval, passage nomination (shipped), query rewriting and evidence retry (measured, off), per-paper evidence search (shipped), question decomposition for comparisons (shipped), nomination fill (production fix, shipped)
- [ ] **Phase 4:** Weekly email digest on followed topics
- [ ] **Phase 5:** Broader automated evals (larger answer set, faithfulness, citation accuracy), model comparison and response streaming

---

## Tech stack

**AWS:** Lambda, API Gateway (HTTP API), S3, S3 Vectors, Bedrock (Titan Text Embeddings V2, Nova 2 Lite, Cohere Rerank 3.5), EventBridge Scheduler, SQS, SNS, CloudWatch, IAM, CloudFormation via SAM
**Application:** Python 3.13, LangGraph, boto3, feedparser, Beautiful Soup
**Retrieval:** dense vectors, cross-encoder reranking, BM25 with Reciprocal Rank Fusion, two-level (paper then passage) retrieval, passage nomination, multi-query rewriting, a bounded LangGraph retry loop
**Frontend:** Plain HTML, CSS and JavaScript on GitHub Pages

---

## Acknowledgments

Thank you to arXiv for use of its open access interoperability. Paper metadata is provided by arXiv under CC0. Full-text HTML is fetched at the pace arXiv's robots.txt asks for (one request every 15 seconds), stored only to answer questions, and shown to users only as short snippets linking back to arXiv. This project isn't affiliated with or endorsed by arXiv.

---

Built by **Vaibhav Varshney** · [Portfolio](https://vaibhavarshney.github.io/vaibhav-portfolio1)