"""
All settings and AWS clients in one place.

Locally these come from defaults below. In Lambda, the SAM template sets them
as environment variables, so the same code runs in both places unchanged.
"""
import json
import os

import boto3
from botocore.config import Config

REGION = os.getenv("AWS_REGION", "us-east-1")

# Storage
VECTOR_BUCKET = os.getenv("VECTOR_BUCKET", "vv-arxiv-vectors")
INDEX_NAME = os.getenv("VECTOR_INDEX", "abstracts-v1")
# Phase 2, Step 4: full-text chunks
CHUNK_INDEX_NAME = os.getenv("CHUNK_INDEX", "chunks-v1")
FULLTEXT_QUEUE_URL = os.getenv(
    "FULLTEXT_QUEUE_URL")          # only set in Lambda
RAW_BUCKET = os.getenv("RAW_BUCKET")            # only set in Lambda

# Models
EMBED_MODEL_ID = "amazon.titan-embed-text-v2:0"
EMBED_DIM = 1024
EMBED_PRICE_PER_1K_TOKENS = 0.00002              # approx, Titan V2 on-demand
LLM_MODEL_ID = os.getenv("LLM_MODEL_ID", "us.amazon.nova-2-lite-v1:0")
MAX_OUTPUT_TOKENS = 2048
# Reranker (Phase 2, Step 2). Cohere Rerank 3.5 is the only Bedrock reranker in us-east-1.
RERANK_MODEL_ID = os.getenv("RERANK_MODEL_ID", "cohere.rerank-v3-5:0")
RERANK_MODEL_ARN = f"arn:aws:bedrock:{REGION}::foundation-model/{RERANK_MODEL_ID}"
# how many candidates the reranker re-scores
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "50"))

# Two-level retrieval (Phase 2, Step 4c): papers first, then the best passages inside them
USE_FULLTEXT = os.getenv("USE_FULLTEXT", "true").lower() == "true"
# chunk hits pulled from the top papers: at least CHUNK_CANDIDATES, and CHUNKS_PER_SOURCE
# per source paper beyond that, capped at 100 (S3 Vectors topK limit). Phase 3: a fixed 40
# shared by 5 sources left too few per paper (a08, b08 lost their answer chunk).
CHUNK_CANDIDATES = int(os.getenv("CHUNK_CANDIDATES", "40"))
CHUNKS_PER_SOURCE = int(os.getenv("CHUNKS_PER_SOURCE", "16"))
# Phase 3, Step 4b: search each source paper's chunks SEPARATELY (CHUNKS_PER_SOURCE each, in
# parallel) instead of one search shared by all of them. Same total candidates, but similar
# papers can no longer crowd one another out (b02: the answer chunk ranked #1 for its paper
# under the reranker, yet never reached it). Off until the evals say so.
USE_PER_PAPER_CHUNKS = os.getenv(
    "USE_PER_PAPER_CHUNKS", "false").lower() == "true"
# passages handed to the LLM in total
MAX_PASSAGES = int(os.getenv("MAX_PASSAGES", "8"))
# so one long paper can't take every slot
MAX_PASSAGES_PER_PAPER = 3
MIN_PASSAGE_RELEVANCE = float(os.getenv("MIN_PASSAGE_RELEVANCE", "0.10"))

# Passage nomination (Phase 3, Step 2): full-text chunks of ANY paper can pull it into the
# sources when its abstract doesn't match a detail question. See nominate.py.
USE_NOMINATION = os.getenv("USE_NOMINATION", "false").lower(
) == "true"   # off until the evals say so
# chunks pulled from the whole chunk index, then reranked
# 25, not 50 (2026-11-18): same answer-eval score (90% vs 88%, paper misses 0 both), and the
# passage rerank reads half the text, so it finishes alongside the abstract rerank
# (352 ms vs 1.9 s for 50 on a slow-reranker day).
NOMINATION_CHUNKS = int(os.getenv("NOMINATION_CHUNKS", "25"))
# passage rerank score a paper needs to get in WITHOUT its abstract qualifying.
# Calibrated 2026-11-13 (eval_retrieval.py --mode passages): off-topic questions top out at
# 0.098, so 0.25 keeps a 2.5x margin. 0.40 scored the same on the answer eval but missed a07.
MIN_NOMINATION = float(os.getenv("MIN_NOMINATION", "0.25"))
# at most this many of the MAX_SOURCES papers may enter through a passage alone
MAX_NOMINATED = int(os.getenv("MAX_NOMINATED", "2"))
# ...unless abstract-qualified papers leave seats empty: then passage-only papers may fill
# them (they still need MIN_NOMINATION). Found 2026-12-02 in production: no abstract
# qualified, 3 of 5 seats sat empty, and the cap of 2 turned away StateTrack-Bench while two
# newer papers took both seats. Off until measured.
NOMINATION_FILL = os.getenv("NOMINATION_FILL", "false").lower() == "true"

# Query rewriting (Phase 3, Step 3): the LLM writes a few paper-style phrasings of the
# question, each one searches the abstracts too, and the pool is reranked against the
# ORIGINAL question. See rewrite.py.
USE_REWRITE = os.getenv("USE_REWRITE", "false").lower(
) == "true"   # off until the evals say so
# rewrites per question
REWRITE_N = int(os.getenv("REWRITE_N", "3"))
# abstract hits per rewrite
REWRITE_K = int(os.getenv("REWRITE_K", "15"))
REWRITE_MODEL_ID = os.getenv("REWRITE_MODEL_ID", LLM_MODEL_ID)
REWRITE_MAX_TOKENS = 200

# Evidence retry (Phase 3, Step 4): when the answer says a detail is missing from the
# passages, search the same papers' chunks once more with a focused query and answer again.
USE_RETRY = os.getenv("USE_RETRY", "false").lower(
) == "true"     # off until the evals say so
# one extra search, never a loop
MAX_RETRIES = 1
# fresh passages a retry may add
RETRY_PASSAGES = int(os.getenv("RETRY_PASSAGES", "4"))
RETRY_PER_PAPER = 2

# Question decomposition (Phase 3, Step 5): if a question asks about several different papers
# (a comparison), retrieve for each sub-question separately. See decompose.py.
USE_DECOMPOSE = os.getenv("USE_DECOMPOSE", "false").lower(
) == "true"   # off until the evals say so
DECOMPOSE_MAX_SUBS = 3
# sources for a split question, taken in turns per sub-question
DECOMPOSE_MAX_SOURCES = 6
DECOMPOSE_PASSAGES_PER_SUB = 6       # passages ranked against each sub-question
DECOMPOSE_MODEL_ID = os.getenv("DECOMPOSE_MODEL_ID", LLM_MODEL_ID)

# Weekly digest (Phase 4): this week's papers on each followed topic. See digest.py.
# abstracts pulled per topic (vector search inside the date window)
DIGEST_CANDIDATES = int(os.getenv("DIGEST_CANDIDATES", "50"))
# papers per topic in one email; the rest above the bar are counted, not listed
DIGEST_MAX_PER_TOPIC = int(os.getenv("DIGEST_MAX_PER_TOPIC", "6"))
# Step 2 (2026-12-05, scripts/eval_digest.py): NO bar passed the ship rule. Cosine peaked at
# precision 0.75 (bars 0.20-0.34); rerank at 0.71, its scores bunched against a topic
# description (agents-tools topped at 0.50 with 52/66 papers relevant). Every miss but one
# was rag-eval: it sent RAG *method* papers for "RAG *evaluation*" (1 of 6 right; the other
# three topics 17 of 18). Search can't tell "about X" from "about evaluating X".
# So the digest ranks by cosine and an LLM judge (below) decides. The reranker is not used.
DIGEST_MIN_RERANK = float(
    os.getenv("DIGEST_MIN_RERANK", "0.50"))   # eval_digest.py only
# Fallback only, when the judge call fails: mid-way in cosine's flat 0.75-precision region.
DIGEST_MIN_SIMILARITY = float(os.getenv("DIGEST_MIN_SIMILARITY", "0.30"))
# Step 2b: an LLM reads the top DIGEST_JUDGE_K abstracts per topic (cosine order) and keeps
# only papers whose MAIN subject is the topic. Off until the evals say so.
DIGEST_JUDGE = os.getenv("DIGEST_JUDGE", "false").lower() == "true"
DIGEST_JUDGE_K = int(os.getenv("DIGEST_JUDGE_K", "30"))
# enough of each abstract to state its contribution; 30 papers is ~8k input tokens
DIGEST_JUDGE_ABSTRACT_CHARS = 900
DIGEST_JUDGE_MODEL_ID = os.getenv("DIGEST_JUDGE_MODEL_ID", LLM_MODEL_ID)
# Step 3: the email text. One LLM call per topic writes a 2-sentence overview and one line
# per paper; code checks citations, numbers and length, and swaps any failing line for the
# abstract's first sentence. Off until scripts/eval_digest_write.py says so: with it off,
# every paper gets that excerpt and there is no overview.
DIGEST_WRITE = os.getenv("DIGEST_WRITE", "false").lower() == "true"
# whole abstract for almost every paper; 6 papers ~2.5k tokens
DIGEST_WRITE_ABSTRACT_CHARS = 1500
DIGEST_WRITE_MODEL_ID = os.getenv("DIGEST_WRITE_MODEL_ID", LLM_MODEL_ID)

# Hybrid search (Phase 2, Step 3)
USE_HYBRID = os.getenv("USE_HYBRID", "false").lower(
) == "true"   # off by default: see Step 3 eval
# take this many from vector AND from BM25 before fusing
HYBRID_EACH = int(os.getenv("HYBRID_EACH", "50"))
# standard Reciprocal Rank Fusion constant
RRF_K = 60
BM25_KEY = "bm25/index.json.gz"                     # in RAW_BUCKET (Lambda)
BM25_LOCAL_PATH = os.getenv(
    "BM25_LOCAL_PATH", "data/bm25_index.json.gz")   # on your laptop

# arXiv
CATEGORIES = ["cs.CL", "cs.AI", "cs.IR"]
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "varshney2vaibhav@gmail.com")

# Retrieval
# cosine floor, used only if reranking fails
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.30"))
USE_RERANK = os.getenv("USE_RERANK", "true").lower() == "true"
# rerank score floor, calibrated with the eval (Step 2)
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.15"))
CANDIDATES_K = 8
MAX_SOURCES = 5
NON_FILTERABLE_KEYS = ["title", "abstract", "authors", "abs_url"]
CHUNK_NON_FILTERABLE_KEYS = ["title", "section", "text"]

# Clients are created once when the module loads. In Lambda that means once per
# container, then reused by every warm invocation (faster than creating per call).
_aws_config = Config(retries={"max_attempts": 10, "mode": "adaptive"},
                     connect_timeout=5, read_timeout=60)
bedrock = boto3.client(
    "bedrock-runtime", region_name=REGION, config=_aws_config)
s3vectors = boto3.client("s3vectors", region_name=REGION, config=_aws_config)
s3 = boto3.client("s3", region_name=REGION, config=_aws_config)
# The Rerank API lives in bedrock-agent-runtime, not bedrock-runtime.
bedrock_agent = boto3.client(
    "bedrock-agent-runtime", region_name=REGION, config=_aws_config)
sqs = boto3.client("sqs", region_name=REGION, config=_aws_config)


def log(event: str, **fields):
    """One JSON object per line. CloudWatch can search and graph these fields."""
    print(json.dumps({"event": event, **fields}, default=str))
