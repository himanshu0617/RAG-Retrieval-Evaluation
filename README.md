# RAG Retrieval Evaluation

Hybrid retrieval (BM25 + dense, fused by RRF) with cross-encoder reranking,
**measured** against a dense-only baseline on 15 SEC 10-K filings.

Every number below comes from a committed run artifact under [`runs/`](runs/).
Nothing here is quoted from a notebook, a log, or memory.

---

## The claim under test

> Hybrid retrieval plus cross-encoder reranking retrieves better than a
> dense-only baseline on a corpus the embedding model has not memorised.

**Answer: yes, and by a wide margin — but almost none of the gain comes from
the part people usually reach for first.**

---

## Results

56 test items, 49 scored for retrieval. `k=5`. Paired bootstrap, 10,000
resamples, same index draw applied to both arms.

| Arm | recall@5 | MRR@5 | recall@10 | nDCG@10 | p50 | p95 |
|---|---|---|---|---|---|---|
| A — dense only | 0.204 | 0.173 | 0.306 | 0.218 | 13ms | 17ms |
| B — BM25 only | 0.306 | 0.239 | 0.469 | 0.314 | 14ms | 22ms |
| C — fused (RRF) | 0.306 | 0.235 | 0.469 | 0.311 | 34ms | 55ms |
| **D — fused + rerank** | **0.531** | **0.418** | **0.673** | **0.510** | 7319ms | 9159ms |
| E — dense + rerank | 0.306 | 0.288 | 0.429 | 0.342 | 7141ms | 13705ms |

**A → D**, all four metrics, 95% CI excludes zero:

| metric | A | D | 95% CI on the difference |
|---|---|---|---|
| recall@5 | 0.204 | 0.531 | **[+0.184, +0.469]** |
| MRR@5 | 0.173 | 0.418 | [+0.120, +0.367] |
| precision@5 | 0.045 | 0.147 | [+0.069, +0.139] |
| nDCG@10 | 0.218 | 0.510 | [+0.188, +0.400] |

## The ablations matter more than the headline

| comparison | recall | 95% CI | verdict |
|---|---|---|---|
| B → C — does fusion beat BM25 alone? | 0.306 → 0.306 | [−0.102, +0.122] | **inconclusive** |
| A → E — what reranking adds to dense | 0.204 → 0.306 | [−0.020, +0.224] | **inconclusive** |
| C → D — what reranking adds to fusion | 0.306 → 0.531 | [+0.102, +0.347] | **real** |
| E → D — what fusion adds to reranking | 0.306 → 0.531 | [+0.102, +0.347] | **real** |

Three things follow, and none of them is "hybrid retrieval is good":

**Fusion on its own does nothing.** Arm C matches arm B to three decimals on
both recall columns. It is BM25 with extra machinery and 2.5× the latency.
Anyone shipping RRF without reranking, on a corpus like this, is paying for
nothing.

**Reranking on its own is not enough either.** Arm E is inconclusive against
the baseline.

**The two only work together.** Each is worth +0.225 recall *given the other*,
and roughly nothing alone. A ladder that stopped at arm C — which is where
most write-ups stop — would have concluded the opposite.

**Dense retrieval is the worst arm here.** A 33M-parameter embedding model
loses to BM25 on every metric. On SEC filings, where questions reuse the
filing's own vocabulary, lexical matching is a strong baseline.

## Why the misses happen

Failure tags on the dev split, A vs D ([`runs/failure_analysis.json`](runs/failure_analysis.json)):

| tag | A_dense | D_fusion_rerank | change |
|---|---|---|---|
| version_confusion | **19** | 8 | **−11** |
| ranked_out | 1 | 4 | +3 |
| multi_passage_shortfall | 1 | 2 | +1 |
| chunk_truncation | 0 | 0 | 0 |
| **total misses** | **21** | **14** | **−7** |

**90% of the dense baseline's misses are version confusion** — the right
content from the wrong fiscal year. That single number is worth more than the
aggregate delta: the bottleneck on this corpus is not semantic matching, it is
telling fifteen near-identical annual reports apart. The next thing to build is
metadata filtering, not a better embedding model.

D's `+3 ranked_out` is an improvement. D draws a pool of 50 against A's 10, so
gold chunks A never retrieved now land in the pool below `k` — the failure
moved from "not found" to "found but ranked low".

## Latency: the treatment does not fit its budget

The p95 target (5000ms) and its split were fixed **before** measuring.

| stage | budget | measured p95 (arm D) |
|---|---|---|
| retrieval | 300ms | ~34ms |
| reranking | 700ms | **~7200ms** |
| total | 5000ms | **9159ms** |

Reranking overruns its stage budget by roughly 10×. `bge-reranker-base` was
chosen on the dev split for recall (0.364 vs `ms-marco-MiniLM-L6`'s 0.227) at
about 5× the cost. That trade is reported, not hidden. **Arm D as configured is
not shippable under this budget**; the honest options are a smaller reranker, a
shallower candidate pool, or a larger budget.

Measured on the host. Container latency is ~12× worse (Docker Desktop's Linux VM
on Apple Silicon gives torch a fraction of the CPU); the image is for
reproducibility, not performance.

## Semantic cache: the naive version is unsafe here

40 probe pairs — 20 paraphrases that should hit, 20 near-misses that must not
([`tuning/cache_probe_report.json`](tuning/cache_probe_report.json)).

**A cosine-similarity cache cannot work on this corpus.** The near-miss
similarities are not merely overlapping with the paraphrase similarities —
they are *higher*:

| | median cosine |
|---|---|
| year-swapped questions (**must not** hit) | **0.962** |
| genuine paraphrases (**should** hit) | 0.934 |

Swapping `2021` → `2022` moves one token; rewording a sentence moves many. No
threshold separates them. The best naive setting inside the 2% false-hit bar
has a **10% hit rate**.

Gating on the entities that decide the answer — the fiscal years and carriers
named in the question — turns the hard case from a similarity judgement into an
exact comparison:

| | threshold | hit rate | false-hit rate |
|---|---|---|---|
| naive cosine | 0.98 | 10% | 0% |
| **entity-gated** | **0.80** | **100%** | **0%** |

Shipped threshold **0.80**, the midpoint of the band that achieves this (not its
edge). The two mechanisms are complementary: the gate catches what cosine
cannot (year swaps, cosine 0.96), cosine catches what the gate cannot see
(different questions about the same filing, cosine ≤ 0.75).

## Answer quality: better retrieval buys answers, not risk

Arms A and D only (answer metrics are secondary in the spec and cost API
quota). 56 test items: 49 answerable, 7 unanswerable by design.

| | A — dense | D — fused + rerank |
|---|---|---|
| retrieval recall@5 | 0.204 | **0.531** |
| questions answered | 15 / 49 | **26 / 49** |
| **faithfulness** | **1.000** | **1.000** |
| correctness | 0.933 | **1.000** |
| abstention on unanswerable | **1.000** | **1.000** |
| **false abstention** (answerable, wrongly declined) | 0.694 | **0.469** |

Read together these say something the retrieval table alone does not.

**Faithfulness is 1.000 on both arms.** Every claim in every generated answer
was supported by the retrieved context. The system does not hallucinate when
retrieval fails — it declines.

**Abstention on genuinely unanswerable questions is perfect on both arms** (7/7).
That behaviour is not what improves; it is already correct.

**What improves is false abstention.** A declines 69% of answerable questions,
D declines 47%. So the retrieval gain converts almost one-for-one into
answered questions: D answers **26 of 49 against A's 15, a 73% increase**, and
does so with correctness going *up*, not down.

For arm D the correspondence is exact: it answers 53.1% of answerable
questions and its recall@5 is 0.531. **The generator answers precisely when
retrieval succeeded.** A answers 30.6% against a recall@5 of 0.204, so a few
answers came from context that overlapped the gold span by less than the 0.5
threshold — retrieval recall slightly under-counts usable context.

The practical reading: on this corpus the failure mode is not wrong answers,
it is *missing* ones. Better retrieval does not make the system more
dangerous, it makes it less silent.

> **These four numbers are UNVERIFIED.** Section 7 requires hand-grading 20
> random items per arm and reporting judge agreement, and withholding the
> figures below 85% agreement. That grading needs a human and has not
> happened, so every run artifact carries `"verified": false` and
> `"judge_agreement": null`. The faithfulness and correctness columns are one
> model's opinion of another's output. The abstention columns are not — they
> are computed arithmetically from the item labels and the abstain flag, with
> no model involved, and they stand on their own.

## Chroma → Qdrant parity

[`runs/parity_report.json`](runs/parity_report.json), `hnsw_ef_search=128`:

| | |
|---|---|
| identical top-5 ordering | **49/49 (100%)** |
| mean top-5 Jaccard | 1.0000 |
| Chroma recall@5 / Qdrant recall@5 | 0.2041 / 0.2041 |
| paired 95% CI on the difference | [+0.0000, +0.0000] |

Ordering agreement is measured alongside recall because recall is coarse enough
to hide a disagreement on individual results — it is the check that would have
caught a cosine sign error.

---

## What this does not show

**Answer-quality figures are unverified.** `faithfulness` and `correctness`
above come from an LLM judge whose agreement with a human has not been
measured. Section 7 sets the bar at 85% agreement over 20 hand-graded items
per arm; until that exists the figures carry `verified: false` in every
artifact. The abstention rates are exempt — they involve no model.

**The eval set was not reviewed by a human.** 81 items passed a two-stage
automated pre-screen; `freeze` reports `human-reviewed: 0`. The pre-screen ran
two checks the drafting step never performed — *span sufficiency* (is the
question answerable from the gold span alone?) and *closed-book* (is it
answerable with no context, i.e. does it test memory rather than retrieval?) —
and rejected 15 of 110 candidates, all on span sufficiency. A further 13 flagged
items were excluded rather than accepted unreviewed. That is better than
nothing and **it is not a substitute for a human reading them**. Treat the
absolute numbers accordingly; the arm-to-arm *differences* are more robust,
since all arms see the identical set.

**n = 49.** At this sample size only differences of roughly 10 points resolve
reliably. "Inconclusive" above means the interval includes zero, **not** that
the effect is absent.

**The results do not transfer to your documents.** Metrics need labels and
labels need a human. What may transfer is the method.

For an unlabelled corpus, [`scripts/diagnose.py`](scripts/diagnose.py) reports
label-free signals and ends in a recommendation. On this corpus
([`runs/diagnose_report.json`](runs/diagnose_report.json)):

```
near-duplicate density        53.8%
query-document vocab overlap  60.6%
arms differ at k=5           100.0%

"high near-duplicate density (54%) and high query-document vocabulary
 overlap (61%), and the treatment moves 100% of results -- hybrid
 retrieval and reranking are both likely to help on this corpus;
 run `eval` with labelled questions to confirm."
```

That prediction agrees with the measured outcome, which is the only evidence
the tool is worth running where you *cannot* check it. The 54% near-duplicate
density also explains the failure analysis: heavy boilerplate across 15 annual
filings is exactly what produces version confusion.

---

## Corpus and method

**Corpus.** 15 SEC 10-K filings (Alaska Air Group, JetBlue, Allegiant; FY2019–2023),
pinned by URL and SHA-256 in [`corpus/manifest.json`](corpus/manifest.json).
Public domain. Chosen because the filings are near-duplicates of each other
across years — the hard case for retrieval, and not something an embedding
model has memorised at passage granularity.

**Eval set.** 81 items, 25 dev / 56 test, frozen at
[`evalset/eval_set_v1.jsonl`](evalset/eval_set_v1.jsonl). Character-span gold
labels with an exact-slice invariant enforced in code. Mix: lookup 31%,
multi-passage 20%, disambiguation 16%, paraphrase 16%, unanswerable 12%,
negation 5%.

Both acceptance checks pass:
- **Leakage** (stopword-excluded Jaccard > 0.5): 0 of 71 items above threshold
- **BM25-only recall@5: 0.282**, far below the 0.85 bar — the set is not merely
  testing term overlap

**Held fixed across all arms.** Chunking (1800/200 chars, pre-registered before
any retrieval was measured), embedding model
(`BAAI/bge-small-en-v1.5` @ `5c38ec7c`), `k=5`, prompts, temperature 0. Only the
retrieval path varies; this is enforced by config structure, not discipline —
`build_retriever` cannot reach the chunker or the generator.

**Tuned on dev only.** `rrf_k`, fusion pool depth, candidate depth and reranker
choice were selected on the 22-item dev split
([`tuning/`](tuning/)) and pinned into the arm configs before any test run.
`scripts/tune.py` refuses any split but dev.

---

## Reproducing

Retrieval runs fully offline — no API key, no credit balance. Only answer
generation and judging need the network.

```bash
uv sync
uv run python corpus/fetch.py fetch        # verifies SHA-256 against the manifest
uv run python scripts/ingest.py render
uv run python scripts/build_index.py

uv run python scripts/run_arm.py configs/arms/a_dense.yaml --split test
uv run python scripts/run_arm.py configs/arms/d_fusion_rerank.yaml --split test
uv run python scripts/compare_arms.py runs/<A_run> runs/<D_run>

uv run pytest                              # 189 tests
```

Serving:

```bash
docker compose up          # /query and /health on :8000
docker compose --profile qdrant up -d      # production store, for the parity check
```

`/query` returns the answer, the cited passages with `doc_id` and character
offsets (so a caller can slice the source and verify the quote), and per-stage
timings. Citations are **verified**: an index the model invents is reported as
`invalid_citations`, never silently dropped.

---

## Layout

```
src/ingest/      documents -> text -> chunks, character spans preserved
src/index/       dense (bge), sparse (BM25), Chroma/Qdrant behind one protocol
src/retrieve/    RRF fusion, cross-encoder reranking
src/eval/        resolver, metrics, paired bootstrap, runner, failure tagging
src/generate/    grounded answers with verified citations
src/service/     FastAPI, semantic cache, tracing
src/diagnose/    label-free corpus diagnostics
runs/            committed run artifacts — every number above lives here
```

Each run artifact carries the resolved config and its hash, library and model
revisions, the corpus manifest checksum, the eval-set and split checksums,
per-item records, metrics, and timings. A run directory names its split, so a
dev run can never be mistaken for a test run.
