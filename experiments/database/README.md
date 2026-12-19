# Decision models inside DuckDB (phases 0–24)

This folder holds the experiments behind `kevdb`'s SQL functions (`src/kevdb/`): decision models executed as DuckDB
functions for semantic predicates, and their probabilities used as "semantic statistics" by the database.

Phases 0–5 use the hosted Jev API (TypeSafe AI's decision model, which answers yes/no, multiple-choice and score
questions with probabilities) and generative LLMs. From phase 6 on the subject is the open, Jev-compatible models that
run on a laptop. Phases 0–5 ran on 2026-10-07, phase 6 on 2026-10-11, phase 7 on 2026-10-12/13, phases 8 and 9 on
2026-10-13, phase 10 from 2026-10-16 to 2026-10-20, phases 11–14 from 2026-10-20 to 2026-10-23, phase 16 on 2026-10-31,
phase 17 on 2026-11-01, phases 18 and 19 on 2026-11-13, phase 20 on 2026-12-11, phase 21 on 2026-12-12, phase 22 on
2026-12-14, phase 23 on 2026-12-14 and 15 and phase 24 on 2026-12-16 and 17 (phase 15 is a plan on hold, not in this
repository). Phase 16 asks
which rows of a query deserve the expensive answer and replays the answers collected in phases 2–6; phase 17 asks the same on a
real join, arXiv papers and their citations; phase 18 tries another kind of confidence sequence for labelling until a requirement
is met and measures the Monte Carlo error of phases 16–17; phase 19 repeats phase 17 on a second join, product reviews and
their helpful votes; phase 20 tests these results on IBM's DecideBench, against the engine built for it; phase 21
repairs the per-group intervals that phase 20 found too narrow for rare labels; phase 22 re-reads phases 16–21 against
the weighted draw and asks where per-group intervals break; phase 23 audits, blind, whether phase 16's disagreements are
the model's errors or the label's; phase 24 checks how much the numbers of phases 17–22 rest on a few reviews, a
lenient coverage line and simulation noise, and draws the sample for a second reader of phase 23.
Other experiments (entity matching, classification, query plans) are listed in [experiments/README.md](../README.md).

Every phase wrote its question, metrics, thresholds and stopping rules into [protocol/](protocol/) before any data
was collected. Results added after seeing the data are marked as post hoc.

## Summary

**Spending labels by the query (phases 16–24)**

- **Row accuracy says little about the final answer.** With 91% of the movie reviews right, Jev's share of positive
  reviews is 5.9 points low, a quarter of the movies are off by more than 10 points, and the bias differs by movie,
  critic, publication and genre (phase 16).
- **Human labels spent by the query keep the answer reliable with far fewer labels, mostly through the group key.** For
  per-group shares, picking rows by group needs 4.3–7.4× fewer labels than uniform or confidence-based sampling. The
  query's weights, thresholds and rare categories add 1.0–1.4×; only joins that repeat rows heavily gain more (1.7–13×,
  on simulated repetitions) (phase 16).
- **Another model cannot stand in for the human labels.** Second models are wrong on 64–85% of the reviews Jev gets
  wrong; used as the reference, their 95% intervals almost never cover the human truth (phase 16).
- **On a real join, label the records the join counts most.** For the citation-weighted topic shares of 20,058 arXiv
  papers, choosing papers by their citations needs 8.9–11.7× fewer labels than designs that ignore them where their
  intervals hold; per citing year, and with Kev-0.8B, those designs miss the coverage line. The citation count alone
  does almost all of it (phase 17). On a second join, 20,000 product reviews weighted by their helpful votes, the
  designs that ignore the votes miss the coverage line on both queries, covering the truth 90–92% of the time per
  category and 82–87% per review year; there the vote count alone gets within 1.2–1.4×, and the model's uncertainty
  does the rest (phase 19).
- **Whether the model errs more on the most-reused records depends on the data.** Jev gets a topic wrong on 24% of the
  uncited papers and on 37% of those cited 100 times or more; counted alone, its answers give machine learning 39% of the
  citations instead of 18% (phase 17). On the reviews its errors do not change with the votes (about 5% throughout,
  p = .64), yet its counted shares are still 0.8–4.3 points low (phase 19).
- **Labelling each group until its requirement is met pays off for a verdict, not for an estimate.** Deciding which
  movies are at least 60% positive takes a third of the labels of the best fixed budget with phase 17's confidence
  sequence, and a fifth with a betting confidence sequence, which needs 6–21% fewer labels; Jev's probabilities save
  another 12% on per-movie shares. A ±10-point share per movie or per publication still takes more labels than a fixed
  budget (phases 17–18).
- **These readings are not simulation noise.** Resampled within their own Monte Carlo error, every verdict of phases
  16, 17 and 19 holds in at least 96% of the resamples except one, which moves between "gain in validity" and "pays off",
  both in favour of the query-aware design (phases 18–19).
- **On an outside benchmark, the engine's own model-based counts rarely keep their 95% promise.** On IBM's DecideBench,
  at its engine's budget of 200 labels per atom, DecideSQL's intervals for per-group counts meet the coverage line on 10
  of 108 count queries; design-based intervals from the same labels meet it on 74–88. They fail where a group has only a
  few positives, as on the small vehicle tier. DecideSQL's point estimates still err less than the query-aware design's
  on 86 of the 108, and the HAVING answers read from its intervals are honest (phase 20).
- **Rare labels in small groups need an exact interval.** With 20% of the texts labelled, the per-group interval of
  phases 16–20 covers the worst tenth of such groups 46–86% of the time, and less as labels grow. An exact count
  wherever a group has fewer than five labelled rows of either label makes the intervals valid under all five designs
  tried, at most 6% wider under uniform sampling except at one setting (10.2%, just over the pre-registered 10%), and up
  to 1.44× at some budgets under the query-aware design (phase 21).
- **Against the weighted draw, the model's answers count more than its uncertainty.** On citations the designs that
  ignore the record's weight need 8.9–11.4× the labels of drawing by weight where their intervals hold; on helpful votes
  (two samples) they miss the coverage line. Drawn by weight but estimated from the labels alone, the answers need
  1.4–5.0×; the model's uncertainty in the design adds 1.18–1.37× on phase 19's votes, 1.30–1.80× on DecideBench's
  with three of five models, and nothing on citations. No count of labelled errors fixed in advance says where the
  per-group interval fails (phase 22).
- **By one reader's reading, many of the model's "errors" are the label's.** Read blind, the review text sides with
  Jev's answer on 35% [28–42%] of its 1,362 disagreements with the critics' scores and with the score on 22% [16–29%],
  and does not say on the rest; where Jev was confident, it sides with Jev on 76% (phase 23). A second, independent
  reader is to check 100 of the reviews (phase 24; the reading is pending).
- **The gain of drawing by weight does not rest on a few reviews, but its size does.** With every review the designs
  that ignore the votes miss the coverage line on both helpful-vote joins. Without the 10 or 1% most-voted reviews of
  each category they mostly meet it per Amazon category and on DecideBench's share, and need 1.8–6.6× the labels of
  drawing by weight (1.8–4.6× without the top 1%); per Amazon review year they still miss it. At a stricter coverage
  line (mean 94%, 10th percentile 92%) the readings on citations and Amazon votes stand; on DecideBench's
  vote-weighted share the weighted draw itself misses it with four of five models. The Monte Carlo standard error of
  every headline multiple is under 3% of its value (phase 24).
- **A second helpful-vote join, five models, the same answer for the vote-weighted share.** On 1,934 product reviews
  weighted by their helpful votes, only the query-aware design covers the vote-weighted share of 4–5 star reviews, with
  each of three IBM decision models, Jev and Kev-0.8B; the others cover 10–25%. Per review year it holds with one model
  of five (phase 20).
- **LLM labels do not replace people's.** Intervals built on the labels of 14 recorded LLM labellers, including a
  three-vendor panel, cover the answers people entered on at most 4 of the 3–9 queries per domain where they cover the
  LLM's own (phase 20).

**Open models (phases 6–14)**

- **No open model replaces Jev out of the box.** Of the five models that run on a 64 GB Mac, none passes the
  pre-registered criteria. Kev-4B, Kev-9B and Clef-flash match Jev on movie reviews, are all behind on restaurant
  aspects, and only Kev-9B matches on product matching. The gap is the probability scale: after recalibration with 200
  human labels the three are within 1.4 points of Jev. Both Laya models are far behind and were dropped (phase 6).
- **Inside DuckDB, only one local advantage holds by the pre-registered bars: asking long documents question after
  question.** Kev's server keeps the text it has read; asking the same documents another question is 43× faster on
  Kev-4B and 23× faster on Kev-0.8B, with bit-identical answers. Kev-4B's first pass is 12× slower than the Jev API and
  pays off only after a dozen questions; Kev-0.8B's first pass is only 2.2× slower, about 10× faster once cached, and
  beats unparallelised Jev from the third question.
  On short-text tables the cache is only 1.7–1.9× faster and costs a fixed 22–57 MB per cached text: Kev-0.8B can hold
  the whole 1,864-review table (then matching the Jev API's throughput); larger tables fit on neither model.
  As a semantic-SQL backend Kev-4B scores 0.803 on SemBench (Jev 0.765) at no marginal cost but 8.7× slower; Kev-0.8B is
  only 2× slower but fails the quality bar (0.664). Calibration parameters stored in a table and applied in SQL work
  and are essential for the small model (accuracy from 66–86% to 91–98%), but both models stay behind Jev on two new
  matching datasets after calibration (phase 7).
- **Do not ask a record-matching join pair by pair.** Putting a left record's 10 candidates into one request (one
  question per candidate) cuts Jev's requests and time to a tenth and input tokens to 38% with no loss in F1, and the
  judgements do not depend on candidate order. For nearly one-to-one joins one multiple-choice question raises F1 from
  90.7% to 94.0% at 22% of the tokens. Part of this is specific to Jev: the local Kev-4B is only 1.7–1.9× faster when
  packed, and its multiple choice is strongly biased towards later options (phase 8).
- **For other join predicates packing still saves money but can change the answer.** On "do these two reviews have
  opposite sentiment?" tokens and time drop to 26–33% and 2–11%, but F1 falls from 73.3% to 65.3%: moving the second
  record from the state into the question changes the answer, regardless of how many questions share a request. Verify
  per predicate before packing (phase 9).
- **Fine-tuning on public matching labels closes the gap on unseen product data, not on a new question.** Fine-tuned on
  6,000 human-labelled pairs from three other datasets, Kev-4B matches Jev's zero-shot quality on two of four held-out
  datasets (abt-buy, walmart-amazon) without forgetting; it stays behind on the hardest product set, and on dblp-acm,
  asked a publication question no training record contains, it does not improve at all. Kev-0.8B matches on one of four
  and forgets slightly on movie reviews. Trained with in-domain labels, Kev-4B's F1 is above Jev's on all four test sets.
  Neither model meets the pre-registered verdict, which needs all four (phase 10).
- **What blocked the new question was training data of one kind, not its wording.** Rewording the product question
  changes nothing. Adding 2,000 pairs of another publication dataset asked with the same question, or 1,156 pairs of
  beer, restaurants and songs with their own questions, brings Kev-4B to Jev's level on dblp-acm (F1 0.962 and 0.945,
  Jev 0.973) without forgetting (phase 11).
- **With 300 labels of your own data, Kev-4B is on par with Jev on all four matching datasets**, measured on records no
  label contains. On product data like its public training data it needs none, on the publication question about 100.
  The public-label stage matters only below that: at 300 labels the released checkpoint with the author's recipe does as
  well. On the hardest product set F1 stays below Jev's (0.701 against 0.744 at 1,000 labels) (phase 12).
- **Verdicts near a line depend on the training seed.** With two more seeds, three of phase 10's four close verdicts
  hold, but Kev-4B on amazon-google turns from below to on par (at the edge). Kev-0.8B's slight forgetting on movie
  reviews does not recur with the new seeds (phase 13). It belongs to one training draw: retrained with seed 1 through
  the padding launcher, it comes back unchanged, so the padding fix changes nothing and seed 1's record order and replay
  sample decide it (phase 14).

**Jev and LLMs (phases 0–5)**

- **It works.** Jev as a SQL function runs all 10 queries of SemBench's movie scenario with mean quality 0.765, not
  below a cheap LLM in the same framework (0.745) or three published systems (0.689–0.741).
- **Against a cheap LLM the advantage is 3× in price and 5× in speed**, not the hundreds advertised. Against the
  published systems it is 20–30×, under different conditions.
- **"Jev first, unsure rows to an LLM" (a cascade) only works for record matching.** It needs a clearly more accurate
  upper model and Jev's errors concentrated in the rows it is unsure about. Product matching satisfies both (also on a
  second dataset); on movie reviews even Opus is barely more accurate than Jev; on restaurant reviews the stronger model
  is more accurate, but Jev's probabilities cannot pick the rows to hand over.
- **Estimating counts and shares from Jev's probabilities plus a few human labels helps but misses the pre-set bar**:
  2.6× fewer labels (target 3×). An open model's output probabilities do just as well.
- **Ordering semantic predicates with Jev's statistics is not worth it.** Even a perfect order saves only 10–30% over
  the worst one, and packing the predicates into one request gets the same without statistics.
- **The two biggest wins do not depend on the model**: rewriting a pairwise semantic join as "judge each row once, then
  an ordinary join" (8,128 calls become 128), and packing several questions about the same row into one request.

## Setup and data

Run from the repository root:

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,experiments]"
./experiments/database/fetch.sh      # SemBench, Rotten Tomatoes source data, MAMS, GoEmotions, two papers; about 520 MB in experiments/database/data and refs
cp .env.example .env                 # TYPESAFE_API_KEY and OPENROUTER_API_KEY, only for re-collecting
.venv/bin/python -m pytest -q        # offline tests, no model calls
```

The exact package versions used are in [requirements.txt](requirements.txt). The experiment scripts were run on DuckDB
1.5.6, and the `experiments` extra keeps DuckDB below 2.0: DuckDB 2.0 leaves a result opened by `execute()` unfinished
until it is read to the end, which some scripts here do not do. The `kevdb` package and its tests work with 1.5 and 2.0.

Jev always goes through the official API, pinned to `jev-1.13.0`. LLMs go through OpenRouter with the provider pinned
on every route and no fallback ([src/kevdb/routes.py](../../src/kevdb/routes.py)): unpinned, six requests to one model
landed on five providers.

## SQL functions

```python
import duckdb
from kevdb import jev_backend, register
from kevdb.cli import load_dotenv

load_dotenv()
con = duckdb.connect()
register(con, "jev", jev_backend())
con.sql("""
    SELECT count(*) FROM read_csv('experiments/database/data/sembench/files/movie/data/sf_2000/Reviews.csv')
    WHERE id = 'taken_3' AND jev_noul(json_object('review', reviewText), 'Is the movie review in `review` positive?') >= 0.5
""")
```

| Function | Returns |
| --- | --- |
| `jev_noul(state, question)` | P(yes) |
| `jev_noulc(state, question, criteria JSON)` | P(yes), with criteria for what counts as yes and no |
| `jev_choice(state, question, options JSON)` | the chosen option |
| `jev_score(state, question, levels JSON)` | probability-weighted level, counted from 0 |
| `jev_nouls(state, questions JSON array)` | several yes/no questions in one request, P(yes) for each |
| `jev_match(left, candidates JSON array, question, criteria JSON)` | one block of a semantic join: one yes/no question per candidate in a single request, P(yes) for each candidate in order. That it answers like pairwise asking has only been verified on record matching (phases 8 and 9) |
| `jev_pick(left, candidates JSON array, question, "none" description)` | the same request as one multiple-choice question: position of the chosen candidate (0 if none) and its confidence. Only for joins where a left record matches at most one record (phase 8) |

Functions run per Arrow batch: identical inputs within a batch are asked once, answers go to a SQLite cache, and
failed rows return NULL and are counted. `register_cascade` registers the cascade version. Swapping the backend gives
the LLM version (`llm_backend("luna.low")`) or a local model (`open_backend("kev-4b")`, server started first).

Calibration parameters can be stored in the database like statistics (`src/kevdb/calibration.py`, phase 7):

```python
from kevdb import calibration, open_backend, register

kev = open_backend("kev-4b")
register(con, "kev", kev)
calibration.install(con, "kev", kev.model)                              # creates semantic_calibration and the macros below
calibration.fit(con, kev.model, question, criteria, "table", p, y)      # p: raw model probabilities, y: human labels (human labels only)
con.sql("SELECT count(*) FROM pairs WHERE kev_noulc_cal(state, $q, $c, 'table') >= 0.5", params={"q": question, "c": criteria})
```

`kev_noul_cal(state, question, scope)` and `kev_noulc_cal(state, question, criteria, scope)` look up the parameters by
(model, predicate, scope) and calibrate, returning the probability unchanged if none exist; the question can be a
column, so every predicate in a query uses its own parameters. `calibrated(p, model, predicate, scope)` works on any
probability column. The full reference is in [docs/sql-functions.md](../../docs/sql-functions.md).

## Results

### Phase 0: which LLM takes over the rows Jev is unsure about?

The data are the 637 Abt-Buy product pairs Jev was unsure about. The rule, fixed before the run: the cheapest route
within 3 points of Opus.

| Route | Accuracy | Cost per 1,000 calls | Median latency |
| --- | --- | --- | --- |
| Opus 5.5 (reference, measured earlier) | 86.7% | | |
| **GPT 6 Luna, low reasoning** | **84.5%** | $0.068 | 2.6 s |
| DeepSeek V4.1 Flash, low reasoning | 82.1% | $0.448 | 1.0 s |
| GPT 6 Luna, reasoning off | 81.8% | $0.041 | 1.1 s |
| Qwen 3.8 Flash, low reasoning | 81.8% | $0.283 | 4.9 s |
| DeepSeek V4.1 Flash, reasoning off | 80.2% | $0.115 | 0.4 s |
| Qwen 3.8 Flash, reasoning off | 79.0% | $0.059 | 1.3 s |
| DeepSeek V4 Pro, reasoning off / low | 75.5% / 75.4% | $0.185 / $1.71 | 1.0 / 8.3 s |
| Jev (reference) | 74.9% | | |

Only GPT 6 Luna with low reasoning qualifies; "the LLM" below means this route. Throughput: Jev 51 requests per second
at concurrency 16; Luna 13 per second at concurrency 32.

### Phase 1: the 10 queries of SemBench's movie scenario

2,000 reviews. Jev ran cold three times (median taken; the three runs barely differ), the LLM and the cascade once each.
Scoring uses SemBench's own code.

| Query | Metric | Jev | LLM | Cascade | Four published systems |
| --- | --- | --- | --- | --- | --- |
| Q1 five positive reviews | F1 | 1.000 | 1.000 | 1.000 | 0.952–1.000 |
| Q2 five positive reviews of one movie | F1 | 0.600 | 0.600 | 0.600 | 0.923–1.000 |
| Q3 count positive reviews | relative error | 0.214 | 0.214 | 0.143 | 0.357–0.571 |
| Q4 share of positive reviews | relative error | 0.214 | 0.143 | 0.143 | 0.357–0.571 |
| Q5 ten pairs with the same sentiment | F1 | 0.900 | 0.800 | 0.800 | 0.316–1.000 |
| Q6 ten pairs with opposite sentiment | F1 | 0.600 | 0.400 | 0.400 | 0.632–0.850 |
| Q7 all pairs with opposite sentiment | F1 | 0.732 | 0.769 | 0.772 | 0.202–0.695 |
| Q8 grouped counts | relative error | 0.040 | 0.000 | 0.040 | 0.081–0.323 |
| Q9 score reviews | correlation | 0.795 | 0.763 | | 0.748–0.780 |
| Q10 rank movies | correlation | 0.412 | 0.421 | | 0.404–0.438 |

| All 10 queries | Mean quality | Total time | Total cost |
| --- | --- | --- | --- |
| Jev | 0.765 | 313 s | $0.28 |
| LLM (GPT 6 Luna, low reasoning, concurrency 32) | 0.745 | 1,647 s | $0.85 |
| Published: BigQuery / LOTUS / Palimpzest | 0.741 / 0.689 / 0.721 | 401 / 1,544 / 1,400 s | $5.47 / $5.94 / $8.23 |

Mean quality follows SemBench (relative error mapped to 1 / (1 + error)). ThalamusDB did not run Q9 and Q10; on the
first 8 queries it scores 0.825 and Jev 0.805.

- **Cascade**: with the earlier thresholds (probability 0.1–0.9 counts as unsure), 18–63% of rows are escalated; time
  and cost approach the LLM-only run with no gain in quality. On the reviews Jev is unsure about, the LLM agrees with the
  human labels 63% of the time and Jev 69%.
- **Rewritten joins** (Q5r–Q7r): judging the sentiment of the 128 reviews once and then joining raises Q7's F1 from
  0.73 to 0.79; all 10 queries then take 90 s and $0.07.
- **Top-k by probability** (Q1p, Q2p, Q5p, Q6p, added after seeing Q2 at 0.6): all four LIMIT queries reach F1 1.0.

### Phase 3: semantic aggregation

15,388 distinct reviews, 81.3% labelled positive by humans. Primary analysis and success criteria are in
[protocol/p3.txt](protocol/p3.txt).

Without labels: Jev threshold count 75.4% (5.9 points off), mean of Jev's probabilities 70.0% (11.3 off), LLM on every
row 72.9% (8.4 off).

With 200 human labels (2,000 random draws each):

| Method | Error (RMSE, points) | 95% interval coverage | Labels saved vs sampling only |
| --- | --- | --- | --- |
| Sampling only | 2.73 | 95.2% | 1.0× |
| Jev probability + difference estimator (primary) | 1.72 | 94.5% | 2.5× (theory 2.62) |
| Stratified by Jev probability | 1.38 | 95.5% | 3.9× |
| LLM on every row + difference estimator | 2.18 | 94.8% | 1.6× |

- **The primary bar on labels saved (≥3×) is not met**; the coverage bar (≥90%) is.
- Share positive per movie (87 movies): calibrating Jev's probabilities with 200 labels drawn from the whole table gives
  a mean error of 3.7 points per movie; Jev used directly 5.9; the same labels spread across the movies 17.7.
- Jev asked the same 2,000 reviews twice agrees with itself on 99.45%.
- On restaurant reviews the method barely helps: the regression estimator saves 1.3×, the difference estimator is
  worse than sampling only (0.87×). The gain depends on how well the model agrees with the labels, which vanishes when
  the question's wording and the labelling guidelines diverge.

**Attribution: the gain comes from having probabilities, not from Jev**

| Source (movie data, 5,001 rows) | Per-row agreement | AUC | Labels saved | Cost per 1,000 rows | Latency |
| --- | --- | --- | --- | --- | --- |
| Jev's probability | 91.5% | 0.972 | 2.5 | $0.013 | 0.29 s |
| DeepSeek V4.1 Flash output probability, reasoning off | 91.5% | 0.975 | 2.2–2.6 | $0.060 | 0.42 s |
| DeepSeek V4 Pro output probability | 89.3% | 0.965 | 1.8–2.2 | $0.100 | 0.92 s |
| Qwen 3.8 Flash output probability | 86.7% | 0.968 | 1.9–2.1 | $0.030 | 2.16 s |
| GPT 6 Luna, yes or no only | 89.6% | | 1.5–2.0 | $0.036 | 2.49 s |

On the 21 restaurant predicates the mean AUC is 0.871 for Jev and 0.863 for DeepSeek V4.1 Flash. Both datasets agree:
an open model's output probabilities with reasoning off are as useful as Jev's; Jev's advantage is price and speed.
With reasoning on, LLM output probabilities collapse to 0 or 1 and are useless.

### Phase 4: selectivity, ordering, packing

**Selectivity** (estimated from 50 sampled rows; median factor off the truth):

| Method | Movies, 87 subsets, two predicates | Restaurant reviews, 21 predicates |
| --- | --- | --- |
| Default guess of 1/3 | 2.67 | 3.36 |
| Jev on a sample | 1.13 | 2.10 |
| Human labels on a sample (ceiling) | 1.04 | 1.31 |
| Jev on a sample, vs Jev's own pass rate | | 1.19 |

The movie data passes the stopping bar (≤2); restaurant reviews do not: when wording and labelling guidelines diverge,
Jev estimates how many rows *it* will pass, not the selectivity under the human truth. The former is enough for an
optimizer's cost estimates, not for estimating result sizes.

**Is the LLM stronger than Jev?** (restaurant reviews, 1,000 sentences × 21 predicates, one question per request):
Jev 84.0%, LLM 84.1%. The 0.1-point gap is below the pre-set 2 points, so the "escalate to the LLM and order the
predicates" experiment was not run.

**Value of ordering when only Jev executes** (all conjunctions of 2 or 3 of the 21 predicates, 1,540 queries):

| Ratio to the hindsight-best order (median) | 2 predicates | 3 predicates |
| --- | --- | --- |
| Worst order | 1.11 | 1.27 |
| Ordered by pass rates Jev estimated from 50 rows | 1.00 | 1.00 |
| Packed into one request: requests / tokens | 0.89 / 0.97 | 0.89 / 1.04 |

Jev's sample does pick the right order, but best and worst differ by only 10–30%, and packing matches it without
statistics.

**Packing** (the 21 questions about one sentence in one request):

| Model | One by one | Packed | Agreement between forms | Request latency | Cost per 1,000 sentences |
| --- | --- | --- | --- | --- | --- |
| Jev | 84.0% | 84.1% | 99.5% | 0.29 → 0.29 s | $0.284 → $0.038 |
| GPT 6 Luna, low reasoning | 84.1% | 88.0% | 94.1% | 2.27 → 3.51 s | $0.801 → $0.220 |
| DeepSeek V4.1 Flash, reasoning off | 86.5% | 88.6% | 93.4% | 0.45 → 0.76 s | $1.329 → $0.477 |

- Packed, Jev's answers and latency do not change; the whole table (3,949 sentences × 21 questions) drops from 1,561 s
  to 76 s.
- Packing is not specific to Jev. LLMs answer 21 questions at once too, and gain 2–4 points of accuracy, overtaking Jev.
- Packed, Jev is still cheapest and fastest: $0.038 per 1,000 sentences, a sixth of Luna and a twelfth of DeepSeek.
- One SQL query with three predicates (3,949 sentences, cold): one by one 117 s, 6,177 requests, $0.085; packed with
  `jev_nouls` 78 s, 3,949 requests, $0.063.

**Cascade with the packed LLM as upper model** (a replay added afterwards): handing the 30% of rows Jev is least sure
about to the LLM recovers only 43% of the gap (random choice gives 30%; the pre-set bar was 60%). On this data Jev's
probabilities cannot find the rows the LLM would fix.

### Phase 5: a truly stronger upper model

The whole remaining balance ($11.24) went to Opus 5.5 as the upper model; questions and reading rules are in
[protocol/p5.txt](protocol/p5.txt).

| Data | Upper model's accuracy vs Jev | Cascade |
| --- | --- | --- |
| Product matching, Walmart-Amazon (positive control, 2,049 pairs) | 7.5 points higher on the 214 pairs Jev is unsure about (83.6% → 91.1%) | works: F1 from 0.884 to 0.929 (95% interval +0.016 to +0.074), escalating only 10.4% of rows |
| Movie reviews (1,851) | 1.0 point higher overall (95% interval −0.1 to +1.9) | nothing to gain: below the 2-point threshold; the labels cap every model |
| Restaurant reviews (546 sentences × 21 predicates, packed) | 3.3 points higher (+2.7 to +3.9) | fails: escalating the least certain 30% recovers 36% (28–46%); the bar is 60% |

The reason is visible without any upper model: the share of Jev's errors that falls in its least certain 30% of rows.
On six matching datasets it is 91–100%, on movie reviews 80%, on restaurant predicates 67%. On the last two Jev is
confidently wrong, because the question's wording and the labelling guidelines diverge. This curve takes a few hundred
labels to draw and tells in advance whether a predicate is worth cascading.

On restaurant reviews Opus (87.1%) is not more accurate than the cheaper GPT 6 Luna (87.7%) or DeepSeek V4.1 Flash
(88.5%).

### Phase 6: can open models replace Jev as the default backend?

After Jev's release a number of open, compatible models appeared: they take the same request and return probabilities
too, but their quality numbers are all self-reported. The five that run on a 64 GB Mac (M3 Max) were put in Jev's place
unchanged and asked the questions Jev had answered before, with states and questions unchanged to the letter. Criteria
are in [protocol/p6.txt](protocol/p6.txt), the execution plan in [protocol/p6_plan.md](protocol/p6_plan.md).

| Model | Pinned version | Size | How it runs |
| --- | --- | --- | --- |
| Kev-4B | code `kev-1.0`, weights `jaredpalmer/kev-4b@v1.0` | Qwen3.5-4B with an adapter and decision head | MLX |
| Kev-9B | `jaredpalmer/kev-9b@v1.0` | Qwen3.5-9B, same approach | MLX |
| Clef-flash | `Cloudflare/clef-flash@8b2e5fd1` | 9.4B, based on Qwen3.5-9B | PyTorch on the Mac GPU, with its bundled loading code |
| Laya English (dropped) | `laya` 0.4.1 | 421M, ModernBERT-large encoder | its own server |
| Laya multilingual (dropped) | same, multilingual weights | 322M, mmBERT-base encoder | same |

Data: 5,000 movie reviews (5,001 labelled rows), 1,000 restaurant sentences × 21 predicates (one request per question)
and the 2,049 pairs of the Walmart-Amazon product-matching test set. 29,249 requests per model, all answered. A
probability ≥ 0.5 counts as yes.

**Decision rule** (fixed before collection): on one dataset a model is on par with Jev if its accuracy is at most 2
points lower, its AUC at most 0.02 lower and its Brier score at most 0.02 higher; it can replace Jev only if it is on
par on all three datasets.

**Result: none of the five replaces Jev unchanged.**

Each cell is accuracy / AUC / Brier; ✓ on par with Jev, ✗ behind.

| Source | Movie reviews | Restaurant reviews (one by one) | Product matching | Replaces Jev |
| --- | --- | --- | --- | --- |
| Jev (cached, reference) | 91.5% / 0.972 / 0.071 | 84.0% / 0.871 / 0.124 | 97.9% / 0.987 / 0.019 | |
| Jev (asked again that day, control) | 91.6% / 0.972 / 0.071 | 84.0% / 0.871 / 0.124 | 97.9% / 0.985 / 0.019 | |
| Kev-4B | 90.7% / 0.966 / 0.072 ✓ | 82.9% / 0.850 / 0.126 ✗ | 93.9% / 0.981 / 0.054 ✗ | no |
| Kev-9B | 91.6% / 0.970 / 0.063 ✓ | 79.4% / 0.841 / 0.158 ✗ | 96.5% / 0.974 / 0.032 ✓ | no |
| Clef-flash | 90.4% / 0.967 / 0.077 ✓ | 81.9% / 0.843 / 0.145 ✗ | 95.8% / 0.984 / 0.042 ✗ | no |
| DeepSeek V4.1 Flash output probability (reference) | 91.5% / 0.975 / 0.068 ✓ | 86.5% / 0.863 / 0.119 ✓ | no data | |
| No-skill baseline (always the base rate) | 82.4% / 0.500 / 0.145 | 87.5% / 0.500 / 0.096 | 90.6% / 0.500 / 0.085 | |

- **Close calls.** Kev-4B misses on restaurant reviews only by AUC: 0.021 lower against a bar of 0.02 (95% interval
  0.015–0.028), not separable from the bar; it clearly fails on product matching (4.0 points lower, interval 3.0–5.0).
  Clef-flash is 2.1 points lower in accuracy on both restaurant reviews and product matching, right at the bar. Kev-9B is
  clearly behind on restaurant reviews (4.7 points lower) and on par on product matching, with an interval crossing the
  bar.
- **Bigger is not better.** On restaurant reviews Kev-9B is 3.5 points below Kev-4B; on product matching 2.6 points above.
- **Control group.** Asking Jev every question again that day agrees with the cache on 99.5–99.8% of judgements, with a
  mean probability difference of 0.004–0.006; with that day's Jev as the reference no verdict above changes. The five
  local models asked the first 200 reviews again gave identical answers.
- By the same criteria, the only open source on par with Jev is still the output probability of an open LLM with
  reasoning off, from phases 2 and 4.

**Calibration** (equal-mass ECE, lower is better). These are the first calibration numbers for these models not
measured by their authors.

| | Movie reviews | Restaurant reviews | Product matching |
| --- | --- | --- | --- |
| Jev | 0.116 | 0.148 | 0.026 |
| Kev-4B | 0.097 | 0.148 | 0.134 |
| Kev-9B | 0.089 | 0.207 | 0.062 |
| Clef-flash | 0.100 | 0.153 | 0.115 |

On movie and restaurant reviews the three models are broadly no worse calibrated than Jev (except Kev-9B on restaurant
reviews), but there Jev itself is off, because the questions and the labelling guidelines diverge. On the cleanly
labelled product matching the gap shows: Jev 0.026, the open models 0.062–0.134. They put many non-matching pairs in the
middle: 54% of Kev-4B's rows fall between 0.1 and 0.9 with a mean probability of 0.31, while only 10% of them truly match.

**After recalibration with 200 human labels** (accuracy / Brier on the remaining rows, mean of 200 draws):

| | Movie reviews | Restaurant reviews | Product matching |
| --- | --- | --- | --- |
| Jev | 92.8% / 0.050 | 89.0% / 0.079 | 97.9% / 0.018 |
| Kev-4B | 92.1% / 0.056 | 87.6% / 0.087 | 97.2% / 0.023 |
| Kev-9B | 92.8% / 0.052 | 88.0% / 0.088 | 97.3% / 0.022 |
| Clef-flash | 92.7% / 0.054 | 87.8% / 0.092 | 97.5% / 0.020 |

The three models come within 1.4 points of Jev. They lose on the probability scale, not on ranking: their AUC was only
0.002–0.030 lower to begin with.

**Other readings.**
- Packing: with all 21 questions in one request, Jev's and Kev's judgements barely change (99.5–99.9% agreement).
  Clef-flash changes 5.4% of its judgements, for the better: accuracy from 81.9% to 85.7%, AUC from 0.843 to 0.874, Brier
  from 0.145 to 0.108, packed not below Jev (84.1% / 0.871 / 0.124). The verdict uses one-by-one results as planned.
- Error concentration: on product matching 98%, 92% and 93% of Kev-4B's, Kev-9B's and Clef-flash's errors fall in their
  own least certain 30% of rows (Jev 95%). A cascade has the same precondition for them.
- Throughput on this machine (requests per second; in brackets, share of Jev's cold run):

| | Movie reviews | Restaurant reviews (one by one) | Product matching |
| --- | --- | --- | --- |
| Jev (official API, concurrency 16) | 52 | 53 | 38 |
| Kev-4B | 8.2 (16%) | 13.1 (25%) | 4.5 (12%) |
| Kev-9B | 4.9 (9%) | 7.8 (15%) | 2.5 (7%) |
| Clef-flash | 2.5 (5%) | 2.5 (5%) | 1.7 (4%) |

  By the pre-set 10% line, Kev-4B is fast enough for batch use; Kev-9B and Clef-flash are not. The whole collection took
  7 h 48 min, of which Clef-flash took 4 h 27 min.

**What it means for `kevdb`.** The default backend should still be Jev; without it, the safer substitute on current
evidence is an open LLM's output probabilities with reasoning off. Of the local models Kev-4B comes closest: on par on
movie reviews, at the bar on restaurant reviews, fast enough, but on record matching it needs calibration with about two
hundred labels first.

**Where they lose** (post-hoc breakdown, not in the pre-registered analysis; `p6_breakdown.py`).
- On product matching all three judge non-matching pairs as matches. Of 2,049 pairs 193 truly match; false matches:
  Jev 18, Kev-4B 104, Kev-9B 54, Clef-flash 72, while all three miss fewer true matches than Jev (15–21 against 26).
  Their mean probability on non-matching pairs is 0.09–0.17, Jev's 0.04. So calibrating the scale removes most of the gap.
- On restaurant reviews Kev-9B loses on "is there a negative (or positive) opinion about aspect X": it says yes for
  26.6% and 23.6%, against 8.7% and 7.6% truly, a false-alarm rate of 22% and 19% against 12–16% for Jev and Kev-4B. On
  "is aspect X mentioned" all three are level (79–80%).
- Clef-flash one by one scores 83.3% and 83.7% on the two opinion question types and, packed, 87.8% and 88.8%, above
  Jev's 85.2% and 87.0%: only with all 21 questions in view does it tell which aspect an opinion targets. Jev and Kev give
  the same results one by one and packed.

**Precision is not the cause** (post-hoc check; `p6_precision.py`). In the experiment Kev ran as its server does by
default, in half precision, using half the memory of full precision. Asking the first few hundred rows of each dataset
again in full precision (1,020 requests): Kev-4B changes 1 judgement, Kev-9B none, with a mean probability difference
of about 0.002. Clef-flash is released in half precision only. No model had a memory cap.

**Dropped: Laya.** Both versions are far behind Jev on all three datasets and were removed from the candidates after
the experiment (no longer installed or run by default). Their numbers (accuracy / AUC / Brier):

| | Movie reviews | Restaurant reviews (one by one) | Product matching | Accuracy after recalibration |
| --- | --- | --- | --- | --- |
| Laya English | 17.6% / 0.503 / 0.824 | 76.8% / 0.759 / 0.154 | 18.8% / 0.490 / 0.469 | 82.4% / 85.4% / 90.6% |
| Laya multilingual | 47.8% / 0.865 / 0.419 | 81.3% / 0.695 / 0.139 | 9.4% / 0.494 / 0.885 | 85.2% / 85.1% / 90.6% |

The English version answers "no" to every movie review (17.6% is the share of negatives); its own documentation
states that it ignores the text on yes/no questions without criteria. The multilingual version ranks movie reviews
(AUC 0.865), but its probabilities are low across the board, so thresholding at 0.5 gives only 47.8%. On product
matching both have an AUC of about 0.49, no discrimination at all, and recalibration only brings them back to the
no-skill baseline. Their strength is speed: 42–68 requests per second, on the order of the Jev API.

Cost: Jev control group $0.43, rehearsal before the run about $0.01; local models are free.

### Phase 7: what does a local model inside DuckDB do that a cloud API cannot?

Without any cloud API, a decision model that runs locally sits behind `kevdb`. Phase 6 showed that Kev-4B is slow (8–13
requests per second against the Jev API's 52) and below Jev in raw quality, so this phase tests three things only a
local model can do, or that only pay off locally, each with a bar fixed before collection. Criteria are in
[protocol/p7.txt](protocol/p7.txt), the execution plan in [protocol/p7_plan.md](protocol/p7_plan.md). The subjects are
Kev-4B (identical to phase 6) and the smaller Kev-0.8B (`jaredpalmer/kev-0.8b@v1.0`), both on MLX in bfloat16 with the
server in a sandbox, on an M3 Max with 64 GB. Data, questions, analysis and bars are identical for both models.

| | Test | Bar fixed beforehand | Kev-4B | Kev-0.8B |
| --- | --- | --- | --- | --- |
| A | Semantic-SQL backend on SemBench's 10 movie queries | qualifying: mean quality not below the cheap LLM (0.745). Wonder: not below Jev (0.765) and total time not above the cheap LLM (1,647 s) | qualifies (0.803), no wonder (2,725 s) | does not qualify (0.664; 613 s) |
| B | The server keeps the text it has read; ask the same long documents another question | later questions at least 3× faster, at least 99.5% identical judgements, cache within the memory budget | **wonder**: 43.3× faster, 100% identical, 9.1 GB | **wonder**: 22.9× faster, 100% identical, 3.4 GB |
| B | The same on whole short-text tables | at least 2× faster, identical judgements, both whole tables within the budget | fails: 1.76× and 1.90×; neither table fits | fails: 1.65× and 1.75×; the movie table fits, the restaurant table does not |
| C | Per-predicate calibration parameters fitted on 200 human labels, stored in a table, applied in SQL | on par with Jev after calibration on three matching datasets Kev never answered, with at least one behind before | fails: two still behind after calibration | fails: two still behind after calibration |

Two properties need no test: no marginal cost per request, and the data never leaves the machine (the server has no
network access).

**A: semantic-SQL benchmark.** Queries and questions identical to phase 1, server at factory settings, every query cold,
scored with SemBench's own code. 16,940 requests per model, all answered.

| Query | Metric | Kev-4B | Kev-0.8B | Jev | LLM | Time (s): Kev-4B | Kev-0.8B | Jev | LLM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q1 five positive reviews | F1 | 1.000 | 1.000 | 1.000 | 1.000 | 225 | 51 | 35 | 153 |
| Q2 five positive reviews of one movie | F1 | 0.600 | 0.800 | 0.600 | 0.600 | 14 | 3 | 2 | 11 |
| Q3 count positive reviews | relative error | 0.071 | 1.071 | 0.214 | 0.214 | 15 | 3 | 3 | 11 |
| Q4 share of positive reviews | relative error | 0.071 | 1.071 | 0.214 | 0.143 | 15 | 3 | 2 | 11 |
| Q5 ten pairs with the same sentiment | F1 | 1.000 | 1.000 | 0.900 | 0.800 | 346 | 77 | 38 | 197 |
| Q6 ten pairs with opposite sentiment | F1 | 1.000 | 0.500 | 0.600 | 0.400 | 350 | 76 | 38 | 217 |
| Q7 all pairs with opposite sentiment | F1 | 0.530 | 0.666 | 0.732 | 0.769 | 1,412 | 323 | 154 | 820 |
| Q8 grouped counts | relative error | 0.121 | 0.526 | 0.040 | 0.000 | 15 | 4 | 3 | 16 |
| Q9 score reviews | correlation | 0.742 | 0.700 | 0.795 | 0.763 | 22 | 5 | 3 | 13 |
| Q10 rank movies | correlation | 0.396 | 0.358 | 0.412 | 0.421 | 312 | 68 | 36 | 198 |

| All 10 queries | Mean quality | Total time | Total cost |
| --- | --- | --- | --- |
| Kev-4B (local) | 0.803 | 2,725 s | no marginal cost |
| Kev-0.8B (local) | 0.664 | 613 s | no marginal cost |
| Jev | 0.765 | 313 s | $0.28 |
| LLM (GPT 6 Luna, low reasoning) | 0.745 | 1,647 s | $0.85 |

- Kev-4B's 0.038 lead over Jev comes mainly from Q6 (1.0 vs 0.6), Q3 and Q4. LIMIT queries look at only 10 rows, so one
  row moves F1 by 0.1 and the gap is within that granularity; on Q7 (all pairs, no LIMIT) it is clearly lower. It takes
  8.7× Jev's time and 1.65× the cheap LLM's; the three pairwise queries (12,224 requests) account for 2,108 s.
- Kev-0.8B is 4.4× faster than Kev-4B, at 2× Jev's time and 0.37× the cheap LLM's, but fails the qualifying bar: on the
  two counting queries its relative error is 1.07 because it judges far too many reviews positive. This is a scale
  problem (see C).
- With the joins rewritten ("judge each review once, then an ordinary join"): Kev-4B 0.761 in 667 s; Kev-0.8B 0.725 in
  148 s; Jev 0.771 in 90 s; LLM 0.745 in 456 s.
- The same 10 queries with the server's cache opened to the memory budget. Kev-4B's budget of 600 entries cannot hold the
  whole table: 609 s, only 9% faster, 18% hit rate, no change on the two queries scanning all 1,864 reviews. Kev-0.8B's
  budget of 1,900 entries holds the whole table: 107 s, 1.39× faster, 60% hit rate, every query after the first 1.7–2.2×
  faster, close to Jev's 90 s in total. Both models' result sets are identical to the factory-setting runs.

**B: prefix cache.** Kev's server has this cache built in and keeps 4 texts by default; here the environment variable
`KEV_PREFIX_CACHE` opens it wide enough for a whole dataset. Each of three arms (cache off, whole-table cache, factory
setting) runs against a freshly started server, asking the same rows one question after another at concurrency 1; off
and on run 3 times each, interleaved, and medians are reported. The long documents join one movie's reviews into one
text (at most 24,000 characters, 40 documents, movies outside SemBench); the three questions are phase 1's, rewritten
for a group of reviews. The memory budget follows "use as much memory as possible": each model probed on made-up rows
the largest cache that causes no paging, and took 90% of it — Kev-4B 600 entries, 34.3 GB; Kev-0.8B 1,900 entries,
41.2 GB. That fixed the short-text sizes: Kev-4B takes the first 580 movie reviews and the first 580 restaurant
sentences; Kev-0.8B the whole movie table (1,864) and the first 1,880 restaurant sentences.

Time per row from question 2 on (seconds) and speed-up:

| Data | Tokens per request | Kev-4B off | whole-table cache | speed-up | Kev-0.8B off | whole-table cache | speed-up |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Movie reviews | 54–55 | 0.131 | 0.075 | 1.76 | 0.032 | 0.020 | 1.65 |
| Restaurant reviews | 56 | 0.116 | 0.061 | 1.90 | 0.030 | 0.017 | 1.75 |
| Long-document prefixes, 1,500 characters | 351 | 0.343 | 0.084 | 4.07 | 0.069 | 0.023 | 2.97 |
| 3,000 characters | 711 | 0.566 | 0.085 | 6.68 | 0.116 | 0.024 | 4.86 |
| 6,000 characters | 1,428 | 1.058 | 0.087 | 12.2 | 0.205 | 0.025 | 8.13 |
| 12,000 characters | 2,862 | 2.081 | 0.092 | 22.5 | 0.383 | 0.029 | 13.3 |
| Long documents (40) | 5,768 | 4.470 | 0.103 | 43.3 | 0.818 | 0.036 | 22.9 |

- **With a cache hit, time hardly depends on text length** (Kev-4B 0.06–0.10 s per row, Kev-0.8B 0.02–0.04 s), so the
  longer the text, the more is saved.
- **Answers do not change**: for both models and all 7 datasets, cached answers are bit-identical to the cache-off ones;
  repeated runs of an arm are bit-identical too.
- **The mechanism checks out**: with the whole-table cache, question 1 misses everywhere and every later question hits;
  with the cache off nothing hits. The factory setting (4 entries) never hits in this "whole batch, next question"
  pattern and is as slow as cache off.
- **Building the cache costs almost nothing**: question 1 is 0–5% slower than with the cache off (one Kev-4B stratum
  9.8%).
- **Memory is the hard limit.** Each cached text costs Kev-4B 56.9 MB plus 31.1 KB per token, and Kev-0.8B 21.7 MB plus
  11.7 KB per token (R² 0.9997 and 0.9999). The fixed part comes from the model architecture, however short the text.

  | Memory for a whole table's cache | Kev-4B (budget 34.3 GB) | Kev-0.8B (budget 41.2 GB) |
  | --- | --- | --- |
  | Movie reviews, 1,864 | 107 GB, does not fit | 40.7 GB, fits: the whole table was actually run, the server used 43.5 GB, no out-of-memory |
  | Restaurant reviews, 3,949 | 226 GB, does not fit | 86 GB, does not fit |
  | Long documents, 40 | 9.1 GB | 3.4 GB |

- **With the whole movie table cached** (Kev-0.8B), from question 2 on it answers 51 rows per second, level with the
  Jev API's 52 requests per second; 31 with the cache off. Kev-4B with cache hits does 13 rows per second.
- **Against packing**: when all questions are known in advance they can be packed into one request. Kev-4B packed takes
  233 s for movie reviews (4 questions), 97 s for restaurants (3) and 183 s for long documents (3); one by one with the
  cache 200, 139 and 176 s, without it 297, 202 and 524 s. Kev-0.8B packed 142, 73 and 37 s; cached one by one 166, 122
  and 34 s; uncached 236, 168 and 97 s. The cache makes questions added one at a time afterwards about as cheap as
  packing them in advance.
- **Timing noise**: Kev-4B's passes differ by at most 8%. Kev-0.8B's three main datasets differ by 20–30% between passes,
  above the pre-set 15%: its whole-table cache took 43.5 GB, and one pass started with only 43 GB of system memory free.
  Medians are used; per pass the speed-ups are 1.62–1.69 (movie), 1.75–2.08 (restaurants) and 19.6–22.9 (long
  documents), so the verdict is unaffected.
- The long-document answers are meaningful (reference reading, 40 documents): "are most reviews positive?" accuracy and
  AUC Kev-4B 87.5% and 0.965, Kev-0.8B 92.5% and 0.993; rank correlation of the score with the share of positive reviews
  0.960 and 0.932. The longest request has 6,520 tokens, within the 8,192 both models were validated on.

The same 40 long documents and three questions through the official Jev API (concurrency 1; the only paid step of this
phase):

| | Jev | Kev-4B off | Kev-4B cache hit | Kev-0.8B off | Kev-0.8B cache hit |
| --- | --- | --- | --- | --- | --- |
| Time per document and question (median) | 0.34–0.37 s | 4.2–4.5 s | 0.08–0.12 s | 0.78–0.85 s | 0.03–0.04 s |
| One question over 40 documents | 16 s, $0.010 | 166–180 s | 3.2–5.0 s | 31–34 s | 1.3–1.6 s |
| All three questions | 49 s, $0.031 | 524 s | 176 s | 97 s | 34 s |
| Accuracy / AUC / rank correlation | 95.0% / 0.995 / 0.958 | 87.5% / 0.965 / 0.960 | same | 92.5% / 0.993 / 0.932 | same |

A cloud API has no "already read" text to reuse: every question re-sends and re-bills the whole document.
- Kev-4B: with cache hits each request is 3–4.5× faster than Jev, but the first pass is 12× slower. Post-hoc arithmetic:
  the same documents must be asked 14 questions before the cumulative time drops below unparallelised Jev.
- Kev-0.8B: the first pass is only 2.2× slower than Jev and cache hits are about 10× faster. The three questions take
  34 s in total, already below Jev's 49 s (post-hoc arithmetic: level at question 2, ahead from question 3). On these
  three questions its answers are close to Jev's in quality.
- The Jev API supports concurrency; this measures single requests at concurrency 1, and Jev's total time shrinks with
  concurrency.

So this advantage applies when texts are long, the same texts are asked question after question, and the data must not
leave the machine or should not be billed per token.

**C: calibration parameters in the database.** The table `semantic_calibration` stores two numbers per (model,
predicate, scope), and `kev_noulc_cal(...)` looks them up and calibrates. Each dataset is fitted on a fixed set of 200
human-labelled validation pairs and evaluated on the test split; the rule is phase 6's (accuracy at most 2 points below
Jev, AUC at most 0.02 below, Brier at most 0.02 above). Each cell is accuracy / AUC / Brier / F1; ✓ on par with Jev.

| Test set | Jev | Kev-4B raw | + this table's parameters | + walmart-amazon's parameters |
| --- | --- | --- | --- | --- |
| abt-buy (new) | 98.0% / 0.996 / 0.014 / 0.910 | 96.2% / 0.993 / 0.034 / 0.844 ✓ | 97.0% / 0.993 / 0.021 / 0.853 ✓ | 97.1% / 0.993 / 0.021 / 0.870 ✓ |
| amazon-google (new) | 92.1% / 0.961 / 0.057 / 0.695 | 85.2% / 0.937 / 0.117 / 0.557 ✗ | 90.7% / 0.937 / 0.062 / 0.283 ✗ | 91.3% / 0.937 / 0.065 / 0.635 ✗ |
| dblp-acm (new, another question) | 99.0% / 0.999 / 0.009 / 0.973 | 92.0% / 0.985 / 0.045 / 0.742 ✗ | 92.2% / 0.985 / 0.045 / 0.750 ✗ | no parameters for this question, returned unchanged |
| walmart-amazon (seen in phase 6) | 97.9% / 0.987 / 0.019 / 0.884 | 93.9% / 0.981 / 0.054 / 0.733 ✗ | 97.4% / 0.981 / 0.022 / 0.856 ✓ | same |

| Test set | Jev | Kev-0.8B raw | + this table's parameters | + walmart-amazon's parameters |
| --- | --- | --- | --- | --- |
| abt-buy | 98.0% / 0.996 / 0.014 / 0.910 | 70.3% / 0.974 / 0.202 / 0.418 ✗ | 94.8% / 0.974 / 0.037 / 0.728 ✗ | 94.2% / 0.974 / 0.041 / 0.663 ✗ |
| amazon-google | 92.1% / 0.961 / 0.057 / 0.695 | 66.9% / 0.923 / 0.216 / 0.373 ✗ | 91.2% / 0.923 / 0.062 / 0.309 ✗ | 92.0% / 0.923 / 0.060 / 0.476 ✗ |
| dblp-acm (another question) | 99.0% / 0.999 / 0.009 / 0.973 | 85.7% / 0.995 / 0.150 / 0.716 ✗ | 97.9% / 0.995 / 0.017 / 0.944 ✓ | no parameters for this question, returned unchanged |
| walmart-amazon | 97.9% / 0.987 / 0.019 / 0.884 | 66.0% / 0.960 / 0.219 / 0.350 ✗ | 95.6% / 0.960 / 0.034 / 0.720 ✗ | same |

- Kev-4B: on abt-buy it is on par raw, and calibration helps a little. On amazon-google calibration adds 5.5 points of
  accuracy and halves Brier, but its AUC is 0.024 below Jev (bar 0.02, interval crossing it); calibration does not change
  ranking, so by the rule it stays behind. Thresholded at 0.5, recall also drops to 17.9% and F1 from 0.557 to 0.283
  (those parameters were fitted on only 15 matching labels). On dblp-acm calibration barely helps: its errors in paper
  matching are misses (recall 64%), not a scale problem. On walmart-amazon phase 6's finding is reproduced (93.9% →
  97.4%), and this run's answers are bit-identical to those collected in phase 6.
- Kev-0.8B: raw, it is unusable for matching; it calls most pairs a match (recall 96–100%, precision 21–56%), for 66–86%
  accuracy. Calibration on 200 labels adds 12–30 points, to 91–98%, and cuts Brier from about 0.2 to 0.02–0.06. On
  dblp-acm it is on par with Jev after calibration (97.9% vs 99.0%), above calibrated Kev-4B's 92.2%. The other three
  stay behind: abt-buy 3.2 points lower in accuracy, amazon-google 0.038 lower in AUC, walmart-amazon at the bar on all
  three metrics.
- So for the small model calibration is not optional but a precondition for use; for both models, however, calibration
  cannot lift data with insufficient ranking to Jev's level, and F1 at 0.5 is not guaranteed to improve.
- Labels needed: on the datasets that reach Jev after calibration, 100 labels suffice (on par in 98–100% of 200 draws);
  with 25 labels 39–69%.
- The calibrated probabilities computed in SQL are identical to those computed in Python with the same parameters.
- Replaying phase 6's data (Kev-4B, already seen, not a new test): movie reviews 90.7% → 92.4%, ECE 0.097 → 0.016;
  restaurant reviews with one parameter set per predicate 82.9% → 91.6%, with one set shared by all 87.6%. Per-predicate
  parameters are clearly better.

**What it means for `kevdb`.**
- The default backend should still be Jev.
- A local model is worth it for long texts asked question after question, or when data must not leave the machine. Then
  start the server with `KEV_PREFIX_CACHE` set to what fits in memory; the factory 4 entries do nothing for table scans.
  For quality choose Kev-4B; for speed Kev-0.8B, which beats unparallelised Jev on long documents from the third
  question, provided the questions suit it and it is calibrated on human labels first.
- It is not a "semantic index" for arbitrary tables: a fixed 22–57 MB per row makes it a hot cache of a few hundred to
  two thousand rows. Kev-0.8B holds the whole 1,864-review table and then matches the Jev API's throughput; larger
  tables do not fit.
- The calibration table and macros work for any backend that returns probabilities. They fix the scale, not the ranking.

Cost: Jev's long-document reference $0.031, its rehearsal $0.003; local models are free (electricity and hardware not
counted).

### Phase 8: semantic joins, one request per pair or one request per left record?

A semantic join first uses plain SQL to find k candidates for each left record, then asks the model. Earlier
([experiments/table_match/](../table_match/README.md)) each candidate pair was one request. This phase tests three ways
to put a left record's k candidates into one request, each with bars fixed before collection. Criteria are in
[protocol/p8.txt](protocol/p8.txt).

| Form | State | Questions |
| --- | --- | --- |
| pairwise (baseline) | both records | one yes/no question |
| Q | the left record | k yes/no questions, each containing one candidate. The JEVDB paper calls this the star layout; it reports no quality, token or order tests for it |
| S | the left record and k candidates | k yes/no questions, each pointing at one candidate in the state |
| C | the left record | one multiple-choice question with the k candidates plus "none of them". At most one per left record, so only run on the nearly one-to-one abt-buy |

The data are the two raw tables of the table-matching experiment with their complete human mapping; candidates are the
top 10 found then by full-text search, with the same question: abt-buy (1,081 × 1,092 products, 1,097 true matches) and
dblp-scholar (2,616 × 64,263 publications, 5,347 true matches, a left record often has several). Jev runs the whole
tables; the local Kev-4B a fixed subset of 400 left records. Candidates appear in three orders: hash-shuffled (primary),
search rank, and reversed rank.

**Bars**: quality = packed F1 at most 1.0 point below pairwise; cost = input tokens and time on the subset both at most
50% of pairwise; order = pairwise agreement between the orders at least 99.0% and F1 within 1.0 point. A form holds only
if all three pass on every dataset it applies to.

**Result: on Jev, Q and C hold and S does not; on Kev-4B none holds.**

Jev, whole tables, end-to-end precision / recall / F1 (in brackets the 95% interval of the F1 difference from pairwise):

| Form | abt-buy | dblp-scholar | Input tokens (pairwise = 100%) | Time | Agreement across orders (lowest) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| pairwise | 90.0% / 91.4% / 90.7% | 88.5% / 93.0% / 90.7% | 100% | 100% | | |
| Q | 95.8% / 87.7% / 91.6% (−0.2 to +2.0) | 91.4% / 90.7% / 91.1% (−0.0 to +0.7) | 38% | 10–11% | 99.77% / 99.80% | holds |
| S | 96.1% / 89.3% / 92.6% (+0.8 to +3.0) | 93.9% / 87.8% / 90.8% (−0.5 to +0.7) | 38% | 10–11% | 99.60% / 97.90% | fails: varies with order on dblp-scholar |
| C | 98.5% / 90.0% / 94.0% (+2.0 to +4.7) | not applicable | 22% | 10% | 99.75% | holds |

- **A tenth of the requests and a tenth of the time.** Jev's latency per request does not depend on the number of
  candidates: 0.31–0.34 s with 1, 5, 10, 20 or 40. On the subset, pairwise takes 83 s for 3,954 requests; packed, 8–9 s
  for 400.
- **Tokens drop to 38% (Q) and 22% (C).** Whole tables: abt-buy pairwise $0.245 and 210 s, Q $0.094 and 24 s, C $0.054 and
  22 s; dblp-scholar pairwise $0.507 and 517 s, Q $0.195 and 55 s. For the same pairwise request Jev bills about 300 more
  tokens than Kev-4B (539 vs 241, 463 vs 160), a fixed cost per request that packing spreads out.
- **No loss in quality.** Q agrees with pairwise on 98.6–98.9% of judgements; the F1 difference is not separable from
  zero. Packed, precision rises and recall dips slightly.
- **Candidates in the questions (Q) do not depend on order; candidates in the state (S) do.** Q's three orders agree on
  99.8% pairwise, which is Jev's own repeat agreement; S only 97.9% on dblp-scholar, with F1 between 88.4% and 90.1%.
  Adding candidates behaves the same: going from 5 to 40 candidates leaves 99.75–100% of the top-5 judgements unchanged
  for Q and 99.25–100% for S.
- **Jev's multiple choice has no position bias.** With shuffled order it is right on 91.9% when the true match is in the
  first 3 positions and 95.3% when in the last 3; F1 is 94.7%, 95.2% and 95.2% across the three orders. 81% of choices
  have confidence ≥ 0.9 and are right 99.1% of the time, the rest only 64%, which allows routing.
- **Cascading still works after packing.** In every form 95–99% of wrong judgements fall in the least certain 30% of
  candidate pairs.
- Control: that day's fresh pairwise answers agree with the cached ones of 5 October on 99.97% and 99.80%.

Kev-4B, subset (400 left records), F1 (in brackets the 95% interval of the difference from its own pairwise F1):

| Form | abt-buy | dblp-scholar | Input tokens | Time | Agreement across orders (lowest) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| pairwise | 85.6% | 88.5% | 100% | 100% | | |
| Q | 91.4% (+3.4 to +8.3) | 90.0% (−0.1 to +3.2) | 62% / 73% | 53% / 59% | 100% / 100% | fails: only the cost bar |
| S | 86.9% (−0.9 to +3.7) | 83.2% (−7.0 to −3.4) | 62% / 74% | 47% / 55% | 98.34% / 93.90% | fails |
| C | 87.9% (−1.1 to +5.5) | not applicable | 29% | 23% | 96.03% | fails: varies strongly with order |

- **Q's judgements do not depend on order at all, and quality beats pairwise** (on abt-buy precision rises from 77.9% to
  90.5%), but it is only 1.7–1.9× faster: a local model's time follows its tokens, with no fixed per-request part to save.
- **Kev-4B's multiple choice favours later options.** Ordered by search rank (true matches mostly early) F1 is only
  73.5%, reversed 92.3%, shuffled 87.9%; with the true match in the first 3 positions it is right 69.4% of the time, in
  the last 3 94.3%. None of its confidences reaches 0.9.

**Post-hoc analysis** (added after seeing the results, [p8_posthoc.py](p8_posthoc.py)):
- How much of the multiple choice's gain comes from the "a left record matches at most one" constraint? Applied directly
  to pairwise probabilities (keep each left record's highest candidate if at least 0.5), Jev on abt-buy goes from 90.7%
  to 92.8% against the multiple choice's 94.0%, still 1.2 points higher (interval 0.3–2.1). So about 60% of the multiple
  choice's 3.4-point gain comes from the constraint, which works for any model that returns probabilities.
- The constraint helps Kev-4B even more: pairwise from 85.6% to 93.7%, S from 86.9% to 95.7%, above its own multiple
  choice (87.9%) and level with Jev's multiple choice on the same subset (94.7%). Phase 6 found that Kev loses on scale,
  not ranking; here the one-to-one structure sidesteps the scale problem without any labels.
- Averaging Kev-4B's multiple-choice probabilities over several orders before choosing: 90.5–90.6%, between the worst
  and best single order, at 2–3× the requests. The yes/no form with the constraint above is better.

**SQL.** The two forms that hold became SQL functions (`jev_match`, `jev_pick`, see the table above). The whole abt-buy
join is one DuckDB statement ([p8_demo.py](p8_demo.py)): replayed from this phase's cache it produces exactly the
collection script's matches; asked fresh it takes 26.9 s, 1,081 requests and $0.054, F1 94.1%, 7 pairs different from the
collection run, which is Jev's own variation between two answers.

**What it means for `kevdb`.** After blocking, do not ask a semantic join pair by pair on Jev: use `jev_match` in
general and `jev_pick` for nearly one-to-one joins. Put the candidates in the questions, not all into the state. On the
local Kev-4B use `kev_match` and, for one-to-one joins, take each left record's highest probability in SQL; do not use
`kev_pick`. All of this holds for record matching only: for another predicate, packing can change the answer (phase 9).

Cost: Jev collection $1.214, two rehearsals $0.021, the fresh SQL run $0.054; local models are free. The whole collection
took 1 h 56 min, of which Kev-4B took 1 h 43 min.

### Phase 9: does packing carry over to joins other than record matching?

Both datasets of phase 8 are record matching. This phase applies the same three bars to another predicate: "do the two
reviews have the same sentiment?" and "...opposite sentiment?" from the three pairwise queries of SemBench's movie
scenario (Q5–Q7). Criteria are in [protocol/p9.txt](protocol/p9.txt).

The data are the 128 reviews of the movie those queries use (66 labelled positive, 62 negative) and all 8,128 pairs, with
the truth derived from the two reviews' labels as in SemBench's reference answers. The questions are phase 1's verbatim.
Pairwise means phase 1's requests, all asked again that day; packed means phase 8's Q: only the first review in the
state, one yes/no question per partner, inside the question. Each review is paired with every later review, k per
request, with k = 10, 40 or 127 (127 means one request per review), in the same three orders. Jev runs both questions;
the local Kev-4B only "opposite", k = 10 and two orders. The bars are phase 8's, with quality as F1 over all pairs.

**Result: no k holds; phase 8's conclusion does not carry over to this predicate. Savings remain, but Jev's answer to
"opposite" changes.**

Jev, F1 over all 8,128 pairs (in brackets the 95% interval of the difference from pairwise, resampling reviews):

| Form | "same" | "opposite" | Input tokens | Time | Median latency per request |
| --- | --- | --- | --- | --- | --- |
| pairwise | 77.1% | 73.3% | 100% | 100% (168 s) | 0.30 s |
| Q, k = 10 | 78.2% (−0.9 to +3.1) | 65.3% (−12.1 to −4.2) | 33% | 11% | 0.31 s |
| Q, k = 40 | 78.1% (−0.9 to +2.9) | 65.5% (−12.0 to −4.0) | 27% | 4% | 0.32–0.36 s |
| Q, k = 127 | 78.2% (−0.9 to +3.1) | 65.3% (−12.2 to −4.3) | 26% | 2–3% | 0.36–0.46 s |
| reference: phase 1's rewrite, 128 requests | 79.1% | 79.2% | 1.3% | | |

- **Savings remain and grow with the block size.** Jev accepts 127 questions in one request; median latency rises only
  from 0.30 s to 0.36–0.46 s, and all 8,128 pairs are answered in about 4 seconds.
- **On "opposite", packing costs 8 points of F1.** Recall drops from 65.8% to 52.7%, and only 87.5% of judgements agree
  with pairwise, against 98.6–98.9% for record matching in phase 8. "Same" does not drop and agrees on 92.6%.
- **Block size and order do not matter.** The three values of k give the same F1; across orders 98.1–98.7% of
  judgements agree, the same level as asking one request twice (98.1–98.8%).
- **The order bar fails literally, but that shows no order effect.** The 99.0% bar came from Jev's repeat agreement on
  earlier tasks (99.45–99.8%); on these two questions Jev agrees with itself on only 98.1–98.8%, below the bar. The
  verdict rests on the quality bar.
- **Kev-4B drops more**: "opposite" F1 from 53.0% to 38.0% (−20.7 to −9.6), tokens 71%, time 65%, 99.98% agreement across
  orders.
- SemBench's own scoring code gives the same F1 for Q7: pairwise 0.733, packed 0.653–0.655.
- Control: that day's pairwise answers agree with phase 1's cache on 98.6%; Kev-4B's 672 re-asked pairs agree with phase 7
  on 100%.

**Post-hoc analysis** (added after seeing the results, with two extra sets of questions; [p9_posthoc.py](p9_posthoc.py)):
- **The answer changes because the second review moves from the state into the question, not because of packing.** A
  request with a single partner (k = 1) scores 65.5% F1, agrees with k = 10 on 98.7% and with pairwise on only 87.8%. At
  k = 1 this form saves nothing (tokens and time 101% of pairwise).
- **Direction of the shift**: with the second review in the question, Jev says "opposite" less often (30.8% of pairs vs
  39.9% pairwise and 50.3% in truth); "same" barely moves (48.0% vs 47.6%). Its answers also agree less with what the two
  reviews' own sentiments imply (77.0% vs 87.5% pairwise).

**What it means for `kevdb`.** `jev_match` always saves requests and tokens; "answers like pairwise asking" holds for
record matching only, and another predicate must be verified first. Verification needs no labels: ask a few hundred
pairs both ways and do not pack if agreement falls short of asking the same request twice. Predicates like this one,
which decompose into per-row judgements, should be rewritten (phase 1): 128 requests, F1 79%, more accurate than any
pairwise form.

Cost: Jev collection $1.004, the probe and two rehearsals $0.066, post-hoc questions $0.235; local models are free. The
whole collection took 40 min, of which Kev-4B took 31 min.

### Phase 10: does fine-tuning on public matching data bring Kev to Jev's zero-shot level?

Phases 6 and 7 found the largest gap between the open models and Jev on record matching, partly in the ranking, which
calibration cannot change, and Kev's training data contain no record pairs. This phase asks: after Kev has seen
human-labelled matching pairs from other sources, is it as good as Jev's zero-shot answers on a matching dataset it has
never seen? Criteria: [protocol/p10.txt](protocol/p10.txt), frozen before any real pair was used, with the execution
record at its end; runbook: [protocol/p10_plan.md](protocol/p10_plan.md).

Four Magellan datasets, leave one out: abt-buy, amazon-google and walmart-amazon (products) and dblp-acm (publications).
For each held-out dataset D, the model is fine-tuned on 2,000 human-labelled pairs from the training split of each of
the other three (6,000 pairs, plus 2,000 replayed records of Kev's own training set against forgetting) and tested on
D's full test split ("loo-D"); a fifth arm trains on all four datasets as an in-domain reference. Kev-4B and Kev-0.8B
continue from their released v1.0 checkpoints with the settings of their own last fine-tuning stage (LoRA, learning rate
2e-5, one epoch, one seed), on one Mac. Each checkpoint gets one temperature, fitted on 200 validation labels per training
dataset and never on D. The line (T) is phase 6's rule against Jev's zero-shot answers on D: accuracy at most 2 points
below, AUC at most 0.02 below, Brier at most 0.02 above. The guard (G): accuracy on movie reviews, restaurant aspects
and Kev's own development set at most 2 points below the released checkpoint. A model passes only if all four held-out
datasets meet T with G met. Only the benchmarks' human labels were used; no output of Jev was used for training,
calibration or thresholds.

**Result: neither model reaches Jev's zero-shot level on all four unseen datasets. Kev-4B does on two (abt-buy,
walmart-amazon), Kev-0.8B on one (walmart-amazon).**

Accuracy / AUC / Brier / F1 on the held-out dataset's full test split (released = the v1.0 checkpoint as shipped,
fine-tuned = loo-D with its temperature; "n.s." = the interval of the difference contains the line):

| Held out | Jev, zero-shot | Kev-4B released | Kev-4B fine-tuned | Kev-0.8B released | Kev-0.8B fine-tuned |
| --- | --- | --- | --- | --- | --- |
| abt-buy | 98.0% / 0.996 / 0.014 / 0.910 | 96.2% / 0.993 / 0.034 / 0.844 | **97.9% / 0.994 / 0.017 / 0.902: on par** | 70.3% / 0.974 / 0.202 / 0.418 | 94.4% / 0.984 / 0.045 / 0.665: below (accuracy, Brier) |
| amazon-google | 92.1% / 0.961 / 0.057 / 0.695 | 85.2% / 0.937 / 0.117 / 0.557 | 89.9% / 0.951 / 0.085 / 0.644: below (accuracy −2.2, n.s.; Brier) | 66.9% / 0.923 / 0.216 / 0.373 | 91.6% / 0.940 / 0.065 / 0.635: below (AUC −0.021, n.s.) |
| walmart-amazon | 97.9% / 0.987 / 0.019 / 0.884 | 93.9% / 0.981 / 0.054 / 0.733 | **97.9% / 0.987 / 0.017 / 0.882: on par** | 66.0% / 0.960 / 0.219 / 0.350 | **97.0% / 0.973 / 0.024 / 0.840: on par** |
| dblp-acm | 99.0% / 0.999 / 0.009 / 0.973 | 92.0% / 0.985 / 0.045 / 0.742 | 92.2% / 0.990 / 0.060 / 0.742: below (accuracy, Brier) | 85.7% / 0.995 / 0.150 / 0.716 | 97.7% / 0.993 / 0.018 / 0.940: meets T, fails G |

- **Fine-tuning helps on every product dataset, for both models.** F1 rises by 0.06–0.15 for Kev-4B and 0.25–0.49 for
  Kev-0.8B, every interval above zero. Most of the gain is fewer false matches: Kev-4B on walmart-amazon goes from 104
  to 16 (Jev 18).
- **A new question does not transfer for Kev-4B.** dblp-acm is asked the publication question, which no training record
  contains. Kev-4B's F1 there is unchanged (0.742 before and after; difference −0.001, −0.013 to +0.011), and it still
  misses most of the matches it missed before (167, released 159, Jev 1). Kev-0.8B, starting much lower, rises from
  0.716 to 0.940 and meets T, but fails the guard.
- **Forgetting is absent for Kev-4B and slight for Kev-0.8B.** Kev-4B passes the guard on every checkpoint (largest drop
  1.3 points, on Kev's own development set). Kev-0.8B loses 2.0–2.4 points on movie reviews in every fine-tuned
  checkpoint (walmart-amazon passes at exactly −2.0, by one judgement of 1,001), while restaurant aspects gain 1.9–3.7
  points and its own development set stays within 0.5.
- **The temperature matters little.** The fitted temperatures are 1.3–1.8 (slightly softer), lowering Brier by at most
  0.009 against the raw probabilities. A temperature fitted the same way on the released checkpoint stays far from the
  fine-tuned Brier on the product datasets (Kev-4B walmart-amazon 0.045 against 0.017); on dblp-acm it is better than
  Kev-4B's fine-tuned checkpoint (0.051 against 0.060).
- **With in-domain labels, Kev-4B's F1 is above Jev's on all four test sets** (the all arm: abt-buy 0.926 vs 0.910,
  amazon-google 0.749 vs 0.695, walmart-amazon 0.895 vs 0.884, dblp-acm 0.977 vs 0.973), and above Ditto's published F1
  on abt-buy and walmart-amazon (0.893, 0.868). Kev-0.8B's all arm is level with Jev (0.712–0.982). Not like for like:
  56–93% of these test pairs have both records in the training split, and Ditto trains one model per dataset on all its
  training pairs.
- **End to end on phase 8's raw tables** (pair form, 400 left records, sources the checkpoint never saw), Kev-4B's
  fine-tuned checkpoints reach Jev's F1: abt-buy 91.7% vs 91.2% (difference −1.3 to +2.6), dblp-scholar 91.0% vs 90.4%
  (−0.5 to +1.7), up from 85.6% and 88.5%. With "at most one match per left record" the released Kev-4B already reached
  93.7%, and fine-tuning adds nothing (92.3%). Kev-0.8B's abt-buy checkpoint becomes too cautious (precision 100%, recall
  50%).
- **Candidate order**: training on yes/no pairs leaves the single-choice form's dependence on order as it was (Kev-4B
  released 70–93% right across the three orders, fine-tuned 69–89%), as expected.
- **Against the expectations written before the run**: Kev-4B met T on exactly the two datasets expected and missed the
  two marked open; the expected improvement on all four folds held on the three product folds but not on dblp-acm.
  Kev-0.8B improved strongly and met T on two, within the expected "at most two", but the expectation that the guard
  holds everywhere was wrong for it.

**What it means for `kevdb`.** Public labels are enough to make Kev-4B a substitute for Jev on product matching data it
has not seen, as long as the question is one it was trained on, and without losing its other abilities. They are not
enough for a matching task asked with a new question, nor for the hardest product set, where even Jev's F1 is 0.695.
What the training fixes is the released model's main weakness, calling non-matching pairs a match. Kev-0.8B needs
in-domain labels or calibration.

Cost: none (local training and serving; Jev's column comes from the answers cached on 2026-10-05). Machine time,
including the runs that were stopped and excluding the pause: Kev-0.8B about 12 h, Kev-4B about 30 h (five training runs
of 5–6 h, evaluation 4–45 min per checkpoint), spread over five days in phases started by the owner.

### Phase 11: why did fine-tuning not help Kev-4B on dblp-acm?

In phase 10, Kev-4B fine-tuned on 6,000 product pairs did not improve at all on dblp-acm, a publication dataset asked
with a question no training record contains (F1 0.742 before and after), and it stayed too strict: 167 missed matches,
Jev 1. This phase asks which missing ingredient explains that. Criteria: [protocol/p11.txt](protocol/p11.txt), frozen
before any phase 11 checkpoint existed, with the execution record at its end.

Each arm keeps phase 10's loo-dblp-acm training data (2,000 pairs each of abt-buy, amazon-google and walmart-amazon,
plus 2,000 replayed records) and its settings, and changes one thing:

- **words**: the same 6,000 pairs, each asked with one of five wordings of the product question that mean the same.
  Does the model learn the wording rather than the task?
- **domains**: plus every training pair of three other Magellan domains, each asked with its own question: beer (268
  pairs), restaurants (567) and songs (321).
- **pubs**: plus 2,000 pairs of DBLP-GoogleScholar, asked with exactly dblp-acm's publication question (12 pairs that
  share a record with dblp-acm's test split were dropped first).

The control is phase 10's loo-dblp-acm checkpoint, not retrained. Lines on dblp-acm's full test split (2,473 pairs): P1,
F1 above the released checkpoint; P2, F1 above the control (95% paired-bootstrap interval of the difference above zero);
T, on par with Jev by phase 6's rule; G, phase 10's guard. The added data come from the Ditto repository at the commit
phase 10 used. Only human labels were used.

**Result: the wording is not the problem. Two other ingredients each bring Kev-4B to Jev's level on dblp-acm: another
publication dataset asked with the same question (F1 0.962), and, against the expectation written before the run, three
other kinds of record asked with their own questions (0.945). Jev's F1 is 0.973.**

| On dblp-acm | Accuracy / AUC / Brier / F1 | False / missed matches | F1 minus control (95% CI) | P1 | P2 | T | G |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Jev, zero-shot | 99.0% / 0.999 / 0.009 / 0.973 | 24 / 1 | | | | | |
| Kev-4B released | 92.0% / 0.985 / 0.045 / 0.742 | 39 / 159 | | | | | |
| control (phase 10) | 92.2% / 0.990 / 0.060 / 0.742 | 26 / 167 | | | | below | met |
| words | 92.3% / 0.991 / 0.056 / 0.745 | 23 / 167 | +0.003 (−0.003 to +0.009) | no | no | below | met |
| domains | 97.9% / 0.995 / 0.018 / 0.945 | 47 / 4 | **+0.204** (+0.166 to +0.239) | yes | yes | **on par** | met |
| pubs | 98.6% / 0.996 / 0.014 / 0.962 | 23 / 11 | **+0.221** (+0.185 to +0.255) | yes | yes | **on par** | met |

- **Rewording one question does not teach a new one.** words cannot be told apart from the control: the same 167
  missed matches, F1 +0.003.
- **The publication question with publication records almost closes the gap.** pubs misses 11 matches instead of 167;
  its accuracy is 0.4 points below Jev's, and its F1 0.010 below (−0.021 to −0.000).
- **So does variety without any publication data.** domains adds 1,156 pairs of beer, restaurants and songs. It misses
  only 4 matches, but calls more non-matching pairs a match (47; control 26, Jev 24) and meets T by a smaller margin
  (accuracy −1.1 points, Brier +0.009).
- **No arm forgets.** The largest guard drop is 1.1 points (words, on movie reviews); every set passes.
- **End to end on phase 8's dblp-scholar table** (words and domains only, because pubs trains on the same source): F1
  91.5% and 91.0%, against 91.0% for the control, 88.5% for the released checkpoint and 90.4% for Jev. That task, asked
  with phase 8's own question, was already solved in phase 10.
- **Against the expectations written before the run**: pubs (P1, P2 and T met, far fewer missed matches) and words (P2
  not met, F1 within 0.02 of the control) came out as expected, and G held everywhere. domains was expected not to meet
  P2 and did.

**What it means for `kevdb`.** Phase 10's failure was not about how the product question is worded. Trained on one
question only, Kev-4B stays as strict on a new question as it was released. Adding the target question with similar
records, or a few other questions with other kinds of records, removes that strictness; 1,156 extra pairs were enough.
When fine-tuning Kev for your own matching data, mix in labelled data of more than one kind, and if you can, a dataset
asked with the question you will use.

Cost: none. Machine time 18.6 h in one go: training 5.0–6.1 h per arm, evaluation 23–36 min.

### Phase 12: how many of your own labels does Kev-4B need?

Phase 10 measured what public labels from other datasets do. A user usually has some labels of their own data as well.
This phase asks how many Kev-4B needs to reach Jev's zero-shot level on a matching dataset it has not seen, measured on
records that no label contains. Criteria: [protocol/p12.txt](protocol/p12.txt), frozen before any phase 12 checkpoint
existed, with the execution record at its end.

Each dataset's records are split in two halves by a hash of the record's text.
- **Test pairs:** both records on the test side, taken from the test split and from the 600 validation pairs Jev was
  asked; 632–766 pairs per dataset, 59–152 matches.
- **Labels:** training-split pairs whose two records are both on the label side, in budgets of 100, 300 and 1,000. The
  budgets are nested, and each one's last 20% fits the temperature.
- **Training:** the author's recipe for your own data (`--init_from`, 2 epochs, learning rate 2e-5, effective batch 8,
  nothing replayed).
- **Starting points:** main runs start from phase 10's loo-D checkpoint, which has never seen D, so at n = 0 it is
  phase 10's model. Reference runs start from the released checkpoint, at n = 300 and 1,000.
- **Line n\*:** the smallest budget at which the run is on par with Jev by phase 6's rule (accuracy, AUC and Brier;
  F1 is not part of the rule) and passes phase 10's guard.

**Result: no own labels for abt-buy and walmart-amazon, 100 for dblp-acm, 300 for amazon-google.** At 300 labels
either starting point is on par with Jev on all four datasets, without forgetting.

F1 on the test pairs ("par" = on par with Jev by the rule, "below" = not):

| Dataset | Jev | n = 0 | 100 | 300 | 1,000 | released, n = 0 | released + 300 | released + 1,000 | n\* |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abt-buy | 0.959 | 0.950 par | 0.868 par | 0.943 par | 0.967 par | 0.861 below | 0.934 par | 0.950 par | **0** |
| walmart-amazon | 0.882 | 0.889 par | 0.908 par | 0.868 par | 0.913 par | 0.709 below | 0.842 par | 0.900 par | **0** |
| dblp-acm | 0.974 | 0.751 below | 0.956 par | 0.984 par | 0.993 par | 0.764 below | 0.974 par | 0.990 par | **100** |
| amazon-google | 0.744 | 0.663 below | 0.348 below | 0.646 par | 0.701 par | 0.603 below | 0.576 par | 0.667 par | **300** |

- **Product data like the public labels need none.** On abt-buy and walmart-amazon phase 10's checkpoint is already on
  par on records it never saw, and every budget keeps it there.
- **A new question needs about 100.** On dblp-acm, 80 trained labels take F1 from 0.751 to 0.956; with 300 it is
  above Jev's (0.984 against 0.974).
- **The hardest product set needs 300, and its F1 stays below Jev's.** On amazon-google, 100 labels first made the
  model stricter: it missed 50 of 66 matches (F1 0.348). With 300 it is on par by the rule's accuracy, AUC and Brier,
  but its F1 is still 0.098 lower (0.646 against 0.744), and 0.042 lower at 1,000.
- **The public-label stage pays only when you have few labels of your own.** At n = 0 phase 10's checkpoint is far
  ahead of the released one on the product datasets (F1 +0.06 to +0.18). At 300 and 1,000 labels the two starting
  points cannot be told apart: the largest difference is +0.069 (−0.000 to +0.138, amazon-google at 300).
- **No forgetting without replay.** Every run passes the guard; the largest drop is 1.5 points.
- **The small temperature slice does not decide anything.** Fitted on 20–200 held-out labels, the temperature hit the
  grid's lower bound (0.25) at n = 100 on abt-buy and walmart-amazon. Scoring every run with its starting point's
  temperature instead changes no verdict.
- **Against the expectations written before the run**:
  - **Held:** n\* = 0 on abt-buy and walmart-amazon, 100 to 300 on dblp-acm, and the guard holding everywhere.
  - **Missed:** amazon-google was expected to need 1,000 or more and needed 300. Phase 10's starting point was expected
    to stay clearly ahead at 300 labels, and is not ahead on any dataset.

**What it means for `kevdb`.** With no labels of your own, start from a checkpoint fine-tuned on public matching data.
It is already on par with Jev on product data like its training data, though not on a new kind of question. With about
300 labels of your own (240 to train on, 60 to fit the temperature), the author's recipe reaches Jev's level on all four
datasets from either starting point, in about 15–20 minutes of training on this Mac.

Cost: none. Machine time 14.1 h in one go: training 5–7, 14–20 and 47–66 min at 100, 300 and 1,000 labels, evaluation
about 12 min per run.

### Phase 13: are phase 10's close verdicts stable when only the training seed changes?

Phase 10 trained each checkpoint once, with seed 1. Several of its verdicts sit within a hair of a line, so another seed
might move them across it. The seed changes the order of the training records, the LoRA dropout draws and which 2,000
records of Kev's own training set are replayed. Criteria: [protocol/p13.txt](protocol/p13.txt), frozen before any phase 13
checkpoint existed, with the execution record at its end.

**Which arms.** A rule fixed before the run picks the close ones: every quantity that decides the verdict lies within a
quarter of the line's width of it. That is 0.5 points for accuracy and the guard, 0.005 for AUC and Brier. Three of
Kev-0.8B's arms meet it: amazon-google, walmart-amazon and dblp-acm. Kev-4B's amazon-google does not (its Brier was 0.008
past the line), but it was the nearest Kev-4B verdict and is reported apart.

**How.** Each arm is trained again with seeds 2 and 3, everything else as in phase 10, and judged exactly as phase 10
judged it. Scored this way, seed 1 reproduces phase 10's published numbers.

**Result: three of the four verdicts hold for all three seeds; Kev-4B on amazon-google does not. Phase 10 judged it
below Jev, and seeds 2 and 3 are on par.**

| Arm | Seed 1 (phase 10) | Seed 2 | Seed 3 | Over the seeds |
| --- | --- | --- | --- | --- |
| Kev-0.8B, walmart-amazon | on par | on par | on par | stable, on par |
| Kev-0.8B, amazon-google | below: AUC −0.021, guard | below: AUC −0.021 | below: AUC −0.020 | stable, below |
| Kev-0.8B, dblp-acm | below: guard | below: accuracy −2.4 | below: accuracy −2.3 | stable, below |
| Kev-4B, amazon-google (outside the rule) | below: accuracy −2.2, Brier +0.028 | on par (accuracy −1.4, Brier +0.020) | on par (accuracy −1.1, Brier +0.019) | **not stable** |

- **Kev-4B's amazon-google verdict depends on the seed.** Seeds 2 and 3 are on par, but at the edge: Brier +0.0199
  and +0.0192 against a line of +0.02. Phase 10's "2 of 4" for Kev-4B would be "3 of 4" with either of them.
- **The spread across seeds is enough to flip a verdict at the line.** Accuracy moves by up to 1.1 points, Brier by
  up to 0.009 and F1 by up to 0.027.
- **Kev-0.8B's verdicts hold, though one for another reason.** On dblp-acm, seed 1 fails only the guard; seeds 2 and
  3 pass the guard but fall 2.3–2.4 points short on accuracy.
- **Kev-0.8B's forgetting on movie reviews did not recur.** In phase 10, all five Kev-0.8B checkpoints (seed 1) were
  2.0–2.4 points below the released checkpoint on movie reviews. All six checkpoints here are 1.7 points below to 0.3
  above, and pass the guard. That is a systematic difference, not seed-to-seed noise. It has two possible sources:
  - seed 1 itself: its record order and replay sample are shared by every phase 10 arm;
  - the padding launcher of phase 10's rule-8 fix, which seeds 2 and 3 went through and Kev-0.8B's seed-1 runs predate.

  This phase cannot separate them, so phase 10's "Kev-0.8B forgets slightly" is not a robust finding.
- **Against the expectations written before the run**: walmart-amazon was expected to flip and held on par. On
  amazon-google and dblp-acm the guard did flip as expected, but the verdict stayed below for another reason. Kev-4B
  was expected to stay below and did not. The F1 spread stayed within the expected 0.03; the accuracy spread slightly
  exceeded the expected 1 point (1.1 points on two arms).

**What it means for `kevdb`.** A single fine-tuning run settles a verdict only when it is clear of the line by more
than about a point of accuracy or 0.01 of Brier. When a fine-tuned checkpoint lands near your bar, train another seed
before deciding.

Cost: none. Machine time 21.1 h in one go: Kev-0.8B 1.6–1.7 h of training per run, Kev-4B 5.1 h, evaluation 4–18 min.

### Phase 14: is Kev-0.8B's drop on movie reviews a property of seed 1 or of training without padding?

In phase 13, Kev-0.8B's seeds 2 and 3 were 1.3 points better than phase 10's seed 1 on the movie-review guard (95%
interval +0.4 to +2.1). They also differed in a second way: they went through the padding launcher of phase 10's rule-8
fix, and Kev-0.8B's seed-1 runs predate it. Under one seed, the order of the training records and the 2,000 replayed
records are fixed, and padding leaves them unchanged. So phase 14 trains seed 1 again through the launcher, on phase
13's three arms. Criteria: [protocol/p14.txt](protocol/p14.txt), frozen before any phase 14 checkpoint existed.

The reading uses the mean over the three arms of the movie-review accuracy, padded seed 1 minus phase 10's seed 1, with
one 95% interval from resampling the review texts. If the interval contains zero, the drop belongs to seed 1 (A). If it
lies above zero, the drop came with training without padding (B).

**Result: A. Padded seed 1 cannot be told apart from phase 10's seed 1 (−0.0 points, −0.1 to +0.1), so the drop belongs
to seed 1 itself, as expected before the run.**

| Movie-review guard (points against the released checkpoint) | amazon-google | walmart-amazon | dblp-acm |
| --- | --- | --- | --- |
| Seed 1, phase 10 (no padding) | −2.4 | −2.0 | −2.3 |
| Seed 1, padded (phase 14) | −2.4 | −2.1 | −2.2 |
| Seeds 2 and 3, padded (phase 13) | −1.7 / −0.8 | −1.7 / −0.3 | −1.6 / +0.3 |

- **The slight forgetting is real, but it belongs to one training draw.** With seed 1 it reproduces, about 2.2 points
  below the released checkpoint; with seeds 2 and 3 it does not. Which records are replayed and in what order decides
  it. The share of sentiment records among the replayed ones does not: seed 3 replays fewer than seed 1 and passes.
- **Padding leaves the results unchanged.** The padded seed-1 checkpoints reproduce the unpadded ones: the same fitted
  temperatures, accuracy within 0.25 points, AUC within 0.002, Brier within 0.002 and F1 within 0.009. This also
  confirms that phase 10's rule-8 fix did not change any Kev-4B result.
- **One verdict sat on a single judgement.** Kev-0.8B's walmart-amazon passed the guard in phase 10 at exactly −2.0.
  Padded seed 1 lands at −2.1, so this arm turns from on par to below; the other two arms keep their verdicts.

**What it means for `kevdb`.** The Kev-0.8B checkpoint you get from one fine-tuning run may lose about 2 points on an
unrelated task, or may not. Check the tasks you care about after training, and train another seed if one drops.

Cost: none. Machine time 5.2 h in one go: training 1.6–1.7 h per run, evaluation 4–5 min.

### Phase 16: can the query decide which rows get the expensive answer?

A query that aggregates a model's answers, say the share of complaints per region, does not need every row checked by
the most expensive model or a person. Which rows matter depends on the query: an error in a large group barely moves an
average, while one in a small group, in a rare category or in a record a join repeats many times moves it a lot. This
phase measures how the cheap model's row errors reach the final answer, and whether choosing the rows to label from the
query gives a reliable answer for fewer labels. Criteria: [protocol/p16.txt](protocol/p16.txt), frozen before any design
was run on real labels; the plan and the check of earlier work: [protocol/p16_plan.md](protocol/p16_plan.md).

**Data.** Every row has a human label, and every model answer was cached in earlier phases, so this phase replays them
and calls no model.
- Movie reviews: the 15,388 reviews of 172 movies in SemBench's larger movie table; the truth is the critic's own
  fresh/rotten verdict. Jev's probability of "positive" on every row is the cheap answer. GPT 6 Luna on every row, Kev-9B,
  Kev-4B, DeepSeek V4.1 Flash, DeepSeek V4 Pro and Qwen 3.8 Flash on 5,001 rows, and Opus 5.5 on 1,851 rows serve as second
  models.
- Restaurant sentences: MAMS, 3,949 sentences with 21 aspect questions each (1.2–73% of sentences say yes). Jev answered
  all 21 in one request per sentence; Luna, DeepSeek V4.1 Flash and Kev-4B answered 1,000 sentences, Opus 546.

**Queries.**
- Large group (the control, where every row weighs the same): the share of positive reviews.
- Small groups: the share per movie (172 groups of 4–503 reviews), the share per publication.
- Weights: the mean of the 172 movie shares, and the same weighted by box office.
- Joins that reuse rows: the share per genre through the movie–genre table (a review counts once in each of its movie's
  1–6 genres), and the share over a fact table that repeats each review k times. k is heavy-tailed and simulated, so this
  query is semi-synthetic: real labels and answers, simulated repetitions.
- Threshold: which movies are fresh (at least 60% positive).
- Rare categories: the 21 restaurant shares.

**Designs.** Each design buys human labels for some rows and uses them to correct the cheap answer on every row. The
estimate is therefore unbiased against the human truth whatever the model's bias. The designs differ only in which rows
they pick:
- uniformly;
- by the model's confidence (active inference);
- by the group key only, as ABae-GroupBy does (also run as published, without the correction);
- query-aware: each row's influence on each output, taken from the query (group sizes, weights, how often a join repeats
  the row, how close a movie is to the 60% line), times the expected error of the cheap answer, measured on a small human
  pilot (30% of the budget).

The comparison is the number of labels each design needs for the same error, with 95% intervals that must cover the
truth (mean coverage at least 93%, the worst tenth of the outputs at least 90%). The query-aware design pays off if the
best earlier design that meets this needs at least 1.5× its labels. Each query, design and budget is drawn 2,000 times.

**Result: choosing rows from the query pays off only where a join repeats rows many times. For per-group answers the group
key alone picks the right rows, and needs 4.3–7.4× fewer labels than uniform or confidence-based sampling.**

![Per-movie error of Jev's count against the movie's size](report/figures/p16_propagation.en.png)

*Error of each movie's share of positive reviews when Jev's yes/no answers are counted. Only 31% of the squared error
follows from the whole table's error rates; 21% of the movies lie beyond what independent errors at those rates allow
(5% expected).*

![Labels needed by each design, relative to the query-aware design](report/figures/p16_allocation.en.png)

*Labels each design needs to reach the query-aware design's error at the primary budget: 2,000 labels for per-group
answers, 500 for single numbers, 400 sentences for the restaurant shares. Beyond the largest budget run, the error is
extended with the finite population (phase 17's rule, applied after the run), so no design needs more labels than there
are reviews. \* Simulated repetitions.*

![Second models: shared errors, and coverage when one replaces the human labels](report/figures/p16_second_models.en.png)

*Left: error rates of the second models on all reviews and on the reviews Jev gets wrong. Right: 95% intervals for the
share of positive reviews when a second model's answers replace the human labels, with 13% of the rows labelled.*

- **Row accuracy says little about the answer.** With 91% of the reviews right, the share of positive reviews is 5.9
  points low (7.4% of the rows are false negatives, 1.5% false positives). That is bias, not noise, so more rows do not
  shrink it. A quarter of the movies are off by more than 10 points (the worst by 40), and 17 of 172 fresh/rotten verdicts
  flip. The bias differs by movie, critic, publication and genre (each p = .001, the smallest a 1,000-shuffle test gives).
- **For groups, knowing the group key is enough.** Per movie, per genre and for the mean of the movie shares, the
  query-aware design and the group-key design pick the same rows. Uniform sampling needs 4.8–7.4× their labels, sampling
  by confidence 4.3–6.2×. ABae-GroupBy as published, which does not correct the model with the labels, needs 1.6×.
- **The query's further structure pays off only for heavy reuse.** Weighting by box office saves 1.4× over the group key,
  and favouring the movies near 60% saves 1.23× (0.84 against 1.11 wrong verdicts at 2,000 labels); both stay under the
  1.5× line. When the fact table repeats reviews with a heavy-tailed count, the group-key design needs 1.7×, 11× and 13×
  the labels. The real genre table repeats a review at most six times, which gains nothing. On the 21 restaurant shares
  the query-aware design does no better than sampling by confidence, or even uniformly (they need 0.95–0.96× its labels).
- **The human pilot found the errors no better than the model's confidence.** Confidence in its place needed 0.95–1.10×
  the labels.
- **Second models share Jev's errors, so they cannot replace the human labels.** On the reviews Jev gets wrong, the other
  models are wrong 64–85% of the time (on all reviews 7–13%). With a second model's answers in place of human labels, the
  95% intervals cover that model's own share of positive reviews 94–95% of the time and the human truth 0–0.1% (Luna,
  DeepSeek V4.1 Flash, Kev-9B, Opus). Per movie, Luna and DeepSeek miss the line, Opus and Kev-9B stay within it. On the
  restaurant shares, Luna, DeepSeek and Opus each cover the truth less than 80% of the time on at least 81% of the
  predicates. A second model as a middle tier before the human labels saves at most 1.06× of the cost when a human label
  costs 100 model calls (the line was 1.2×).
- **One calibration for the whole table hides the group bias.** Jev calibrated on uniform labels and applied to every
  movie (phase 3's method) covers the true share of a movie 16% of the time, of a genre 28%.
- Secondary: with Kev-4B as the cheap model on the 5,001 reviews and 1,000 sentences, the ordering of the designs is the
  same. At those smaller budgets (162 labels for a single number) the query-aware design's intervals fall short of the
  line on the heavy-tailed join. A pilot of 15% instead of 30% changes the error by −6% to +14%, one of 50% by −4% to +27%.
  Per publication (1,492 groups) the group key is again enough.
- **Against the expectations written before the run**: as expected, the control and the plain groups gain nothing over
  the group key, and the global calibration misses the genres. Weights and the threshold gain less than expected, and
  the rare restaurant categories nothing. The human pilot was expected to beat confidence on the restaurant data and did
  not. Uniform and confidence-based sampling were expected to miss the coverage line on the movie groups: they meet it,
  but only because a movie they leave without labels gets the honest interval [0, 1].

**What it means for `kevdb`.** For an aggregate you can rely on, give the engine the query's group key, weights and join
counts. Spend human labels by each row's influence and the model's uncertainty, and correct the model with them rather
than trusting it or a second model. [`kevdb.allocation`](../../docs/allocation.md) does this in DuckDB.

Cost: none (answers replayed from the cache). Machine time: 3 minutes for 899 settings × 2,000 draws.

### Phase 17: should the records a join reuses most get the labels, and when can labelling stop?

Phase 16 found that a query's structure beyond the group key pays off only when a join repeats rows many times, and the
repetitions there were simulated. This phase tests it on a real join: a model labels papers by topic, and the query
aggregates the citations they receive, so each paper's label counts once per citation. A second question: instead of a
fixed budget, label each output until its requirement is met, with intervals that stay valid however long the labelling
goes on. Criteria: [protocol/p17.txt](protocol/p17.txt), frozen before any design was run on real labels; the plan and
the check of earlier work: [protocol/p17_plan.md](protocol/p17_plan.md).

**Data.**
- Papers: the 20,058 computer-science papers first submitted to arXiv from January to May 2020 that OpenAlex lists with
  a record of their own (of 20,158), with title and abstract. The truth is the primary category the authors chose; 57%
  chose one of the five topics asked: computer vision, language, machine learning, robotics and security (cs.CV, cs.CL,
  cs.LG, cs.RO, cs.CR). Jev answered the five yes/no questions in one request per paper through the official API;
  Kev-0.8B, run locally, is the second cheap model.
- Citations: the citations each paper received in 2021–2025, from OpenAlex, adding the published version's record where
  OpenAlex keeps it apart from the arXiv one. 17,797 papers were cited, 874,122 times; the most-cited 1% of the papers
  received 28% of the citations, the top tenth 67%.
- For the second question, phase 16's 15,388 movie reviews with Jev's answers and the critics' verdicts.

**Queries.**
- Citation-weighted topic shares: of all citations to these papers, the share that goes to each topic (5 outputs). A
  paper counts once per citation.
- The same per citing year, 2021–2025 (25 outputs); a paper counts in every year it was cited.
- Control: the share of papers in each topic, without citations, where every paper weighs the same.
- Labelling until met: per movie, the share of positive reviews within ±10 points; per movie, fresh or not at 60% (a
  movie between 55% and 65% may go either way); per publication (1,492), the share within ±10 points.

**Designs.** As in phase 16, each design buys human labels for some papers and corrects the cheap answers with them, so
the estimate is unbiased against the truth whatever the model's bias. The designs differ in which papers they pick:
uniformly; by the model's confidence; by the group key only (every cited paper weighs the same, within each citing year
for the per-year shares); by the citation count only, in proportion to each paper's weight in the answer; and
query-aware, that weight times the model's uncertainty (the design of `kevdb.allocation`). A paper whose weight would give
it a chance above one is labelled for certain: in the query-aware design at 1,000 labels, 107 papers that together carry
22% of the citations. The comparison is the number of labels
each design needs for the same error, with phase 16's coverage line (mean coverage at least 93%, the worst tenth of the
outputs at least 90%), at budgets of 100 to 16,000 labels, 2,000 draws each. Citations pay off if every design that
ignores them and meets the line needs at least 1.5× the query-aware design's labels; if none of them meets the line,
that is a gain in validity.

For the second question, the reviews of each movie or publication are labelled one at a time in a random order, and the
output stops as soon as its requirement is met: a 95% interval within ±10 points, or wholly above 55% or below 65%. The
intervals are confidence sequences for sampling without replacement (Waudby-Smith and Ramdas), valid whenever the
labelling stops, with Jev's probabilities as a control variate or with the labels only. This pays off if phase 16's best
fixed-budget design that meets the coverage line needs at least 1.5× the labels for the same error.

**Result: on a real join, choosing papers by how often the join counts them pays off. Designs that ignore the citations
need 8.9–11.7× the labels where their intervals meet the coverage line (on the topic shares with Jev); per citing year,
and with Kev-0.8B, they fall short of it. The citation count alone does almost all of it. Labelling until the
requirement is met pays off for the 60% verdict, not for ±10-point shares.**

![Labels needed by each design, relative to the query-aware design](report/figures/p17_reuse.en.png)

*Labels each design needs to reach the query-aware design's error at 1,000 labels. Hollow: the design's 95% intervals
miss the coverage line at 1,000 labels. Left of the line: the citation count alone; above the dots: the fewest labels a
design that ignores citations needs where its intervals meet the line. The lower rows repeat the reading with Kev-0.8B
as the cheap model, and with the citations of the arXiv record only.*

![Jev's errors by citation count, and its answers counted without labels](report/figures/p17_errors.en.png)

*Left: share of papers on which at least one of Jev's five yes/no answers is wrong, by the citations the paper received.
Right: error of each topic's share of the citations when Jev's yes answers are counted, without labels.*

![Reviews labelled until the requirement is met, against fixed budgets](report/figures/p17_sequential.en.png)

*Reviews labelled until every movie or publication meets its requirement, and the labels phase 16's best fixed-budget
design needs for the same error. \* Beyond the largest fixed budget run (12,000 reviews), at which those designs still
get 0.08 movies wrong: extrapolated.*

- **A few papers decide a citation-weighted answer.** With 1,000 labels the query-aware design is off by 0.3–0.8 points
  per topic (typical error), and its intervals cover the truth 94.5% of the time. A uniform sample of 1,000 papers is off
  by up to 5.7 points; to be as accurate it needs about 11,700 of the 17,797 cited papers. Sampling by confidence needs
  10.1× the labels; sampling by group key misses the coverage line (mean 92.3%, worst tenth 88.4%).
- **Per citing year, only the designs that use citations keep honest intervals.** On the 25 year-by-topic shares,
  uniform, confidence-based and group-key sampling cover the truth less than 90% of the time on the worst tenth of the
  outputs (85–88%); the query-aware design 94%.
- **The citation count alone does almost all of it.** Picking papers in proportion to their citations needs 0.99–1.06×
  the query-aware design's labels: the model's uncertainty saves at most 6%. On the control, where every paper weighs
  the same, no design gains (0.99–1.09×), and the pairs that equal weights make identical (query-aware and confidence,
  citation count and uniform) give identical results.
- **Jev is wrong more often on the papers the answer leans on.** It gets at least one of the five topics wrong on 24% of
  the papers never cited in 2021–2025 and on 37% of those cited 100 times or more (citation-weighted minus plain error
  rate +5.8 points, p = .002). Nearly all of the rise is machine learning, wrong on 14.5% and 26.1% of them. Per topic
  Jev is right on 80% (cs.LG) to 98% (cs.RO) of the papers. Kev-0.8B, wrong on at least one topic for 82% of the papers,
  shows the same rise (73% to 92%, p = .001).
- **Counted without labels, Jev's answers are biased where the citations are.** Its yes answers give machine learning
  39% of the citations instead of 18% (+20.9 points; its probabilities +23.7) and computer vision 6.5 points too many.
  The most-cited 1% of the cited papers account for 6.8 of the 23.7 points. Per citing year the counted shares are off
  by 6.0 points on average. More papers without labels do not shrink this.
- **The same with the other model and the other citation table.** With Kev-0.8B as the cheap model, the designs that
  ignore citations miss the coverage line on both queries, narrowly on the topic shares (worst tenth just under 90%) and
  per citing year by more (87–88%); the query-aware design meets it (95%, worst tenth 94%). Counting only the arXiv
  record's citations gives the same verdicts: 8.9–11.4× on the topic shares, and per citing year a miss of the line.
- **Labelling until met pays off for the verdict.** Deciding whether each movie is at least 60% positive takes 4,471
  reviews and gets no movie wrong in 2,000 draws. Phase 16's best fixed-budget designs (group key, query-aware, near the
  line) still get 0.08 movies wrong at 12,000 reviews and would need about 13,300.
- **For ±10-point shares a fixed budget is cheaper.** Labelling until met takes 7,120 reviews for the 172 movies and
  12,854 for the 1,492 publications (84% of the reviews); fixed budgets spent by group reach the same error with about
  1,080 and 8,050. Intervals that hold at any stopping time are wider than a fixed budget's: at stopping they covered
  the truth every time, where 95% was asked.
- **Jev's probabilities did not help the sequential design.** With the labels only it used fewer reviews on all three
  (6,215, 3,527 and 12,698). A likely reason (post hoc): with the probabilities the interval works on y − p, whose range
  is twice that of y, and with few reviews per movie the interval's range term dominates.
- **Against the expectations written before the run**: as expected, citation-weighted answers pay off, the citation
  count alone carries the gain, the control gains nothing, the errors differ by citation count, the arXiv-only citations
  give the same verdicts, and labelling until met pays off for the verdict but not for ±10-point shares. Not as
  expected: per citing year and with Kev-0.8B, the designs that ignore citations do not just need more labels, their
  intervals miss the line; and the sequential design does better without the model's probabilities.

**What it means for `kevdb`.** When a query counts records through a join, pass the join's count as the weight
(`kevdb.allocation.plan(..., weight="citations")`): the module then picks records by their weight in the answer, which
is what pays off here. Records whose weight caps their chance at one must be labelled for certain: phase 16's design,
which spread a uniform fifth over every row, kept them below certainty, and in this phase's rehearsal on simulated
heavy-tailed data that made the intervals too narrow (coverage 92%, worst tenth 88–89%). Since phase 17
`kevdb.allocation` labels such rows for certain, as this phase's design did; a test checks that it reproduces it exactly.
Replayed on phase 16's queries (post hoc, [p17_posthoc.py](p17_posthoc.py)), the rule also lowers the error where rows
are capped: phase 16's design needed 1.06–1.53× its labels there (1.53× per movie), and nothing changes elsewhere.
For a HAVING verdict per group, labelling each group until its interval clears the band takes a third of the labels; for
an estimate per group, a fixed budget spent by the query takes fewer.

Cost: Jev $0.62 for the five answers on 20,158 papers (official API); Kev-0.8B 32 minutes, free; the data from arXiv,
OpenAlex and Semantic Scholar without a key, 69 MB in about 1.5 hours. Machine time of the run: 13 minutes for 372
settings × 2,000 draws.

### Phase 18: can the model help label until the requirement is met, and how settled are phases 16–17?

Phase 17 labelled each movie or publication until its requirement was met, with an empirical-Bernstein confidence
sequence, and Jev's probabilities made it need more labels, not fewer. This phase tries confidence sequences built by
betting, which adapt to the variance: with the labels only, with Jev's probabilities, and with both. A second, post-hoc
part measures how much of each reading of phases 16 and 17 could be Monte Carlo noise of their 2,000 draws. Criteria:
[protocol/p18.txt](protocol/p18.txt), frozen before the betting designs were run on real labels.

**Setup.** Phase 17's three requirements on phase 16's 15,388 movie reviews: per movie, the share of positive reviews
within ±10 points; per movie, fresh or not at 60%; per publication, the share within ±10 points. The reviews of each
output are labelled in the same random orders as in phase 17, so every design sees the same draws. Three betting
confidence sequences for sampling without replacement (Waudby-Smith and Ramdas), valid whenever the labelling stops: on
the labels only; on the labels minus Jev's probabilities, whose total over the output is known; and both together at
half the error rate each, a share being ruled out when either rules it out. The model helps if the combined sequence
meets the coverage line and needs at most 1/1.1 of the labels-only sequence's labels. For the Monte Carlo error, every
frozen summary of phases 16 and 17 is resampled 2,000 times within its own standard error and every verdict is
recomputed.

**Result: betting needs 6–21% fewer labels than phase 17's sequences, and Jev's probabilities save another 12% on the
per-movie shares, not on the verdict or per publication. Labelling until met now reaches the 60% verdict with a fifth of
a fixed budget's labels. The readings of phases 16–17 are not Monte Carlo noise.**

![Reviews labelled until the requirement is met: phase 17's sequence, betting, and fixed budgets](report/figures/p18_sequential.en.png)

*Reviews labelled until every movie or publication meets its requirement (mean over 2,000 draws), and the labels the
best fixed-budget design of phase 16 needs for the combined sequence's error. \* Beyond the largest fixed budget run
(12,000 reviews), at which those designs still get 0.08 movies wrong: extrapolated.*

- **Betting beats phase 17's bound with the labels alone.** Labelling until met takes 5,458 reviews for the per-movie
  shares, 2,776 for the 60% verdict and 11,911 for the per-publication shares, against 6,215, 3,527 and 12,698 with
  phase 17's empirical-Bernstein sequence. At stopping the intervals cover the truth 99–100% of the time (worst tenth at
  least 98%).
- **Jev's probabilities help where movies have many reviews.** On the per-movie shares the combined sequence needs
  4,810 reviews, 12% fewer than the labels only (paired 95% interval of the ratio 1.134–1.135). For the 60% verdict it
  saves 7% (2,585), inside the pre-set band of no difference, and gets fewer movies wrong (0.019 per draw against 0.049);
  per publication, where most publications have few reviews, it needs 2% more (12,107). The probabilities alone save 14%
  per movie and get no movie wrong on the verdict.
- **For the verdict a fixed budget needs five times the labels.** Phase 16's best fixed designs (group key,
  query-aware, near the line) would need about 12,900 reviews, 5.0× the combined sequence's 2,585, for its error. For the
  ±10-point shares a fixed budget spent by group stays cheaper: 0.24× (per movie) and 0.68× (per publication) of the
  combined sequence's labels.
- **The readings of phases 16 and 17 are not Monte Carlo noise** (post hoc). Every primary reading keeps its verdict in
  at least 96% of the resamples (phase 16: at least 98.3%), except phase 17's citation-weighted shares with Kev-0.8B as
  the cheap model: reported as a gain in validity, they read "pays off" in 58% of the resamples, because the uniform
  sample sits at the coverage line (it meets it in 46%) and would need 11.8× the labels. Both readings favour the
  query-aware design. Every multiple's 95% Monte Carlo interval lies within 9% of it.
- **Against the expectations written before the run**: all held. Betting needs fewer labels than empirical Bernstein on
  all three requirements, the model helps on the per-movie shares only, and phase 17's readings stay (pays off for the
  verdict, not for ±10-point shares).

**What it means for `kevdb`.** A sequential mode, which labels a group until its interval is narrow enough or clears a
HAVING threshold, should use a betting confidence sequence, with the model's probabilities beside the labels-only
sequence at half the error rate each: on large groups that saves another 12%, and where it does not help it costs 2%. For
an estimate per group, a fixed budget spent by the query still takes fewer labels.

Cost: no model was called and nothing was spent. Machine time: 6 minutes for 9 settings × 2,000 draws in one process.

### Phase 19: does labelling by reuse pay off on a second real join?

Phase 17's evidence that a join's most-reused records should get the labels came from one dataset, arXiv papers and
their citations. This phase repeats the question on different data: product reviews weighted by their helpful votes,
with the reviewer's own star rating as the human label. Criteria: [protocol/p19.txt](protocol/p19.txt), frozen before
any design was run on real labels.

**Data.**
- Reviews: 20,000 reviews, drawn by a fixed hash from the 109,373 reviews with at least one helpful vote in four
  categories of Amazon Reviews 2023 (McAuley Lab): Digital Music (8,247), Magazine Subscriptions (5,778), Gift Cards
  (3,882) and Subscription Boxes (2,093), written 1998–2023. The truth is whether the reviewer gave 4 or 5 stars (71% of
  the reviews). Jev answered one yes/no question per review, "Would the author of this review rate the product 4 or 5
  stars out of 5?", from its title and text, through the official API; the rating is never sent. Kev-0.8B, run locally,
  is the second cheap model.
- Votes: 119,890 helpful votes; the most-voted 1% of the reviews carry 34% of them, the top tenth 64%, the most-voted
  review 2,169.

**Queries.**
- Vote-weighted share of 4–5 star reviews per category (4 outputs): of all helpful votes, the share cast on 4–5 star
  reviews. A review counts once per vote.
- The same per review year (17 outputs: 1998–2007 pooled, then each year to 2023).
- Control: the share of 4–5 star reviews among all reviews, without votes.

**Designs and readings** as in phase 17: uniform, model confidence, group key only, vote count only, and query-aware
(vote count times the model's uncertainty, the design of `kevdb.allocation`), compared by the labels each needs for the
query-aware design's error at 1,000 labels, with the coverage line, at budgets of 100 to 16,000 labels, 2,000 draws each.

**Result: phase 17's result holds on a second join. On both vote-weighted queries the designs that ignore the votes miss
the coverage line with either model: their intervals cover the truth 90–92% of the time per category and 82–87% per
review year, where the query-aware design meets it. Unlike on citations, the vote count alone falls short by 1.2–1.4×,
and the models' errors do not rise with the votes.**

![Labels needed by each design on the review queries](report/figures/p19_reuse.en.png)

*Labels each design needs to reach the query-aware design's error at 1,000 labels. Hollow: the design's 95% intervals
miss the coverage line at 1,000 labels. Numbers above the dots: the vote-count-only design; the designs that ignore the
votes miss the line, so they get no number.*

![Errors by helpful votes, and Jev's answers counted without labels](report/figures/p19_errors.en.png)

*Left: share of reviews whose 4–5 star answer is wrong, by the helpful votes the review received. Right: error of each
category's vote-weighted share of 4–5 star reviews when Jev's yes answers are counted, without labels.*

- **The votes decide a vote-weighted answer.** With 1,000 labels the query-aware design's intervals for the four
  category shares cover the truth 94.9% of the time (worst tenth 94.4%). Uniform, confidence-based and group-key samples
  of 1,000 reviews cover 91–92% (worst tenth 87–89%), short of the line.
- **Per review year the gap in validity is wider.** On the 17 year shares the designs that ignore the votes cover 86–87%
  (worst tenth 69–72%), the query-aware design 93.9% (worst tenth 90.9%).
- **The vote count does most of it; the model's uncertainty saves another 15–27%.** Picking reviews in proportion to
  their votes meets the coverage line and needs 1.18–1.24× the query-aware design's labels with Jev, 1.34–1.37× with
  Kev-0.8B; on citations the count alone was within 1.06×. A likely reason (post hoc): both models are right on 95% of
  the reviews, so their uncertainty marks the few that matter; on paper topics they were wrong on a quarter or more. On
  the control, where every review weighs the same, no design reaches the 1.5× mark (0.94–1.41×), and the pairs that
  equal weights make identical give identical results.
- **The models' errors do not rise with the votes.** Jev is right on 94.7% of the reviews; it is wrong on 5.3% of those
  with one vote and on 3.6% of the 110 with 100 or more (vote-weighted minus plain error rate −0.4 points, permutation
  p = .64). Kev-0.8B is right on 94.5% (p = .49). On citations, Jev's errors rose from 24% to 37%.
- **Counted alone, the answers still miss.** Jev's yes answers understate the vote-weighted share of 4–5 star reviews in
  every category, by 0.8–4.3 points (Digital Music 79% for 84%), and its probabilities by up to 12.5 points. Per review
  year its counted yes answers are off by 3.4 points on average, and by more than 1 point in 88% of the years. The
  most-voted 1% of the reviews carry little of it: 0.3 of Digital Music's 12.5 points.
- **The same with the other model.** With Kev-0.8B as the cheap model the designs that ignore the votes miss the coverage
  line on both queries, covering 90–91% per category (worst tenth 84–87%) and 82–83% per review year (worst tenth
  59–65%); the query-aware design meets it (95%, worst tenth 93–95%).
  Every verdict of the phase holds in at least 98% of phase 18's Monte Carlo resamples.
- **Against the expectations written before the run**: as expected, the query-aware design gains on both vote-weighted
  queries (in validity, since no design that ignores the votes meets the coverage line), the control gains nothing and
  Kev-0.8B gives the same verdicts. Not as expected: the vote count alone needs 1.2–1.4× the labels, not within 1.1×, and
  the models' errors do not differ by vote count.

**What it means for `kevdb`.** Phase 17's finding is not specific to citations: whenever a query counts records through
a join, pass the join's count as the weight. Keep the model's uncertainty in the design: on reviews it saved 15–27% of
the labels beyond the votes, on citations up to 6%, and in neither phase did it cost more than 1%.

Cost: Jev $0.33 for 20,000 reviews (official API, 7.8 million input tokens); Kev-0.8B 14 minutes, free; the data, 171
MB, from Hugging Face. Machine time of the run: 1 minute for 240 settings × 2,000 draws with 14 processes.

### Phase 20: does the evidence hold on an outside benchmark?

On 1 December 2026 IBM published DecideBench, a benchmark of semantic SQL queries whose answers people entered, and
DecideSQL, an engine that answers aggregates from a decision model's calibrated probabilities with intervals that treat
decisions as independent. This phase replays DecideBench's recorded decisions of three open decision models
(pplx-decider, pplx-decider-flash, elephant-1) to ask three questions. Does phases 17 and 19's result hold on a third
join with other models? On the benchmark's own aggregates, whose 95% intervals keep their promise at the engine's own
budget? Can an LLM's labels replace people's? Criteria: [protocol/p20.txt](protocol/p20.txt), frozen before any design
was run on real labels; it lists where the run differs from the [plan](protocol/p20_plan.md).

**Data.**
- DecideBench (the study's package and data release v1.0, Apache-2.0). Vehicle complaints to NHTSA, 2020–2024, with the
  complaint form as the truth (fire, crash, injury, towed); critic reviews from Rotten Tomatoes (fresh or rotten); Amazon
  Electronics reviews (4–5 stars, 1–2 stars). The decision models are recorded on the small tier of every domain (5,968
  complaints, 9,800 critic reviews, 9,460 product reviews) and on the large tier of vehicles only (80,583 complaints). A
  vehicle, movie or product has a median of 3–4 texts. Movies and products were rebuilt with DecideBench's own rules;
  every text matches the hashes DecideSQL publishes.
- Third join: the 1,934 small-tier product reviews with at least one helpful vote, 21,942 votes. The most-voted 1% carry
  66% of them, one review 29%. Jev (official API) and Kev-0.8B (local) answered the same reviews.

**Queries and designs.**
- Third join: the vote-weighted share of 4–5 star reviews, overall and per review year (10 groups), and the unweighted
  share as control. Designs as in phase 19, at budgets of 50–1,600 labels, compared at 200.
- The benchmark's own aggregates: its 36 count-per-group instances (template T6, such as fire complaints per make), the
  share per vehicle, movie or product, its HAVING instances (T7, such as vehicles with at least 2 fire complaints) and
  the 60% verdict per movie. The designs are uniform, model confidence, group key, query-aware, and the study's own
  calibration sample (40 labels from each fifth of the model's probability). DecideSQL's answer is computed on the
  study's sample: a Platt map, labelled texts at their labels, intervals ±1.96 standard deviations under independence.
  All are compared at the study's budget, 200 labels per atom.
- LLM labels: the same queries with the labels replaced by an LLM's: the study's three-vendor text reference, or one
  of 13 recorded LLM variants.

**Result: at its own budget DecideSQL's count intervals rarely keep their 95% promise; design-based intervals from the
same labels usually do, except for rare events in small groups. On a third join the query-aware design is again the only
one whose intervals cover the vote-weighted answer, with five different models. LLM labels do not replace human ones.**

![Share of the benchmark's queries whose intervals meet the coverage line](report/figures/p20_validity.en.png)

*Share of queries × 3 decision models whose 95% intervals meet the coverage line (on average ≥ 93%, worst tenth ≥ 90%)
at the study's budget (counts) or at 5% of the tier (shares per root).*

![Coverage by the number of true positives in a group](report/figures/p20_bycount.en.png)

*Coverage of the 95% intervals at the same budgets, by how many texts of the group are truly positive; all tiers and
models pooled. DecideSQL's interval falls short as the group's count grows.*

- **The engine's own counts miss.** With 200 labels per atom, DecideSQL's intervals for per-group counts meet the
  coverage line on 10 of 108 count queries, all on products. On the 80,583 vehicle complaints they cover 78–88% of the
  makes on average and 27–43% in the worst tenth; per movie genre, where a group holds hundreds of reviews, 47–75%. They
  cover 98% of the groups without a positive and 67% of those with more than ten: the calibration error adds up within a
  group, while the interval assumes the errors cancel.
- **Design-based intervals from the same 200 labels mostly hold, except for rare events in small groups.** Uniform,
  model-confidence, group-key and the study's sample meet the line on 74–88 of the 108. On the small vehicle tier (5,968
  complaints, 80 makes, fires in a few percent) no design meets it on most instances. A group with one or two positives
  gets an interval that collapses when none of them is drawn, and more labels do not fix that.
- **The query-aware design pays off where it is valid, but is valid less often.** It meets the coverage line on 68 of
  the 108 count queries: every movie and product query, 27 of 36 on large-tier vehicles, 5 of 36 on small-tier vehicles.
  It pays off on 41 of them, where every design that meets the line needs at least 1.5× its labels, and not on 27. On
  shares per vehicle, movie or product it pays off on 19 of 33.
- **Third join: label the reviews by their votes.** For the vote-weighted share, the designs that ignore the votes cover
  the truth only 10–25% of the time and would need 7.5–9.7× the labels; the query-aware design covers 94–96% with each
  of the five models. Per review year it meets the coverage line with pplx-decider only (93.8%, worst tenth 90.3%). With
  the other four it misses the worst tenth (86–89%), as does every other design. The vote count alone needs 0.95–1.80×
  the query-aware design's labels.
- **One review carries the models' error.** The second most-voted review (16% of all votes) has 1–3 stars, and all five
  models call it positive (P(yes) .75–.99). Counted without labels, their answers overstate the vote-weighted share
  (64.9%) by 6–17 points, almost all of it from the 1% most-voted reviews. The vote-weighted error rate is 12 points above
  the plain one for every model, but with this much weight on a few reviews the test stays above its bar (p = .08–.11).
- **HAVING answers read from the intervals are honest, and DecideSQL's decide more groups.** Reading T7 from the
  per-group intervals, the wrong answers among the groups an interval decides are at most 3.4% for the design-based
  intervals and 2.5% for DecideSQL's. At the study's budget the design-based intervals decide 32–76% of the groups,
  DecideSQL's 80–98%. DecideSQL's own late rule, which decides every group, is wrong on 0.7–9.1% of them (on large-tier
  vehicles 18–43% of the number of true members).
- **Labelling until settled still pays off for a verdict.** For "at least 60% positive" per movie, betting confidence
  sequences settle the 500 movies with 3,224–3,295 labels and 0.04 wrong movies per draw. The fixed designs need 2.4–3.0×
  the labels for the same error, and DecideSQL's answer gets 18–43 movies wrong at every budget up to 1,960.
- **LLM labels do not replace people's.** With 20% of the texts labelled by an LLM, the intervals that cover the LLM's own
  answers also cover the human ones on 0 of 3–5 movie queries and 0–4 of 6–9 product queries, for every one of 14
  labellers including the three-vendor panel. On vehicles the intervals fail even against the LLM's own answers.
- **Against the expectations written before the run.** As expected: the query-aware design gains on the vote-weighted
  share with every model, DecideSQL's intervals miss on every large-tier vehicle query, labelling until settled pays off,
  and no LLM labeller suffices. Not as expected: the design-based intervals fail on the small vehicle tier; the
  query-aware design is less often valid than uniform sampling; it misses per review year with four of five models; and
  DecideSQL's intervals are valid on half of the per-root shares and honest on HAVING.

![Labels needed by each design on the third join](report/figures/p20_reuse.en.png)

*Labels each design needs to reach the query-aware design's error at 200 labels (10× = every review). Hollow: the
design's 95% intervals miss the coverage line at 200 labels.*

![LLM labellers](report/figures/p20_labellers.en.png)

*For each labeller and domain: of the queries whose intervals, built on the LLM's labels, cover the LLM's own answers,
how many also cover the human answers (20% of the texts labelled; n/a: fewer than 3 such queries).*

**What it means for `kevdb`.** Model-based counts need a design-based check: on this benchmark their errors were smaller
than the query-aware design's on 86 of 108 count queries at the same labels, but their intervals rarely held. Keep passing a join's count as the weight. The
per-group t-interval that `kevdb.allocation` shares with phases 16–19 needs a guard for groups with few positives, such as
an exact or betting interval; until then its intervals for rare events in small groups should not be trusted. An LLM's
labels are not a substitute for people's.

Cost: Jev $0.036 for 1,934 reviews (official API, 0.86 million input tokens); Kev-0.8B 82 s, free; downloads: DecideBench's
177 MB archive, its code and DecideSQL's (10 MB), and the first 153 MB of the 22.6 GB Electronics file. Machine time of the
run: 53 minutes for 7,451 settings × 2,000 draws with 14 processes.

### Phase 21: can the per-group intervals be made valid for rare labels?

Phase 20 found that the per-group 95% interval used since phase 16, and by `kevdb.allocation`, falls short where a group
has only a few rows of one label: when none of them is labelled, the interval sees no error and collapses. This phase
replays phase 20's draws with other intervals and asks whether one is valid on such groups without being wider
elsewhere, including under the query-aware design, whose rows have unequal chances of being labelled. Criteria:
[protocol/p21.txt](protocol/p21.txt), frozen before any rule was run on real labels; the plan and the check of earlier
work: [protocol/p21_plan.md](protocol/p21_plan.md).

**Data and draws.** Phase 20's 5,625 cells, replayed: the counts per group and shares per root on DecideBench's four
tiers with three decision models, under uniform, model-confidence, group-key, query-aware and fixed-per-fifth sampling,
and the third join with five models. The labels drawn, the estimates and the 2,000 draws per cell are phase 20's; only
the interval changes. In every cell phase 16's interval reproduced phase 20's results exactly.

**Intervals.** Besides phase 16's interval (T):
- D, the sure bound: where a group has fewer than five labelled rows, its share lies between what the labelled rows show
  and that plus every unlabelled row; elsewhere T, cut to that range.
- F, a variance floor: T, with the variance never below what it would be if each label were a coin with the model's
  calibrated probability, over every row of the group.
- W, Wilson's score interval on the effective number of labelled rows (Korn and Graubard's method).
- E, an exact count: T, except where a group has fewer than five labelled rows of either label. There it is the exact
  interval for that label's count; under unequal chances of labelling it assumes the worst placement of the label's
  unlabelled rows, and so stays exact.
- B, betting: as E, with phase 18's betting confidence sequence in place of the exact interval (uniform sampling only).

**Readings.** A rare-label group has at least one row of its rarer label but expects fewer than five of them labelled,
and at least two labelled rows in all. A rule is valid on rare labels if it meets phase 16's coverage line (mean
coverage at least 93%, the worst tenth of the groups at least 90%) on them and on the other groups at every budget. It
keeps its width if on well-sampled groups it is at most 10% wider than T. It repairs T if both hold on every tier.

**Result: phase 16's interval fails on rare labels under every design, and more so as labels grow. An exact count where
a group has fewer than five labelled rows of either label makes the intervals valid under all five designs, at most 10%
wider under uniform sampling (10.2% at one budget) and up to 1.44× at some budgets under the query-aware design. Wilson's
interval and the sure bound do not suffice; the variance floor and betting are valid but wider.**

![Each interval at its worst](report/figures/p21_rules.en.png)

*Each rule at its worst over the four tiers and every budget: the coverage of the worst tenth of rare-label groups,
against the largest width on well-sampled groups relative to phase 16's interval (T). Shaded: valid and at most 10%
wider. Betting was run under uniform sampling only.*

![Coverage of rare-label groups by the number of labels](report/figures/p21_budget.en.png)

*Coverage of the worst tenth of rare-label groups by the number of labels: phase 16's interval falls as labels grow,
the exact count stays near 99%.*

![The price of validity under the query-aware design](report/figures/p21_price.en.png)

*The exact interval's upper end for a group's rarer label when none of its rows is labelled, averaged over rare-label
groups: under the query-aware design 0.8–1.8× its value under uniform sampling. Which groups count as rare-label
differs between the designs, so the two lines are not paired group by group.*

- **Phase 16's interval misses more as labels grow.** Under uniform sampling at 20% of the tier, a tenth of the
  rare-label groups are covered 48% of the time or less on Vehicles S, 46% on Vehicles M, 86% on Movies S and 71% on
  Products S (77–95% on average). Under the query-aware design it holds on Products S only, and on the vehicle tiers
  falls to 62% and 54%.
- **The exact count repairs it.** It covers rare-label groups at least 98.9% of the time on average and 97.5% in the
  worst tenth, at every tier and budget under uniform sampling (99.3% and 98.3% under the query-aware design), and is
  valid under the other three designs too. On well-sampled groups it is at most 6% wider under uniform sampling except on
  Movies S at 200 labels (10.2%), so its verdict is "valid, wider" in 55% of the Monte Carlo resamples and "repairs" in
  the rest; with a fixed number per fifth it repairs. Under the query-aware design it is within 2% of T at the largest
  budgets but 17–44% wider at three budgets, where well-sampled groups still have fewer than five labelled rows of a
  label in many draws.
- **Validity costs little more under the query-aware design.** Where none of a group's rare rows is labelled, the exact
  interval reaches 0.8–1.8× as high as under uniform sampling, not the 3–6× expected. A likely reason (post hoc): a
  share cannot exceed 1, and under uniform sampling the upper end already averages 36–77%.
- **The other repairs are wider, or not valid.** The variance floor is valid on every tier under both designs but
  11–21% wider under uniform sampling and 16–33% under the query-aware design; betting is valid and up to 19% wider.
  Wilson's interval falls below the worst-tenth line as labels grow (89–90% at 20% of the tier; 86% on Products S at
  200 labels) and holds only on Movies S and Products S under the query-aware design; the sure bound holds on one or
  two tiers.
- **HAVING answers stay honest, and phase 20's open readings close.** For "groups with at least k" (T7), every rule's
  answers are honest on all 72 instances under every design; the exact count decides 43% of the groups under uniform
  sampling, T 48%. Read with the exact count, the variance floor or Wilson's interval, none of phase 20's 108 count
  readings is left "not reliable": the query-aware design pays off on 66 (41 with T) and not on 42 (27).
- **Weighted shares (the third join).** The exact count does not apply to weighted outputs. Wilson's interval and the
  sure bound keep the vote-weighted share as it was, with all five models; the variance floor is 1.1–2.6× wider there,
  and repairs the per-year shares with four of the five models (with the fifth, T already holds at 200 labels) at
  1.3–1.8× T's width at 200 labels.
- **Against the expectations written before the run.** As expected: T fails on every tier under uniform sampling; the
  exact count, the variance floor and betting are valid on rare labels on every tier; the sure bound is at best partial;
  every rule keeps HAVING answers honest, and the valid ones decide fewer groups than T. Not as expected: the exact
  count, the variance floor and betting are more than 10% wider somewhere (the exact count under uniform sampling by
  0.2 points); validity costs 0.8–1.8× under the query-aware design, not 3–6×; T holds on Products S under the
  query-aware design; and Wilson's interval fails under uniform sampling.

**What it means for `kevdb`.** For per-group counts and shares, use an exact count interval wherever a group has fewer
than five labelled rows of either label: it closes the gap phase 20 found under every design, at little cost in width
under uniform sampling and up to 44% at some budgets under the query-aware design. For weighted shares there is no exact
interval here; the variance floor is the valid choice, at 1.3–1.8× the width. `kevdb.allocation` is unchanged in this
phase; it has given the exact count since 17 December 2026 ([docs/allocation.md](../../docs/allocation.md)).

Cost: none; no model was called and nothing was downloaded. Machine time of the run: 2.5 hours for 5,625 settings ×
2,000 draws with 14 processes.

### Phase 22: the weighted draw as the baseline, and where intervals break

Two questions for the analysis paper. Phases 16–20 compared every design with the query-aware one; the plain baseline is
the weighted draw, labels drawn in proportion to each record's weight in the answer (Kim 2026; `kevdb.allocation`
without the model's uncertainty). What does each design need against it, and what does the model add, in the design
and in the estimate? Second, labelling where the model is unsure broke the coverage of pgdocket's counts (its #18) but
not of phases 16–19: is there one quantity that says where intervals break? Criteria:
[protocol/p22.txt](protocol/p22.txt), frozen before any design or reading was run on real labels; the plan:
[protocol/p22_plan.md](protocol/p22_plan.md). Close earlier work found on the way: Koomullil (arXiv 2611.13215, November
2026) draws the texts behind a dollar total in proportion to dollars times the predicted error: 2.1× lower RMSE than
drawing by dollars alone at 100 texts with a calibrated predictor, and 42% lower in a two-phase version that counts its
pilot. It reports institution-level intervals that under-cover at every size tested, and that independent readers move
the estimated total by 2.7 times its sampling interval.

**Data and designs.** The frozen cells of phases 16–21, re-read with the weighted draw (QU) as the reference. New: the
same weighted draw with the labels only (no model in the estimate, no uniform fifth), on every weighted query, 2,000
draws paired with the earlier designs; and each model's answers counted without labels. For every output of every
cell, the expected number of labelled rows on which the model is wrong (λ_err), and of those carrying half of the
estimate's variance (λ_half). pgdocket's 45 cells of #18 (500 Kubernetes issues, read only) replayed with phase 16's
interval and phase 21's exact count.

**Result: on citations and on helpful votes the record's weight does most of the work and the model's answers in the
estimate do the rest. Designs that ignore the weight need 8.9–11.4× the labels on citations where their intervals hold,
and miss the coverage line on votes; the weighted draw without the model needs 1.4–5.0×; the model's uncertainty adds
1.18–1.37× on phase 19's votes, 1.30–1.80× on DecideBench's with three of five models, and nothing on citations. Where
intervals break is not predicted by the number of labelled errors, and the exact count does not repair pgdocket's
uncertainty-guided cells.**

![Labels each design needs relative to the weighted draw](report/figures/p22_baseline.en.png)

*Labels each design needs for the weighted draw's error at the phase's primary budget (1,000 labels; DecideBench 200),
relative to the weighted draw. Hollow: the design's intervals miss the coverage line there. \* Simulated reuse
(phase 16).*

![Labels needed to beat the answer without labels](report/figures/p22_breakeven.en.png)

*Labels each design needs before its typical error is below that of Jev's yes answers counted without any label.*

![Coverage against the expected labelled rows where the model is wrong](report/figures/p22_lambda.en.png)

*Coverage of phase 16's interval by the expected number of labelled rows where the model is wrong (left), and of those
that carry half of the estimate's variance (right): mean over all outputs of phases 16–21 in each range (94% of them
from DecideBench's per-group queries), and pgdocket's 45 cells. Dashed: 93%.*

- **The weight does it on every real join.** On citations the designs that ignore it need 8.9–11.4× the weighted draw's
  labels where their intervals hold (the topic shares with Jev); per citing year and with Kev-0.8B they miss the line.
  On votes they miss it everywhere: at the primary budget they cover 90–92% of the time per Amazon category, 82–87% per
  review year and 10–25% on DecideBench's vote-weighted share. Per review year on DecideBench the weighted draw itself
  misses the line, with all five models, as in phase 20. On phase
  16's movie reviews the weight pays off only with heavy simulated reuse (9–15×); for box-office weights, the genre join
  and light reuse the group key is within 0.76–1.30×.
- **The model counts more in the estimate than in the design.** Drawn by weight, with no uniform fifth, and estimated
  from the labels alone, the answers need 1.7–1.8× the labels on citations with Jev (1.4× with Kev-0.8B), 4.6–5.0× on Amazon votes and 3.1–3.6× on
  DecideBench. The model's uncertainty in the design adds 1.18–1.37× on Amazon, 1.30–1.80× with three of five models on
  DecideBench, and nothing on citations (0.99–1.06×).
- **A few labels drawn by weight beat the answer without labels.** On citations the weighted draw and the query-aware
  design beat Jev's counted answers from 5–7 labels, on DecideBench's overall share from under 2; the designs that ignore
  the weight need 145–205 and 680–1,240.
  On Amazon, where Jev's counted answers are close, it takes 165–620 labels (1,450–7,350 when the weight is ignored).
- **No single count of labelled errors says where the interval fails.** Over all outputs, phase 16's interval covers
  81% of the time below half an expected labelled error and still only 93% with 20 or more; the design adds nothing
  beyond that count. By λ_half the means split more sharply, 82–90% below 1 and 95–96% from 1 up, but per phase
  (post hoc) the split holds on citations, votes and DecideBench and not on phase 16, whose outputs with λ_half below 1
  cover 97% of the time.
- **KevDB's interval does not rescue pgdocket's uncertainty-guided cells.** On pgdocket's data with uniform labels,
  phase 16's interval covers 89% of the time on average (#18's research interval 83%, the exact count 93%). Under its
  uncertainty-guided design both fail (83% and 76%), and the exact count leaves 19 of the 45 cells below 93% (lowest
  59%): in 14 of them it applies in fewer than 3% of the draws, because every label has five or more labelled rows. 19
  of the 22 cells where phase 16's interval covers less than 90% have λ_half below 1 (post hoc).
- **Against the expectations written before the run.** As expected: the weight does it on citations, Amazon votes and
  DecideBench's overall share; the model's uncertainty adds on votes and not on citations; the model in the estimate
  adds on votes. Not as expected: per review year on DecideBench the weighted draw is not reliable; the model in the
  estimate also adds on citations with Jev; designs that ignore the weight need hundreds of labels to beat the answer
  without labels; one count of labelled errors does not explain coverage, and the design adds nothing beyond it;
  phases 16 and 19 had many outputs with few labelled errors at their primary budgets; the exact count does not repair
  pgdocket's cells.

**What it means for `kevdb` and the paper.** The baseline is the weighted draw, credited to Kim (2026), with
Koomullil (2026) for weight times the predicted error. What these phases add is evidence on citations and on helpful
votes in two samples: the weight carries the gain, the model's answers in the estimate are worth 1.4–5.0× the labels,
and its uncertainty in the design is worth 1.18–1.80× on votes (on DecideBench with three of five models) and nothing on
citations. On check 2 of the owner's plan, this narrows the contradiction without explaining it: pgdocket's
uncertainty-guided cells fail with KevDB's own interval too, so the estimator is not the cause, and under uniform labels
the research interval of pgdocket's #18 covers 83% of the time and KevDB's 89%, both below the line. No count of
labelled errors fixed in advance predicts the failures; a quantity chosen after the run (λ_half) separates three of the
four data sources.
KevDB's three joins, with every draw of the weighted and query-aware designs, are exported for pgdocket's
`estimate --weight` (`out/database/p22/export`, local only, no text); the export reproduces the frozen cells exactly.
`kevdb.allocation` is unchanged.

Cost: none; no model was called and nothing was downloaded. Machine time of the run: 4 minutes with 14 processes.

### Phase 23: are the movie-review "errors" the model's or the label's?

Phases 16–22 count every disagreement between Jev's answer and a critic's score as Jev's error. A review in this data is
a short quote (median 146 characters), while the score belongs to the critic's whole review. This phase reads a blind
sample of the disagreements to see how often the quote itself reads the way Jev answered. Criteria:
[protocol/p23.txt](protocol/p23.txt), frozen before any review was read; the plan:
[protocol/p23_plan.md](protocol/p23_plan.md).

**Data and procedure.** Of phase 16's 15,388 movie reviews, Jev's yes/no answer differs from the critic's score on
1,362 (8.9%). All 119 where Jev was confident (P(positive) at least .9 or at most .1), 131 of the other 1,243, and 50
agreements as controls were shuffled and shown one at a time as text only, with no movie, critic, score or answer. The
owner answered Jev's question, "Is the movie review positive?": positive, negative, or can't tell from the text. Shares
over the 1,362 combine the two strata; their 95% intervals come from the less confident stratum's sample.

**Result: most of Jev's disagreements with the critics' scores are not misreadings. The text reads as the critic scored
it on 22% of them, as Jev answered on 35%, and does not say on 43%. Where Jev was confident, the text sides with Jev on
76% and with the score on 4%.**

![How the review text reads where Jev and the critic's score disagree](report/figures/p23_audit.en.png)

*How one reader read the review text alone, for the disagreements between Jev's answer and the critic's score. The
confident row is every such review; the other two are estimates from the sample.*

- **The text sides with Jev on a material share.** 35% of the 1,362 disagreements [28–42%]: 76% of the 119 where Jev
  was confident, 31% of the others [24–38%].
- **Jev misread about a fifth.** The text reads as the critic scored it on 22% [16–29%], and on 4% of the confident ones.
- **The reader is not the source.** On the 50 agreements the reading departed from the score once (2%) and could not
  tell twice.
- **Against a reader of the same text Jev agrees more often than against the scores:** on 95% of the reviews with the
  unclear ones left out (89% if they count against Jev), against 91% with the scores.
- **Against the expectations written before the reading.** As expected: the share siding with Jev is material, larger
  where Jev was confident, and well above the reader's departures on agreements. Not as expected: the text did not say
  on 43% of the disagreements (15–30% expected), and the two directions of disagreement do not differ.

**What it means for `kevdb` and the paper.** The truth of phases 16–22 stays the critic's score, so their estimands, the
shares of positive scores, are unchanged. What changes is the wording: on these reviews the "model errors" are
disagreements with a score that the quoted text often does not support, and the confident errors behind the interval
failures of phases 20–22 are mostly quotes that read as Jev answered. The paper should call them disagreements with the
label, defined as the truth, not misreadings by the model.

Cost: none; no model was called and nothing was downloaded. The owner's reading took under 50 minutes.

### Phase 24: do the numbers rest on a few reviews, a lenient coverage line or simulation noise?

The readings of phases 17–22 come from joins where a few records carry much of the weight (one review holds 29% of
DecideBench's votes), from a coverage line of mean 93% and 10th percentile 90%, and from simulations with Monte Carlo
error. This phase measures each, and draws the sample for a second reader of phase 23. Criteria:
[protocol/p24.txt](protocol/p24.txt), frozen before any reading was run on real labels; the plan:
[protocol/p24_plan.md](protocol/p24_plan.md).

**Data and procedure.** No new data and no model. Kish's effective number of rows behind each weighted output, from the
weights alone. The two helpful-vote joins (phase 19's 20,000 Amazon reviews, DecideBench's 1,934) run again without the
1, 10 and top 1% most-voted reviews of each category: 2,484 new cells of 2,000 draws, read with phase 22's rules. Every
reading of phases 20–22 repeated at a strict line, mean at least 94% and 10th percentile at least 92%. Each headline
number resampled 2,000 times within its Monte Carlo error, as in phase 18. For phase 23, 100 of its 300 reviews drawn
for a second reader; that reading is pending.

**Result: the gain of drawing by weight does not rest on a few reviews, but its size does. With every review the designs
that ignore the votes miss the coverage line on both helpful-vote joins. Without the 10 or 1% most-voted reviews of each
category they mostly meet it per Amazon category and on DecideBench's share, and need 1.8–6.6× the weighted draw's
labels (1.8–4.6× without the top 1%); per Amazon review year they still miss it. At the strict line the readings on
citations and Amazon votes stand; on DecideBench's vote-weighted share the weighted draw itself misses it with four of
five models. The Monte Carlo standard error of every headline multiple is under 3% of its value.**

![Labels the designs that ignore the votes need as the most-voted reviews are left out](report/figures/p24_robustness.en.png)

*Labels each design that ignores the votes needs for the weighted draw's error at the primary budget (Amazon 1,000
labels, DecideBench 200), relative to the weighted draw, with the most-voted reviews of each category left out. One mark
per model (Amazon: Jev and Kev-0.8B; DecideBench: five), lines through the medians. Hollow: the design's intervals miss
the coverage line. On DecideBench 9.7× is every review.*

- **A few reviews carry DecideBench's share.** Its 1,934 reviews count as 8.7 effective ones; at 200 labels the weighted
  draw labels for certain the 43 that carry 72% of the votes. Without the top review they count as 17, without the top
  10 as 256. Amazon's categories count as 115–2,128 effective reviews, the citation outputs as 310–1,406 papers.
- **Without the top reviews the weighted draw still needs the fewest labels.** On DecideBench the designs that ignore the
  votes miss the coverage line with every review and without the top one; without the top 10 or 1% they meet it with
  most models and need 1.8–5.0×. On Amazon per category they miss it with every review and without the top one, meet
  it without the top 10 (but U with Kev-0.8B) and need 4.3–6.6×, and 2.2–3.9× without the top 1%; per review year they
  miss it at every k, covering 82–87% with every review and 91–93% without the top 1% (worst tenth 77–87%). What the
  model adds keeps its reading at every k: in the estimate (3.0–5.3×), and in the design but for elephant on
  DecideBench without the top 10.
- **At the strict line the conclusions hold except on DecideBench's weighted share**, where the weighted draw covers
  93.5–93.8% with four models and 94.0% with Jev:

  | Reading | Paper's line (93% / 90%) | Strict line (94% / 92%) |
  | --- | --- | --- |
  | The weight does it: citations, Amazon votes | 6 of 6 and 4 of 4 pairs | the same (on citations, in validity on all 6) |
  | The weight does it: DecideBench's weighted share | 5 of 5 models | 1 of 5: the weighted draw misses with four |
  | The model's uncertainty adds: Amazon votes | 4 of 4 pairs | 3 of 4 |
  | Phase 20: count queries meeting the line, of 108 | design-based 68–88, DecideSQL 10 | 64–84, 8 |
  | Phase 21: the exact count valid on rare labels | every tier and design | every tier and design |
  | pgdocket's data, uniform labels: #18's research interval, T, E | 83%, 89%, 93% | all below 94% |

- **Monte Carlo error is small next to the effects.** Each number resampled within its own simulation error; the last
  column is the share of resamples in which the reading drawn from it holds:

  | Headline number | Value | Monte Carlo SE | Reading holds |
  | --- | --- | --- | --- |
  | Labels U, C and G need on citations, against the weighted draw, where they meet the line | 8.9–11.4× | at most 0.9% | 100% |
  | Coverage of U, C and G on DecideBench's weighted share | 10–25% | at most 1.0 point | 100% |
  | The weighted draw with the labels only, against it with the model | 1.4–5.0× | at most 1.8% | 58% (each 82–100%) |
  | The weighted draw against weight × uncertainty | 0.95–1.80× | at most 2.7% | 72% (each 86–100%) |
  | Labels U, C and G need to beat the answer without labels | 145–7,353 | at most 9% | 100% |
  | Phase 20: count queries meeting the line, of 108 | 68–88; DecideSQL 10 | about 1 query | 100% |
  | DecideSQL's coverage of groups with more than ten positives | 67% | under 0.1 point | 100% |
  | The exact count on rare labels, worst mean and 10th percentile | 98.9%, 97.5% | at most 0.2 point | 100% |
  | The exact count's width against T, uniform sampling | 1.10× | 0.7% | 55% |
  | pgdocket's data, uniform labels: #18's research interval, T, E | 83%, 89%, 93% | at most 0.2 point | 100% |

  For the two rows of the model's contribution the reading is every member's class at once (adds, a little, no gain).
- **Against the expectations written before the run.** As expected: DecideBench's effective number is below 10 and every
  citation and Amazon category output's at least 30; the weight does it at every k on Amazon; on DecideBench the weighted
  draw or weight × uncertainty misses the strict line; the design-based intervals meet it less often and still far more
  often than DecideSQL's; the exact count meets it everywhere; Monte Carlo errors are under 10%, and phase 21's width
  reading holds in about half the resamples. Not as expected: the rows labelled for certain carry 34% and 36% of the
  votes in two Amazon categories, not under a quarter; without the top 1% the designs that ignore the votes still need
  1.8–4.6× on DecideBench, not under 1.5×, so the gain does not rest on those 19 reviews; on citations and Amazon votes
  three readings change at the strict line.

**What it means for `kevdb` and the paper.** The weight's gain holds without the reviews that carry the most votes, so
it is not one or a few rows; its size is. The paper should give each multiple with the weights' effective number and the
range without the top reviews. The coverage line decides one reading, DecideBench's weighted share, where the weighted
draw covers 93.5–94.0%: the paper states its line and gives the strict one beside it. DecideSQL's count intervals meet
the strict line on 8 of 108 queries, the design-based ones on 64–84. Monte Carlo errors can stand beside the numbers;
two readings sit at their threshold and are worded as such: Kev-0.8B on citations (pays off or gain in validity: 43%)
and the exact count's width under uniform sampling (1.10×, "valid, wider" in 55%). `kevdb.allocation` is unchanged.

Cost: none; no model was called and nothing was downloaded. Machine time: 4 minutes for the cells with 14 processes and
10 for the analysis.

## Limitations

- Two datasets and one LLM as upper model. The published systems' times and costs were measured in 2025 with Gemini 2.5
  Flash; only their quality is directly comparable.
- The movie data's truth is the critic's overall verdict, not the sentiment of the text itself; the restaurant questions
  are first drafts written from category names and clearly diverge from the labelling guidelines (for example "service"
  vs "staff"). No question was edited against the truth, so accuracy on both datasets is low, equally for every model.
- LIMIT queries look at 5–10 rows, so one row moves F1 by 0.1–0.2.
- LLM timings depend on concurrency and the network at the time and were measured once.
- Selectivity and ordering were not wired into DuckDB's optimizer; they were computed by replaying collected judgements.
- All datasets are public, so the models may have seen them in training.
- GoEmotions was downloaded but not used: after the pre-check the ordering experiment was not run by the rules, and a
  third dataset was no longer needed.
- Phase 6: one machine, three datasets, one version per model. The questions are the first drafts written for Jev and
  were not adapted to any model, which hurts Laya English. Clef-flash ran on PyTorch's Mac GPU backend, not the NVIDIA
  setup it is officially tested on, so its speed here says nothing about a GPU server; Kev ran on MLX. Throughput was
  measured one request at a time, without batch APIs. The 27B Clef and Kev do not run on a 64 GB machine and were not
  tested.
- Phase 7: one machine, two models. The memory budget was measured in that machine's state at the time (other programs
  held about 20 GB) and must be re-measured elsewhere. The cache lives in the server's memory and is lost on restart; it
  is not stored in DuckDB. The cache experiment and Jev's long-document reference ran at concurrency 1; the Jev API
  supports concurrency, and concurrent throughput was not measured. The long documents are joined reviews, the questions
  new first drafts and fairly easy, and the quality reading covers only 40 documents; Kev-0.8B's closeness to Jev on these
  three questions says nothing about others. Kev-0.8B's whole-table cache took 43.5 GB and its three main datasets varied
  by 20–30% between passes; speed-ups are medians. The bars were written after the probe on made-up rows, when "long
  documents at least 3× faster" was already likely to pass. The SemBench references (Jev, LLM) were measured on 7 October.
  The validation and test splits of the matching data share a few identical pairs (label pool and test set overlap by 8,
  30 and 9 pairs); fitting uses only the first 200 pool pairs, so the effect is negligible. Electricity and hardware are
  not counted.
- Phase 8: both datasets are record matching and public for years; one version per model; multiple choice on one dataset
  only; candidates fixed at the top 10 of full-text search. Kev-4B ran only 400 left records, so its F1 intervals span
  ±2–3 points. Times measured once on one Mac; Jev's include the network. No LLM arm (the OpenRouter balance was used up),
  so generative models were not tested with these forms. "Jev bills about 300 more tokens per request" subtracts the two
  backends' own counts, whose tokenizers may differ. The 50% cost bar was set before measuring; Kev-4B's Q missed it at
  53% and 59%. The "at most one" results are post hoc.
- Phase 10: each arm was trained once with one seed and 2,000 pairs per dataset. Three of the four datasets are
  products, so the reading on a new question rests on one fold (dblp-acm). The benchmarks have been public for years and
  may be in the base models' training data, which affects released and fine-tuned checkpoints alike. Training ran in full
  precision on Apple's GPU, not with the released recipe's bf16 on NVIDIA GPUs. The guard covers three sets only. The all
  arm's test splits share most of their records with its training data. Kev-0.8B was trained without and Kev-4B with the
  shape padding of the rule-8 fix below, so the two models also differ in their random dropout draws. The recorded
  training time of Kev-4B's loo-abt-buy includes a 37.6-hour pause.
- Phase 11: one seed per arm and one held-out dataset. domains adds new kinds of record and new questions at once, so it
  cannot say which of the two helps. domains and pubs also add 1,156 and 2,000 training pairs, and no arm with as many
  extra product pairs was run. DBLP-GoogleScholar shares its DBLP side with dblp-acm: pairs with a record that occurs
  verbatim in dblp-acm's test split were dropped, but the same paper can appear written differently. The three new
  questions are first drafts.
- Phase 12: one seed per run; the test sets are small (59–152 matches), so F1 intervals span ±0.04–0.10, and n\* is
  only resolved to the budgets 0, 100, 300 and 1,000. The released starting point was run at 300 and 1,000 only. The split
  keeps records written identically on one side, but the same product written differently can fall on both. The test
  pairs include only the 600 validation pairs Jev was asked, because answering the rest would have needed paid requests.
- Phase 13: two more seeds per arm only, and four arms. Kev-0.8B's seeds 2 and 3 also went through the padding launcher,
  which its seed-1 runs predate, so a difference between them may come from either. Phase 10's five checkpoints share
  seed 1 and are therefore not independent draws.
- Phase 14: three arms and one model. It separates seed 1 from the padding, not the replay sample from the record order,
  which one seed fixes together.
- Phase 16: two datasets of 15,388 and 3,949 rows, not millions; designs are compared at the same share of the table.
  Heavy reuse by a join is semi-synthetic (real labels and answers, simulated repetitions); the real join repeats a review
  at most six times. The pilot share was fixed at 30% (15% and 50% are reported beside it). The human labels are the
  truth by definition; on movie reviews they are the critic's verdict, which the snippet does not always reveal. A
  label's price is not known, so budgets are counted in labels; the three-tier reading assumes a price of 100 model
  calls. Second models exist only on subsets (5,001, 1,851, 1,000 and 546 rows), so those readings run on the subsets.
- Phase 17: one field (computer science), five months of 2020 and five topics. The authors' primary category is a choice
  among overlapping fields, so the models disagree with it more than with a crisp label; that lowers accuracy, not
  validity. The citation counts are OpenAlex's as fetched on 1 November 2026: incomplete (in a 100-paper check they
  reached 91% of Semantic Scholar's), and a published version kept apart from the arXiv record is joined through DOIs and
  a title check, which can miss or mismatch a few; a new fetch reads newer counts. Labelling capped papers for certain
  was set on simulated labels. The sequential comparison uses phase 16's movie reviews and one kind of confidence
  sequence; for the 60% verdict it extrapolates the fixed designs beyond 12,000 labels.
- Phase 18: the sequential designs were compared on one dataset (phase 16's movie reviews) with one betting rule; other
  bets, or another split of the error rate between the two sequences, could do better. For the verdict the fixed designs
  are extrapolated beyond 12,000 labels. The Monte Carlo resampling is post hoc and treats the designs as independent,
  though they share random numbers, so its intervals for multiples are conservative.
- Phase 19: four categories of one store, and only reviews with at least one helpful vote; the vote counts are those of
  the 2023 dump. The star rating is a crisp label that both models predict well (95%), unlike phase 17's topics, so the
  two joins differ in more than the weight; with one join showing more errors on the most-reused records and one not,
  which data show the pattern is open. The population is 20,000 of the 109,373 reviews with a vote. The dataset states no
  license, so it is used locally and not redistributed.
- Phase 20: DecideBench recorded the decision models at the larger tier for vehicles only, so the third join (1,934
  reviews) and the movie verdict run on the small tier; tier sizes and budgets differ from the plan. The study's code was
  not run: its builders and DecideSQL's calibration and aggregates were ported and checked against DecideSQL's own
  functions on simulated inputs. DecideSQL's answer is computed on the study's sample only, with its default interval.
  The per-group intervals of phases 16–19 under-cover groups with few positives (GMC's 316 small-tier complaints, one of
  them a fire, are covered 56–80% of the time at 20% labelled, depending on the decision model); the estimator was kept
  as pre-registered and the failure is reported.
  The third join's population is a sample of Electronics (DecideBench samples products by their number of reviews), and
  one review carries 29% of the votes. The decision models may have seen these public reviews in training. The Amazon
  data state no license and are used locally only.
- Phase 21: a replay of phase 20's draws only, on DecideBench's tiers and decision models, at phase 20's budgets. The
  exact interval covers unweighted per-group counts and shares; for weighted shares only the variance floor was valid.
  The rare-label class uses each row's average chance of being labelled, which an analyst does not know in advance; it
  sorts the groups for the analysis, while the rules switch on the labelled rows alone. The width readings rest on 20 to
  a few hundred well-sampled groups per budget (the exact count's 10.2% on 30). Betting ran under uniform sampling only.
- Phase 22: most of the comparison with the weighted draw re-reads numbers phases 16–20 had published; new are the
  labels-only weighted draw and the answers without labels. The readings of where intervals break pool every output of
  phases 16–21, and 94% of them are DecideBench's per-group outputs; the splits by phase are post hoc. pgdocket's 45
  cells had been seen with #18's research interval before the standard was written. G's chances are averaged over 200
  draws. The export carries no text and stays local, since the Amazon reviews state no license.
- Phase 23: one reader, the owner, who knows the project; blinding hides which reviews are disagreements but not how
  ambiguous a text is. The quotes are not the whole reviews, so "the text reads as Jev answered" says the quote misleads,
  not that the critic's score is wrong. With 43% unclear, the shares siding with the score or with Jev are each lower
  bounds. The texts state no license and stay local.
- Phase 24: the leave-out removes the most-voted reviews only, per category, and redraws; it is not a resampling of
  the population. The strict line is one alternative line, and phase 21's width readings select their outputs by the
  same line, so some become unassessable. The Monte Carlo resampling treats each stored summary as normal or binomial,
  as phase 18. Part A reads no label, so its values were seen in the rehearsal before the freeze. The second reading of
  phase 23 is pending.
- Phase 9: 128 reviews of one movie and one pair of opposite questions; the truth is the critics' overall verdict, not the
  text's sentiment, so no form reaches a high F1. Pairs are not independent, so intervals resample reviews. Kev-4B ran one
  question and one k. Times measured once. Packing with the second review kept in the state (phase 8's S) was not tested,
  so whether some packed form preserves this question's answers is unknown.

## Pre-registered criteria and deviations

The primary analysis, success criteria and stopping rules of each phase were written before the run and are kept in
[protocol/](protocol/) (with checksums of the scripts at the time). Deviations and post-hoc additions:

- In the qualification test, 1–3% of the answers of routes with reasoning on were cut to empty by the token limit; the
  limit was raised and those rows re-asked, with the selection rule unchanged.
- Phase 1 had a metering error: requests that failed twice in a row were not counted as failures, so 35 rows across 6 of
  the LLM and cascade results were computed without an answer. A replay check (`p1_movie.py verify`) was added and the rows
  re-asked; mean quality is unchanged to three decimals, and Jev's results are unaffected.
- Phase 3's stratified sample initially drew one label more or less than n; it was fixed to exactly n with an independent
  random stream, moving the primary simulation from 2.61 to 2.53 (theory 2.62).
- Added afterwards: phase 1's `Q*p` variants, the packing comparison (question D) and the cascade replay with the packed
  LLM as upper model. Question D's pre-written reading was "packed accuracy within 1 point of one by one"; the LLMs came
  out 2–4 points higher, which fails the literal reading but in the favourable direction.
- Phase 6 ran without deviation: in one go, no interruption, no failed requests. Changes to the subjects and analysis
  before the start are dated in protocol/p6.txt: the hosted Clef was not run (paid), Clef-flash was run locally instead,
  that day's Jev was added as a control group, and Laya multilingual was added the day before the start. After the
  experiment, Laya was dropped from the candidates (results kept; scripts no longer install or run it by default) and a
  post-hoc breakdown was added (`p6_breakdown.py`).
- Phase 7: at the start the owner decided to use as much memory as possible, to add Kev-0.8B and to add Jev's
  long-document reference; all were revised into protocol/p7.txt with checksums before collection (the cache budget
  changed from a fixed 24 GB to 90% of each model's probed limit, so the short-text rows went from 300 to 580). Four
  deviations during execution: the first start failed at once without sending a request (a log statement failed under
  another locale) and was restarted after the fix; midway the owner postponed Kev-0.8B, so Kev-4B's analysis preceded
  Kev-0.8B's collection instead of following all collection; the last line of the analysis script misstated the cost and
  the report was reissued with all other numbers unchanged; "from which question on it beats Jev" is post-hoc
  arithmetic. Both models' collections ran in one go without interruption or failed requests: Kev-4B on 12 October
  (4 h 8 min), Kev-0.8B on the owner's instruction on 13 October (1 h 54 min), with the settings as frozen.
- Phase 8 ran without deviation: in one go, no interruption, no failed requests. The background of protocol/p8.txt
  originally said JEVDB asks pairwise, which is wrong: its star layout puts candidates into one request as separate
  questions, which is Q here. This is corrected at the end of that file; no bar or verdict depends on it. Added
  afterwards: the `jev_match` function and its replay on both datasets, and the four analyses of `p8_posthoc.py`.
- Phase 9 ran without deviation: in one go, no interruption, no failed requests. The 99.0% order bar is higher than
  Jev's own repeat agreement on these two questions (98.1–98.8%), which only the post-hoc questions measured; this is
  recorded at the end of protocol/p9.txt, and the verdict rests on the quality bar. Added afterwards: the two extra sets
  of questions and the four analyses of `p9_posthoc.py`.
- Phase 10: on Apple's GPU the trainer's memory grew with every new input length (Kev-0.8B's 8,000-record runs peaked
  at 38.9–40.5 GiB; Kev-4B passed the run's 41 GiB guard after 2,160 records). Under rule 8 every later training run (all
  of Kev-4B) went through [p10_kev_train.py](p10_kev_train.py), which applies Kev's own eval-mode padding to multiples of
  64 tokens during training as well: memory then stayed at 28–32 GiB, and with dropout switched off the trained weights
  change only at rounding level (2.2e-4 of the update); with dropout on, only the random dropout draw changes. The memory
  probes behind this are [p10_memprobe.sh](p10_memprobe.sh). Interruptions, none of which changed a training record, a
  request or an answer: the owner stopped phase 1 during Kev-0.8B's all arm, which was retrained from the start (rule 7);
  the memory guard stopped Kev-4B's first loo-abt-buy run, retrained after the fix (rule 7); the owner paused Kev-4B's
  loo-abt-buy for 37.6 hours by freezing its processes and resumed them, so the same computation continued. Every arm of
  both models was collected with no unanswered request and no failed server. All of it is recorded in protocol/p10.txt.
- Phase 11 ran without deviation: in one go (18.6 h), no interruption, no unanswered request, no failed server. The
  domains result contradicts the expectation written before the run and is reported as measured.
- Phase 12 ran without deviation: in one go (14.1 h), no interruption, no unanswered request, no failed server. The
  owner's first "start" came while phase 11 was still running. A start queued for after phase 11 was stopped on the
  owner's word before it had started anything, and the rehearsal and run followed the owner's next instruction.
- Phase 13 ran without deviation: in one go (21.1 h), no interruption, no unanswered request, no failed server. Before
  the freeze, the layout of the analysis' reading lines was fixed after the rehearsal; no number or rule changed.
- Phase 14 ran without deviation: in one go (5.2 h), no interruption, no unanswered request, no failed server. Before
  its rehearsal there was a false start. The training script, copied from phase 13's, still tested phase 13's rehearsal
  variable, so the first rehearsal run loaded phase 10's real training file. It was stopped 35 s in, before any training
  step, with nothing saved or asked. The script was fixed, a test now checks every phase's rehearsal variable, and the
  rehearsal was repeated from empty folders. All of it is recorded in protocol/p14.txt.
- Phase 16 had one deviation. After the first formal run, a bug against the frozen interval rule was found: an output
  with no labelled row where it varies got a zero-width interval at the cheap model's estimate, which the rule allows only
  when every row of the output is labelled. It was fixed, recorded in protocol/p16.txt, and every setting was run again;
  no primary reading changed (the first run is kept). Before the freeze, three rules were set on simulated labels in the
  rehearsal: Student's t intervals (normal ones covered the smallest movies 88% of the time), the error decomposition
  only on group queries, and the second-model line read on the query-aware design. After phase 17, the multiples beyond
  each query's largest budget were recomputed with phase 17's rule: the frozen rule extrapolated with slope −1, ignored
  the finite population and could ask for more labels than there are reviews. The per-group savings fell from 7–12× to
  4.3–7.4× and the heavy-join ones from up to 21× to up to 13×; no reading changed (recorded in protocol/p16.txt).
- Phase 17 ran without deviation: in one go, no interruption, no unanswered request (Jev and Kev-0.8B answered all
  20,158 papers). Before the freeze, three rules were set in the rehearsal on simulated labels: papers the allocation caps
  at one are labelled for certain (with phase 16's mixture the intervals covered 92%, the worst tenth 88–89%), the budgets
  run to 16,000 labels, and labels needed beyond the largest budget uses the finite population (phase 16's slope gave more
  labels than there are papers). While the data were fetched, the fetch changed how it asks Semantic Scholar (its limits
  without a key) and how it matches OpenAlex records to papers; no label or answer was read. A server test before the
  freeze showed three papers' categories next to Kev-0.8B's answers; protocol/p17.txt discloses it.
- Phase 18 ran without deviation: 9 of 9 settings in one go, in one process (the command sandbox refused a process
  pool). Its Monte Carlo part ran before part B's standard was written and is labelled post hoc.
- Phase 19 ran without deviation: in one go, no unanswered request (Jev and Kev-0.8B answered all 20,000 reviews). A
  20-review cost probe ran before the standard was written; its answers were not looked at. In the rehearsal on simulated
  labels, the query-aware design with Kev-0.8B missed the coverage line per year (92.5%, worst tenth 89.6%); the standard
  was not changed, and protocol/p19.txt discloses it.
- Phase 20 ran without deviation after its freeze: in one go, no unanswered request (Jev and Kev-0.8B answered all 1,934
  reviews). Before the freeze it differed from its plan: DecideBench has no larger-tier recordings for movies and products,
  so the third join and the movie verdict run on the small tier; HAVING is read from the count and share intervals
  instead of sequential designs and the study's selection rules, which its code applies to set queries only. The
  rehearsal on simulated labels settled four rules: the study's sample draws a fixed number per fifth (drawn
  independently it was identical to the uniform design); the "valid from" budgets and coverage by count were added;
  the LLM reading moved to 20% of the tier, among queries where the intervals cover the LLM's own answers; every tier
  runs 2,000 draws. protocol/p20.txt records all of them.
- Phase 21 ran without deviation after its freeze, in one go; phase 16's interval reproduced phase 20 in every cell.
  Before the freeze it differed from its plan in one rule: where no labelled row of a group has one of the labels,
  Wilson's interval uses the labelled rows' own share instead of the estimate, which on simulated labels left out a
  share of 0. The cases the plan left open were settled; protocol/p21.txt records both.
- Phase 22 ran without deviation after its freeze, in one go. Before the freeze it differed from its plan in six points
  (protocol/p22.txt, DEVIATIONS): the break-down by wrong rows reads the designs every phase shares and phase 16's
  primary part only; G's chances come from 200 draws; the assessable outputs and the bins' minimum of 20 were set;
  labels needed uses phase 17's finite-population rule for every phase; pgdocket's replay uses its own loader; the
  export covers Jev on phases 17 and 19 and all five models on phase 20.
- Phase 23 ran without deviation after its freeze. Before it, the first draw used the cutoff p ≤ 1 − .9, which floating
  point puts just below .1, and found 104 confident disagreements instead of 119; its files were deleted unopened and the
  sample drawn again as the standard says. protocol/p23.txt records it.
- Phase 24 ran without deviation after its freeze, in one go. Before the freeze it differed from its plan in eight points
  (protocol/p24.txt, DEVIATIONS): a corrected share in one expectation (55%, not 45%); the test of phase 20's shares
  runs in a fresh process; part B redraws at the reduced size and keeps each row's group; part D's members and verdicts
  were set where the plan left them open; part E's page saves to its own file and browser key, and its seeds were set;
  an inventory checks the earlier checksums. The rehearsal found one bug, a missing import in the analysis, fixed
  before the freeze.
- The follow-up's size was set by the remaining balance. OpenRouter reserves credit per in-flight request based on its
  output limit and rejects concurrent requests when the balance is low, so collection took three runs (lower output
  limit, less concurrency, waiting after rejections); no answer was analysed between them.

## Reproducing

All commands run from the repository root.

```bash
.venv/bin/python experiments/database/p0_qualify.py run && .venv/bin/python experiments/database/p0_qualify.py report
.venv/bin/python experiments/database/p0_speed.py jev luna.low
.venv/bin/python experiments/database/p1_movie.py run jev --runs 3
.venv/bin/python experiments/database/p1_movie.py run llm --llm luna.low --cache out/database/p1/llm-cache.sqlite
.venv/bin/python experiments/database/p1_movie.py run cascade --llm luna.low
.venv/bin/python experiments/database/p1_movie.py verify --llm luna.low && .venv/bin/python experiments/database/p1_movie.py report
for s in jev luna.low v41flash.off qwen38flash.off v4pro.off jev.repeat; do .venv/bin/python experiments/database/p2_collect.py run $s; done
.venv/bin/python experiments/database/p2_collect.py merge
.venv/bin/python experiments/database/p3_aggregates.py
.venv/bin/python experiments/database/p4_selectivity.py
for s in jev jev.packed luna.low luna.low.packed v41flash.off v41flash.off.packed; do .venv/bin/python experiments/database/p4_collect.py run $s; done
.venv/bin/python experiments/database/p4_collect.py merge
.venv/bin/python experiments/database/p4_mams.py && .venv/bin/python experiments/database/p4_ordering.py && .venv/bin/python experiments/database/p4_packing.py && .venv/bin/python experiments/database/p4_cascade.py
.venv/bin/python experiments/database/p4_demo.py
.venv/bin/python experiments/database/p5_strong.py collect && .venv/bin/python experiments/database/p5_strong.py report   # collect spends the OpenRouter balance down to about $0.15
./experiments/database/report/build.sh   # redraws the figures and builds the PDF report

# Phase 6: open compatible models. Only run on Apple Silicon Macs; .env needs TYPESAFE_API_KEY
./scripts/open_models.sh setup                     # environments and weights for Kev and Clef-flash, about 49 GB, all inside open_models/
./experiments/database/p6_run.sh --rehearsal       # optional: rehearse the whole run on a few dozen made-up rows
./experiments/database/p6_run.sh                   # Jev control group plus Kev-4B, Kev-9B and Clef-flash, about 7.5 h; control about $0.43, local models free
.venv/bin/python experiments/database/p6_breakdown.py   # post-hoc breakdown
# for the post-hoc precision check see the top of experiments/database/p6_precision.py (start a full-precision server first)
# the dropped Laya is not installed or run by default. To reproduce its rows:
./scripts/open_models.sh setup laya && ./experiments/database/p6_run.sh laya laya-multilingual

# Phase 7: local models inside DuckDB. Uses Kev-4B from phase 6; .env needs TYPESAFE_API_KEY (only for Jev's long-document reference)
# capacity probe, to redo on every machine: start the server in another terminal as below, then copy the printed budget into CAPACITY in experiments/database/p7_data.py
KEV_PREFIX_CACHE=100000 KEV_PREFIX_MAX_TOKENS=4000000 ./scripts/open_models.sh serve kev-4b
P7_MODEL=kev-4b .venv/bin/python experiments/database/p7_capacity.py
./experiments/database/p7_run.sh --rehearsal               # optional: rehearse on made-up rows, about 25 min
P7_NO_REPORT=1 ./experiments/database/p7_run.sh            # Kev-4B's four steps, about 4.1 h, free; peak memory about 43 GB
.venv/bin/python experiments/database/p7_jev_long.py run   # Jev's reference on 40 long documents, about $0.03
.venv/bin/python experiments/database/p7_report.py | tee out/database/p7/kev-4b/report.txt
# Kev-0.8B: the same four steps, about 1.9 h, peak memory about 44 GB; probe capacity as above with kev-0.8b
./scripts/open_models.sh setup kev-0.8b                    # downloads 1.84 GB
P7_NO_REPORT=1 ./experiments/database/p7_run.sh --model kev-0.8b && P7_MODEL=kev-0.8b .venv/bin/python experiments/database/p7_report.py | tee out/database/p7/kev-0.8b/report.txt
# both models plus Jev's reference in one go: ./experiments/database/p7_all.sh

# Phase 8: semantic-join forms. Uses the data and candidates of experiments/table_match/ (run its fetch.sh and pipeline.py block first) and Kev-4B from phase 6
./experiments/database/p8_run.sh --rehearsal               # optional: rehearse on made-up rows, about 4 min, about $0.02
./experiments/database/p8_run.sh                           # Jev about 13 min and $1.21, then Kev-4B about 1.7 h; results in out/database/p8/report.txt
.venv/bin/python experiments/database/p8_posthoc.py | tee out/database/p8/posthoc.txt   # post-hoc analysis, replay only
.venv/bin/python experiments/database/p8_demo.py replay    # the same join in DuckDB SQL, replayed from the cache, free
.venv/bin/python experiments/database/p8_demo.py fresh     # the abt-buy multiple-choice join asked afresh, about $0.05

# Phase 9: packing on SemBench's sentiment pairs. Uses phase 1's data and Kev-4B from phase 6; its pairwise reference comes from phase 7's cache
./experiments/database/p9_run.sh --rehearsal               # optional: rehearse on made-up reviews, about 2 min, about $0.03
./experiments/database/p9_run.sh                           # Jev about 9 min and $1.00, then Kev-4B about 31 min; results in out/database/p9/report.txt
.venv/bin/python experiments/database/p9_posthoc.py collect   # the two post-hoc sets of questions, about $0.23
.venv/bin/python experiments/database/p9_posthoc.py report | tee out/database/p9/posthoc.txt

# Phase 10: fine-tuning Kev on public matching data. Uses Kev-4B and Kev-0.8B from phases 6 and 7; no API key, free
./experiments/database/p10_fetch.sh                               # the four training splits and Kev's replay data, about 28 MB
./experiments/database/p10_run.sh --model kev-0.8b --rehearsal    # optional: the whole run on made-up rows, about 15 min
./experiments/database/p10_run.sh --model kev-0.8b                # about 10 h on an M3 Max with 64 GB; out/database/p10/kev-0.8b/report.txt
./experiments/database/p10_run.sh --model kev-4b                  # about 29 h; split into phases with --arms (protocol/p10_plan.md, section 6a)
# since the rule-8 fix every training run is padded (p10_train.sh calls p10_kev_train.py); the recorded Kev-0.8B run was not

# Phase 11: why fine-tuning did not help Kev-4B on dblp-acm. Uses Kev-4B and phase 10's data and results; no API key, free
./experiments/database/p11_fetch.sh                               # eight files of four more Magellan datasets, about 8.4 MB
./experiments/database/p11_run.sh --rehearsal                     # optional: the whole run on made-up rows, about 20 min
./experiments/database/p11_run.sh                                 # about 18.6 h on an M3 Max with 64 GB; out/database/p11/kev-4b/report.txt

# Phase 12: how many of your own labels Kev-4B needs. Uses Kev-4B, phase 10's data and its four loo checkpoints; no API key, free
./experiments/database/p12_run.sh --rehearsal                     # optional: the whole run on made-up rows, about 1 h
./experiments/database/p12_run.sh                                 # about 14 h on an M3 Max with 64 GB; out/database/p12/kev-4b/report.txt

# Phase 13: seeds 2 and 3 for phase 10's close arms. Uses phase 10's data and results; no API key, free
./experiments/database/p13_run.sh --rehearsal                     # optional: the whole run on made-up rows, about 20 min
./experiments/database/p13_run.sh                                 # about 21 h on an M3 Max with 64 GB; out/database/p13/report.txt

# Phase 14: Kev-0.8B's seed 1 again, through the padding launcher. Uses phase 10's data and the results of phases 10 and 13; no API key, free
./experiments/database/p14_run.sh --rehearsal                     # optional: the whole run on made-up rows, about 7 min
./experiments/database/p14_run.sh                                 # about 5.2 h on an M3 Max with 64 GB; out/database/p14/report.txt

# Phase 16: which rows deserve the expensive answer. Replays the answers of phases 2, 4, 5 and 6; no API key, no model, free
./experiments/database/p16_run.sh --rehearsal                     # optional: the whole run on simulated labels, about 3 min
./experiments/database/p16_run.sh                                 # about 3 min with 14 processes; out/database/p16/report.txt
.venv/bin/python experiments/database/p16_figures.py              # the three figures, into report/figures/
.venv/bin/python experiments/database/p16_demo.py                 # the same estimate through kevdb.allocation in DuckDB

# Phase 17: a real join (arXiv papers and their citations) and labelling until the requirement is met. Needs TYPESAFE_API_KEY, and Kev-0.8B from phase 7
.venv/bin/python -I experiments/database/p17_fetch.py             # arXiv, OpenAlex, Semantic Scholar, no key: about 1.5 h, 69 MB into experiments/database/data/p17/; a new fetch reads newer citation counts
.venv/bin/python experiments/database/p17_collect.py plan --probe # the papers and the cost, projected from 20 of Jev's answers (under $0.001)
.venv/bin/python experiments/database/p17_collect.py run jev      # official Jev API, about 6 min and $0.62
.venv/bin/python experiments/database/p17_collect.py run kev-0.8b # about 32 min, free; start ./scripts/open_models.sh serve kev-0.8b first
./experiments/database/p17_run.sh --rehearsal                     # optional: the whole run on simulated labels, about 8 min
./experiments/database/p17_run.sh                                 # about 13 min with 14 processes; out/database/p17/report.txt
.venv/bin/python experiments/database/p17_figures.py              # the three figures, into report/figures/
.venv/bin/python experiments/database/p17_posthoc.py              # post hoc: phase 16's queries with kevdb.allocation's rule since phase 17, about 2 min

# Phase 18: betting confidence sequences, and the Monte Carlo error of phases 16-17. Replays phase 2's answers; no API key, no model, free
.venv/bin/python experiments/database/p18_mcerror.py              # post hoc: Monte Carlo error of every reading of phases 16-17; out/database/p18/mcerror.txt
./experiments/database/p18_run.sh --rehearsal                     # optional: the whole run on simulated labels
./experiments/database/p18_run.sh                                 # about 6 min in one process; out/database/p18/report.txt
.venv/bin/python experiments/database/p18_figures.py              # the figure, into report/figures/

# Phase 19: a second real join (Amazon reviews and their helpful votes). Needs TYPESAFE_API_KEY, and Kev-0.8B from phase 7
./experiments/database/p19_fetch.sh                               # four files of Amazon Reviews 2023 from Hugging Face, 171 MB, checked against their SHA-256
.venv/bin/python experiments/database/p19_data.py build           # the 20,000 reviews, into experiments/database/data/p19/reviews.jsonl
.venv/bin/python experiments/database/p19_collect.py plan --probe # the reviews and the cost, projected from 20 of Jev's answers (under $0.001)
.venv/bin/python experiments/database/p19_collect.py run jev      # official Jev API, about 6 min and $0.33
.venv/bin/python experiments/database/p19_collect.py run kev-0.8b # about 14 min, free; start ./scripts/open_models.sh serve kev-0.8b first
./experiments/database/p19_run.sh --rehearsal                     # optional: the whole run on simulated labels
./experiments/database/p19_run.sh                                 # about a minute with 14 processes; out/database/p19/report.txt
.venv/bin/python experiments/database/p19_figures.py              # the two figures, into report/figures/

# Phase 20: an outside benchmark (IBM's DecideBench and DecideSQL). Needs TYPESAFE_API_KEY, and Kev-0.8B from phase 7
./experiments/database/p20_fetch.sh                               # DecideBench's code and 177 MB data release, DecideSQL's code, and the first 153 MB of Electronics.jsonl, each checked by SHA-256
.venv/bin/python experiments/database/p20_data.py build           # rebuilds Movies (from the Rotten Tomatoes files fetch.sh downloads) and Products, checks them against DecideSQL's text hashes, reads the recordings
.venv/bin/python experiments/database/p20_data.py inventory       # structure only, no label
.venv/bin/python experiments/database/p20_methods.py check experiments/database/data/p20/decide-sql/src/decide_sql   # the ports against DecideSQL's own functions
.venv/bin/python experiments/database/p20_collect.py run jev      # official Jev API, under a minute and $0.04
.venv/bin/python experiments/database/p20_collect.py run kev-0.8b # about 1.5 min, free; start ./scripts/open_models.sh serve kev-0.8b first
./experiments/database/p20_run.sh --rehearsal                     # optional: the whole run on simulated labels (P20_REPS=200 for a quick one)
./experiments/database/p20_run.sh                                 # about 53 min with 14 processes; out/database/p20/report.txt
.venv/bin/python experiments/database/p20_figures.py              # the four figures, into report/figures/

# Phase 21: per-group intervals for rare labels. Replays phase 20's cells (run phase 20 first); no API key, no model, free
./experiments/database/p21_run.sh --rehearsal                     # optional: the whole run on phase 20's simulated labels, 200 draws per cell (about 15 min)
./experiments/database/p21_run.sh                                 # about 2.5 hours with 14 processes; out/database/p21/report.txt
.venv/bin/python experiments/database/p21_figures.py              # the three figures, into report/figures/

# Phase 22: the weighted draw as the baseline, and where intervals break. Replays phases 16-21's cells and pgdocket's #18 (read only); no API key, no model, free
.venv/bin/python experiments/database/p22_inventory.py --pgdocket path/to/pgdocket   # checksums, and pgdocket's stored answers into out/database/p22
./experiments/database/p22_run.sh --rehearsal                     # optional: the whole run on simulated labels, about 3 min
./experiments/database/p22_run.sh                                 # about 5 min with 14 processes; out/database/p22/report.txt and export/
.venv/bin/python experiments/database/p22_figures.py              # the three figures, into report/figures/

# Phase 23: a blind audit of phase 16's disagreements. Reads phase 16's data; needs a person to read 300 reviews; free
.venv/bin/python experiments/database/p23_sample.py               # the sample, the reading page and the key, into out/database/p23
# open out/database/p23/audit.html in a browser, answer the 300 reviews, save the export as out/database/p23/labels.csv
.venv/bin/python experiments/database/p23_report.py               # the readings; out/database/p23/report.txt
.venv/bin/python experiments/database/p23_figures.py              # the figure, into report/figures/

# Phase 24: robustness of phases 17-22 and a second reader for phase 23. Replays phases 17-22's cells (run them first); no API key, no model, free
.venv/bin/python experiments/database/p24_inventory.py            # the earlier phases' checksums
./experiments/database/p24_run.sh --rehearsal                     # optional: the whole run on simulated labels, about 10 min
./experiments/database/p24_run.sh                                 # about 15 min with 14 processes; out/database/p24/report.txt
.venv/bin/python experiments/database/p24_figures.py              # the figure, into report/figures/
.venv/bin/python experiments/database/p24_sample.py               # the second reader's page and key, into out/database/p24/reader2
# the reader answers out/database/p24/reader2/reader2.html and saves the export as out/database/p24/reader2/labels.csv
.venv/bin/python experiments/database/p24_reader.py               # the agreement of the two readers; out/database/p24/reader2/report.txt
```

The actual cost of running everything: Jev about $3.4 (plus $0.45 for phase 6, $0.03 for phase 7, $1.29 for phase 8,
$1.31 for phase 9, $0.62 for phase 17, $0.33 for phase 19 and $0.04 for phase 20; phases 10–16, 18 and 21–24 used no
paid service), OpenRouter $19.97 (the whole $20 top-up). Results go to `out/database/` (not committed), with a
`report.txt` or similarly named text file per phase.

## Report

The report covering phases 0–14 (part I: Jev on DuckDB, phases 0–5; part II: open decision models and fine-tuning,
phases 6–14) is [report/Jev-databases-report.pdf](report/Jev-databases-report.pdf), built from `report/report.en.md` with
`./experiments/database/report/build.sh` (needs pandoc and TeX Live).
