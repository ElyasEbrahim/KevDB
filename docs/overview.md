# Overview: what was tested, on which data, with what result

This page is the entry point for readers new to the project. Every row names what an experiment does, the data it used
and its main result; the linked sections have the full numbers, limitations and the commands to reproduce them. The
same material with figures is in [the report](../experiments/database/report/Jev-databases-report.pdf).

## Background

A **decision model** does not write text. It reads a piece of data and answers typed questions about it with a
probability for each answer:

```text
data      two product records: "electrolux oxygen 3 canister hepa h12 filter el012a, $19.99"
                               "electrolux homecare #el012a electro h12 hepa filter"
question  Do the two records describe the same product?
answer    yes 0.93, no 0.07          (human label: yes)
```

**Jev** (TypeSafe AI) is a closed decision model behind a paid API. **Kev**, **Clef-flash** and **Laya** are open models
that accept the same request and run on a laptop. KevDB turns either kind into DuckDB SQL functions, so that a query can
ask a question about every row.

Measures used below:

| Measure | Meaning |
| --- | --- |
| Accuracy | share of answers that are right |
| F1 | for matching tasks: combines how many reported matches are right and how many true matches are found; 100 is perfect |
| AUC | how well the probabilities rank yes above no; 1 is perfect, 0.5 is chance |
| Brier | how far the probabilities are from the true answers; lower is better |
| On par | compared with Jev's zero-shot answers: accuracy at most 2 points lower, AUC at most 0.02 lower, Brier at most 0.02 higher (fixed before the open-model experiments) |

## 1. Jev as a data-processing tool (1–5 October)

Each task uses public data with known answers and compares Jev with a small LLM (DeepSeek V4.1 Flash, thinking off).

| Task | What it does | Data | Result |
| --- | --- | --- | --- |
| [Post tagging](../experiments/posts_triage/README.md) | asks four questions about each post: type, substance, first-hand, critical of Jev | 982 X posts about Jev; reference answers for 161, labelled by an LLM, not by people | accuracy 88%, 93% and 97% on the three category questions; the 4-level score is exact 75% of the time, within one level 99%; close to small LLMs at 1/4 to 1/14 of their cost |
| [Entity matching](../experiments/entity_match/README.md) | asks for each pair of records "same product (or paper)?" | four Magellan benchmarks, 8,731 test pairs with human labels | F1 69.5–97.3 without training; above the trained Ditto on 2 of 4, below on 2 |
| [Table matching](../experiments/table_match/README.md) | full-text search proposes 5 candidates per record, Jev judges each pair, unsure pairs can go to a stronger model or a person | Abt-Buy product tables, 1,081 × 1,092 records, 1,097 human-matched pairs | F1 90.2% (small LLM 91.0%) at 1/5 of the cost; sending Jev's unsure 12% to Opus gives 93.7% at about 1/5 of Opus's cost |
| [Classification](../experiments/classify/README.md) | one multiple-choice question per text | AG News (7,600 news, 4 topics), Banking77 (3,080 messages, 77 intents) | 89.0% and 79.9%: level with the small LLM, about 5–14 points below trained classifiers |
| [Query plans](../experiments/query_plan/README.md) | asks whether a candidate PostgreSQL plan will run faster than the default | JOB benchmark: IMDb database, 113 queries, measured run times | AUC 0.52: no useful signal; the small LLM did no better |

## 2. Jev inside DuckDB (phases 0–5, 7 October)

| Task | What it does | Data | Result |
| --- | --- | --- | --- |
| [Semantic SQL](../experiments/database/README.md#phase-1-the-10-queries-of-sembenchs-movie-scenario) | runs SemBench's 10 movie queries with Jev as a SQL function | 2,000 Rotten Tomatoes reviews, SemBench's reference answers and scorer | mean quality 0.765 (small LLM 0.745); 1/3 of the cost and 1/5 of the time |
| [Cascades](../experiments/database/README.md#phase-5-a-truly-stronger-upper-model) | sends the rows Jev is least sure about to a stronger model | product matching, movie reviews, restaurant sentences, human labels | helps on record matching only (F1 0.884 to 0.929); elsewhere Jev's errors are confident ones |
| [Estimating a share](../experiments/database/README.md#phase-3-semantic-aggregation) | corrects Jev's estimate of the share of positive reviews with 200 human labels | 15,388 reviews, 81.3% positive | 2.5× fewer labels than sampling alone; the target was 3× |
| [Packing](../experiments/database/README.md#phase-4-selectivity-ordering-packing) | puts the 21 questions about one sentence into one request | 1,000 MAMS restaurant sentences, 21 human-labelled predicates | cost per 1,000 sentences $0.284 to $0.038, 99.5% of answers unchanged |

## 3. Open decision models as the backend (phases 6–9, 9–13 October)

| Task | What it does | Data | Result |
| --- | --- | --- | --- |
| [Unchanged](../experiments/database/README.md#phase-6-can-open-models-replace-jev-as-the-default-backend) | sends the requests Jev answered to five open models | 5,000 movie reviews, 1,000 restaurant sentences × 21 predicates, 2,049 product pairs | on par on movie reviews (3 models), below on restaurants (all), on products only Kev-9B |
| [Local cache](../experiments/database/README.md#phase-7-what-does-a-local-model-inside-duckdb-do-that-a-cloud-api-cannot) | asks the same documents several questions, reusing what the server has read | 40 long documents of about 5,800 tokens; movie and restaurant tables | 43× (Kev-4B) and 23× (Kev-0.8B) faster on long documents, identical answers; 1.7–1.9× on short texts |
| [Semantic joins](../experiments/database/README.md#phase-8-semantic-joins-one-request-per-pair-or-one-request-per-left-record) | asks a record's 10 candidates in one request instead of ten | Abt-Buy and DBLP-Scholar raw tables with full human mappings; 8,128 review pairs | on Jev 10–11% of the time at the same F1; on Kev-4B only about half the time; for "opposite sentiment" F1 drops 8 points |

## 4. Fine-tuning Kev for record matching (phases 10–14, 16–23 October)

| Task | What it does | Data | Result |
| --- | --- | --- | --- |
| [Public labels](../experiments/database/README.md#phase-10-does-fine-tuning-on-public-matching-data-bring-kev-to-jevs-zero-shot-level) | trains Kev on three Magellan data sets, tests on the fourth | 2,000 human-labelled pairs per data set; full test splits | on par on 2 of 4 (Kev-4B) and 1 of 4 (Kev-0.8B); no change on the publication data set |
| [Why not publications](../experiments/database/README.md#phase-11-why-did-fine-tuning-not-help-kev-4b-on-dblp-acm) | adds one ingredient at a time to the training data | product pairs plus rewordings, three other domains, or DBLP-GoogleScholar | F1 0.742 to 0.945 and 0.962 with more kinds of data; rewording does nothing |
| [Own labels](../experiments/database/README.md#phase-12-how-many-of-your-own-labels-does-kev-4b-need) | trains on 100, 300 or 1,000 labels of the data set itself | records split so that no test record is in any label | on par on all four data sets at 300 labels; none needed on two |
| [Seeds](../experiments/database/README.md#phase-13-are-phase-10s-close-verdicts-stable-when-only-the-training-seed-changes) | retrains close cases with other random seeds | the same data as phase 10 | 3 of 4 verdicts hold; [Kev-0.8B's drop on movie reviews](../experiments/database/README.md#phase-14-is-kev-08bs-drop-on-movie-reviews-a-property-of-seed-1-or-of-training-without-padding) belongs to one seed |

## 5. Which rows deserve the expensive answer (phases 16–24, 31 October to 17 December)

| Task | What it does | Data | Result |
| --- | --- | --- | --- |
| [Spending labels by the query](../experiments/database/README.md#phase-16-can-the-query-decide-which-rows-get-the-expensive-answer) | buys human labels for the rows a query's answer depends on (group sizes, weights, rows a join repeats, closeness to a threshold) and corrects Jev's answers with them | 15,388 movie reviews of 172 movies and 3,949 restaurant sentences × 21 questions, human labels; cached answers of Jev and seven other models, replayed | per-group answers reliable with 4.3–7.4× fewer labels than uniform or confidence-based sampling, and the group key alone picks those rows; further query structure pays off only for joins that repeat rows heavily (1.7–13×); other models share Jev's errors (64–85%) and cannot replace the human labels |
| [A real join that reuses records](../experiments/database/README.md#phase-17-should-the-records-a-join-reuses-most-get-the-labels-and-when-can-labelling-stop) | labels papers for a query that counts each paper once per citation, choosing them by their citations; and labels each movie until its answer is settled | 20,058 arXiv computer-science papers of 2020 with the authors' primary category (human) and their citations in 2021–2025; Jev and Kev-0.8B answers; phase 16's movie reviews | designs that ignore citations need 8.9–11.7× the labels where their intervals hold, and miss the coverage line per citing year and with Kev-0.8B; Jev errs more on the most-cited papers; labelling until settled pays off for the 60% verdict (a third of the labels), not for ±10-point shares |
| [Labelling until settled, by betting](../experiments/database/README.md#phase-18-can-the-model-help-label-until-the-requirement-is-met-and-how-settled-are-phases-1617) | labels each movie until its answer is settled with betting confidence sequences, with and without Jev's probabilities; resamples every verdict of phases 16–17 within its Monte Carlo error | phase 16's movie reviews; the frozen results of phases 16–17 | 6–21% fewer labels than phase 17's sequence, another 12% with Jev's probabilities on per-movie shares; the 60% verdict takes a fifth of a fixed budget; the verdicts hold in at least 96% of the resamples except one, whose two readings both favour the query-aware design |
| [A second real join](../experiments/database/README.md#phase-19-does-labelling-by-reuse-pay-off-on-a-second-real-join) | the same as phase 17 on product reviews, choosing them by their helpful votes | 20,000 Amazon reviews in four categories with the reviewer's star rating (human) and helpful votes; Jev and Kev-0.8B answers | designs that ignore the votes miss the coverage line (90–92% per category, 82–87% per review year); the vote count alone gets within 1.2–1.4×; Jev's errors do not rise with the votes |
| [An outside benchmark](../experiments/database/README.md#phase-20-does-the-evidence-hold-on-an-outside-benchmark) | the same designs on IBM's DecideBench, against the model-based answers of its engine DecideSQL; a second helpful-vote join; LLM labels in place of people's | DecideBench's recorded decisions of three open decision models on vehicle complaints (80,583 and 5,968), critic and product reviews, with the answers people entered; 1,934 product reviews weighted by helpful votes, also answered by Jev and Kev-0.8B | at the engine's budget its count intervals meet the coverage line on 10 of 108 queries, design-based ones on 74–88, failing for groups with few positives; on the second helpful-vote join only the query-aware design covers the vote-weighted share, with all five models (per review year with one); DecideSQL's point estimates err less on 86 of 108; LLM labels miss the human answers |
| [Intervals for rare labels](../experiments/database/README.md#phase-21-can-the-per-group-intervals-be-made-valid-for-rare-labels) | replays phase 20's draws with five other per-group intervals: a sure bound, a variance floor, Wilson's interval, an exact count where a group has fewer than five labelled rows of either label, and betting | phase 20's 5,625 cells (DecideBench's four tiers, three decision models, five designs; the third join with five models) | phase 16's interval covers the worst tenth of rare-label groups as little as 46% of the time, less as labels grow; the exact count is valid under all five designs, at most 6% wider under uniform sampling except at one setting (10.2%) and up to 1.44× at some budgets under the query-aware design; Wilson's interval and the sure bound do not suffice |
| [The weighted draw as the baseline](../experiments/database/README.md#phase-22-the-weighted-draw-as-the-baseline-and-where-intervals-break) | re-reads phases 16–21 against labels drawn in proportion to each record's weight; adds that draw with the labels only and the answers without labels; places every output, and pgdocket's #18, by the expected labelled rows where the model is wrong | the frozen cells of phases 16–21; pgdocket's 500 Kubernetes issues (read only) | on citations and helpful votes the weight carries the gain (when ignored, 8.9–11.4× on citations where the intervals hold, and a miss of the coverage line on votes); the model in the estimate is worth 1.4–5.0×, its uncertainty in the design 1.18–1.80× on votes (on DecideBench with three of five models) and nothing on citations; no count of labelled errors fixed in advance predicts where the per-group interval fails; KevDB's interval fails on pgdocket's uncertainty-guided cells too, so the estimator is not the cause |
| [Model errors or label errors?](../experiments/database/README.md#phase-23-are-the-movie-review-errors-the-models-or-the-labels) | a blind reading of the movie reviews where Jev's answer and the critic's score disagree, text only, with agreements as controls | 300 of phase 16's reviews: all 119 confident disagreements, 131 of the other 1,243, 50 agreements; one reader | to one reader, the text reads as the critic scored it on 22% [16–29%] of the disagreements, as Jev answered on 35% [28–42%], and does not say on 43%; where Jev was confident, as Jev answered on 76%; against a reader of the same text Jev agrees on 95% |
| [Do the numbers hold up?](../experiments/database/README.md#phase-24-do-the-numbers-rest-on-a-few-reviews-a-lenient-coverage-line-or-simulation-noise) | re-reads phases 17–22: the weights' effective number of rows, the helpful-vote joins without their most-voted reviews, a stricter coverage line, the Monte Carlo error of each headline number; draws 100 of phase 23's reviews for a second reader | the frozen cells of phases 17–22; 2,484 new cells on phase 19's 20,000 Amazon reviews and DecideBench's 1,934 | with every review the designs that ignore the votes miss the coverage line on both vote joins; without the top 10 or 1% of reviews they mostly meet it and still need 1.8–6.6× the weighted draw's labels (1.8–4.6× without the top 1%), and per Amazon review year still miss it; at a strict line (mean 94%, 10th percentile 92%) the readings on citations and Amazon votes stand, and on DecideBench's weighted share the weighted draw misses with four of five models; Monte Carlo errors under 3%; the second reading is pending |

## Limits that apply throughout

- Public benchmarks, which the models may have seen in training.
- One laptop (M3 Max, 64 GB): speeds do not describe GPU servers, and the largest open models were not run.
- Fine-tuning covers record matching only, and most checkpoints were trained once.
- LLM baselines in section 1 ran through a third-party platform, so their times are not strictly comparable.

Success criteria for every phase were written down before its data were collected: see
[experiments/database/protocol](../experiments/database/protocol/README.md).
