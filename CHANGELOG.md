# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Phase 16 of the database experiments, run and analysed: which rows of a query deserve the expensive answer. Replays
  cached answers on 15,388 movie reviews and 3,949 restaurant sentences with human labels; no model is called. Spending
  human labels by the query's group key needs 4.3–7.4× fewer labels than uniform or confidence-based sampling for
  per-group answers; weights, thresholds and rare categories add little, joins that repeat rows heavily up to 13×; second
  models share Jev's errors and cannot replace the human labels. Results in `experiments/database/README.md`, protocol and
  execution record in `experiments/database/protocol/p16.txt`, scripts `experiments/database/p16_*` and
  `tests/test_p16.py`.
- `kevdb.allocation`: spend a labelling budget on the rows a query's answer depends on (group key, weights, join counts)
  and turn the labels into per-group estimates with 95% intervals that stay valid whatever the model's bias. Documented
  in `docs/allocation.md`, demonstrated on cached answers by `experiments/database/p16_demo.py`.
- Phase 17 of the database experiments, run and analysed: labels for a query over a real join. On 20,058 arXiv papers
  of 2020 and their citations (OpenAlex), designs that ignore citations need 8.9–11.7× the labels of choosing papers by
  their citations where their intervals hold, and miss the coverage line per citing year and with Kev-0.8B; Jev is
  wrong more often on the most-cited papers. Labelling each movie until its 60% verdict is settled takes a third of the
  labels of the best fixed budget, but not for ±10-point estimates. Data fetched by `experiments/database/p17_fetch.py`,
  answers by `p17_collect.py` (Jev $0.62); results in `experiments/database/README.md`, protocol and execution record
  in `experiments/database/protocol/p17.txt`, scripts `experiments/database/p17_*` and `tests/test_p17.py`.
- Phase 18 of the database experiments, run and analysed: betting confidence sequences for labelling each group until
  its requirement is met. On phase 16's movie reviews they need 6–21% fewer labels than phase 17's empirical-Bernstein
  sequences, Jev's probabilities save another 12% on per-movie shares, and the 60% verdict takes a fifth of the best
  fixed budget's labels. A post-hoc resampling of every verdict of phases 16–17 within its Monte Carlo error: all hold in
  at least 96% of the resamples except one, whose two readings both favour the query-aware design. No model is called.
  Results in `experiments/database/README.md`, protocol and execution record in `experiments/database/protocol/p18.txt`,
  scripts `experiments/database/p18_*` and `tests/test_p18.py`.
- Phase 19 of the database experiments, run and analysed: a second real join. On 20,000 Amazon reviews (Amazon Reviews
  2023, four categories) weighted by their helpful votes, with the reviewer's star rating as the label, designs that
  ignore the votes miss the coverage line (their intervals cover 90–92% of the time per category, 82–87% per review
  year); the vote count alone gets within 1.2–1.4× the labels of `kevdb.allocation`'s design, and Jev's errors do not
  rise with the votes. Data fetched by `experiments/database/p19_fetch.sh`, answers by `p19_collect.py` (Jev $0.33);
  results in `experiments/database/README.md`, protocol and execution record in `experiments/database/protocol/p19.txt`,
  scripts `experiments/database/p19_*` and `tests/test_p19.py`.
- Phase 20 of the database experiments, run and analysed: an outside benchmark. On IBM's DecideBench (decide-study v1.0)
  and its recorded decisions of three open decision models, at DecideSQL's own budget of 200 labels per atom, DecideSQL's
  model-based intervals for per-group counts meet the coverage line on 10 of 108 count queries, design-based intervals
  from the same labels on 74–88; the per-group t-interval under-covers groups with few positives. On a third real join
  (1,934 Amazon Electronics reviews weighted by their helpful votes) only the query-aware design covers the vote-weighted
  share, with each of five models. Intervals built on LLM labels do not cover the answers people entered. Data fetched by
  `experiments/database/p20_fetch.sh`, answers by `p20_collect.py` (Jev $0.04); results in
  `experiments/database/README.md`, plan in `experiments/database/protocol/p20_plan.md`, protocol and execution record in
  `experiments/database/protocol/p20.txt`, scripts `experiments/database/p20_*` and `tests/test_p20.py`.
- Phase 21 of the database experiments, run and analysed: per-group intervals for rare labels. Replaying phase 20's
  draws, phase 16's per-group interval (used by `kevdb.allocation`) covers the worst tenth of groups with few labelled
  rows of their rarer label as little as 46% of the time, less as labels grow. An exact count interval wherever a group
  has fewer than five labelled rows of either label is valid under all five designs, at most 6% wider under uniform
  sampling except at one setting (10.2%, just over the pre-registered 10%) and up to 1.44× at some budgets under the
  query-aware design; a variance floor and betting are valid but wider; Wilson's interval and the sure bound are not
  valid on every tier. No model called, $0; results in `experiments/database/README.md`, plan in
  `experiments/database/protocol/p21_plan.md`, protocol and execution record in `experiments/database/protocol/p21.txt`,
  scripts `experiments/database/p21_*` and `tests/test_p21.py`.
- Phase 22 of the database experiments, run and analysed: the weighted draw as the baseline, and where per-group
  intervals break. Re-reading phases 16–21 against labels drawn in proportion to each record's weight (Kim 2026), the
  designs that ignore the weight need 8.9–11.4× the labels on citations where their intervals hold and miss the coverage
  line on helpful votes (two samples); the same draw estimated from the labels alone needs 1.4–5.0×; the model's
  uncertainty adds 1.18–1.37× on phase 19's votes, 1.30–1.80× on DecideBench's with three of five models, and nothing on
  citations. No count of labelled errors fixed in advance predicts where phase 16's interval fails, and pgdocket's
  uncertainty-guided cells of its #18 fail with KevDB's interval too, so the estimator is not the cause. The three joins
  and their draws are exported for pgdocket (local only). No model called, $0; results in
  `experiments/database/README.md`, plan in `experiments/database/protocol/p22_plan.md`, protocol and execution record
  in `experiments/database/protocol/p22.txt`, scripts `experiments/database/p22_*` and `tests/test_p22.py`.
- Phase 23 of the database experiments, run and analysed: a blind audit of phase 16's disagreements between Jev's
  answers and the critics' scores. Read from the text alone by one reader, the review sides with the score on 22%
  [16–29%] of the 1,362 disagreements, with Jev's answer on 35% [28–42%], and does not say on 43%; where Jev was
  confident, with Jev on 76%. Against a reader of the same text Jev agrees on 95% of the reviews, against 91% with the
  scores. Results in `experiments/database/README.md`, plan in `experiments/database/protocol/p23_plan.md`, protocol and
  execution record in `experiments/database/protocol/p23.txt`, scripts `experiments/database/p23_*` and
  `tests/test_p23.py`.
- Phase 24 of the database experiments, run and analysed: how much the numbers of phases 17–22 rest on a few reviews, a
  lenient coverage line and simulation noise. With every review, the designs that ignore the votes miss the coverage
  line on both helpful-vote joins; without the 10 or 1% most-voted reviews of each category they mostly meet it per
  Amazon category and on DecideBench's share and need 1.8–6.6× the weighted draw's labels (1.8–4.6× without the top
  1%), and per Amazon review year they still miss it. At a stricter coverage line (mean at least 94%, 10th percentile
  at least 92%) the readings on citations and Amazon votes stand, and on DecideBench's vote-weighted
  share the weighted draw misses it with four of five models; DecideSQL's count intervals meet it on 8 of 108 queries,
  design-based ones on 64–84. Monte Carlo standard errors of the headline multiples are under 3%. The sample for a
  second reader of 100 of phase 23's reviews is drawn; that reading is pending. No model called, $0; results in
  `experiments/database/README.md`, plan in `experiments/database/protocol/p24_plan.md`, protocol and execution record
  in `experiments/database/protocol/p24.txt`, scripts `experiments/database/p24_*` and `tests/test_p24.py`.

### Changed

- The summaries of phases 20–23 in `README.md`, `README.zh-CN.md`, `docs/overview.md` and
  `experiments/database/README.md` state their scope: citations and helpful votes in two samples, not three independent
  joins; the uncertainty gain on votes with the models it holds for; check 2 narrowed, not settled; phase 21's width as
  measured; phase 23 as one reader's reading, with intervals; DecideSQL's smaller point errors and honest HAVING
  answers; Koomullil (2026) as its v2 text states it.
- Phases 17, 19, 22 and 24: a design whose 95% intervals miss the coverage line is given by its coverage, not by the
  labels it would need. Where their intervals hold, the designs that ignore the weight need 8.9–11.7× the query-aware
  design's labels on citations and 8.9–11.4× the weighted draw's (published as 8.6–12× and 8.5–12×), and without each
  category's 1% most-voted reviews 1.8–4.6× (published as 1.8–5.6×); with every review on helpful votes they cover the
  truth 90–92% of the time per Amazon category and 82–87% per review year (published as needing 6.7–10.5× and
  5.2–9.9×). The weighted draw estimated from the labels alone needs 1.4–5.0× (published as 1.4–5.1×), and the interval
  of pgdocket's #18 is named as that study's research interval, not pgdocket's own. The figures `p17_reuse` and
  `p19_reuse` are redrawn from the frozen results by the same rule: titles count only designs that meet the line, and a
  hollow mark carries no multiple.
- `kevdb.allocation` labels for certain the rows whose influence alone would give them a chance of one, and spreads the
  uniform fifth of the budget over the other rows. Spreading it over every row kept those rows below certainty, and with
  heavy-tailed weights the 95% intervals covered too rarely (phase 17's rehearsal: 92%, worst tenth 88–89%). Where rows
  are capped it also needs fewer labels for the same error (the earlier rule needed 1.06–1.53× as many on phase 16's
  queries); where none is, the design is unchanged. Tests check that it reproduces phase 17's design exactly, and phase
  16's where nothing is capped. The savings in `docs/allocation.md` are re-measured with this rule on phase 16's data
  (`experiments/database/p17_posthoc.py`, post hoc), counting at most as many labels as there are rows.
- `kevdb.allocation` gives phase 21's exact interval for a group's count where fewer than five labelled rows of an
  unweighted group carry its rarer label, instead of the t interval, which under this design covered the worst tenth of
  such groups as little as 54% of the time in phase 21 (the exact interval at least 98.3%). The interval is
  hypergeometric when every row of the group had the same chance of a label, otherwise the worst case over which
  unlabelled rows carry it; weighted shares keep the t interval. A new column, `interval`, says `t` or `exact`. Tests
  check it against `experiments/database/p21_methods.py`; documented in `docs/allocation.md`.
- `kevdb.allocation` gives weighted shares phase 21's variance floor instead of the t interval: the variance is raised to
  at least what it would be if each row's label were a coin with the model's corrected probability. Phase 21 found the t
  interval under-covers on weighted per-group shares (DecideBench's per-year vote-weighted shares, four of five models)
  and the floor repairs them at 1.3–1.8× the width; it costs 1.1–2.6× where the t interval already held. The `interval`
  column says `floor` for these outputs, and `allocation.FLOOR = False` restores the t interval. Tests check it against
  `experiments/database/p21_methods.py` (rule F) on phase 17's design and on weighted groups, that it is never narrower,
  and that it covers a weighted rare-label group more often (87.5% against 76.1% in 1,000 draws; not to the line, as the
  docs say).

### Fixed

- Phase 16's labels-needed multiples beyond each query's largest budget extrapolated with slope −1, ignored the finite
  population and could exceed the number of rows. Recomputed with phase 17's rule, the per-group savings are 4.3–7.4×
  (published as 7–12×) and the heavy-join ones up to 13× (published as up to 21×); no reading changed. The README, the
  summaries and `p16_figures.py` use the corrected multiples; the record is in `experiments/database/protocol/p16.txt`.

## [0.2.0] - 2026-10-24

### Added

- `docs/overview.md`: one page for new readers listing every experiment, what it does, its data and its result.
- Phase 10 of the database experiments, run and analysed: fine-tuning Kev-4B and Kev-0.8B on public, human-labelled
  record-matching pairs, leave one dataset out. Kev-4B reaches Jev's zero-shot level on 2 of 4 unseen datasets, Kev-0.8B
  on 1 of 4; results in `experiments/database/README.md`, protocol and execution record in
  `experiments/database/protocol/p10.txt`.
- `experiments/database/p10_eval.py` (serving, request sets, replay of earlier answers, checks, inventory),
  `p10_report.py` (temperature, lines, bootstrap), `p10_run.sh` (one command per model or phase, pre-flight checks,
  memory watchdog, resume), `p10_kev_train.py` (Kev's MPS shape padding applied during training) and `p10_memprobe.sh`
  (training memory probe), with offline tests.
- `kevdb.finetuned` and `scripts/serve_finetuned.sh`: serve a Kev run you fine-tuned yourself and use it as a backend. The
  cache name follows the weights, a server serving another run is refused, and a temperature fitted on your own labels is
  stored in the calibration table and applied in SQL. Documented in `docs/open-models.md`.
- Phase 11 of the database experiments, run and analysed: why fine-tuning did not help Kev-4B on dblp-acm. Rewording the
  product question changes nothing; another publication dataset asked with the same question, or three other domains
  with their own questions, brings Kev-4B to Jev's level there. Scripts `experiments/database/p11_*`, protocol and
  execution record in `experiments/database/protocol/p11.txt`.
- Phase 12 of the database experiments, run and analysed: how many of your own labels Kev-4B needs to reach Jev's
  zero-shot level on unseen records. None on product data like the public training data, about 100 for the
  publication question, 300 on all four datasets. Scripts `experiments/database/p12_*`, protocol and execution record in
  `experiments/database/protocol/p12.txt`.
- Phase 13 of the database experiments, run and analysed: are phase 10's close verdicts stable to the training seed? Three
  of four hold; Kev-4B on amazon-google turns on par with other seeds, and Kev-0.8B's forgetting on movie reviews does not
  recur. Scripts `experiments/database/p13_*`, protocol and execution record in `experiments/database/protocol/p13.txt`.
- Phase 14 of the database experiments, run and analysed: Kev-0.8B's drop on movie reviews belongs to phase 10's seed 1
  (it returns when that seed is retrained through the padding launcher), and the padding changes no result. Scripts
  `experiments/database/p14_*`, protocol and execution record in `experiments/database/protocol/p14.txt`.

### Fixed

- The offline tests read DuckDB results with `fetchall()` instead of `fetchone()`. DuckDB 2.0 removed `fetchone()` on
  relations and keeps a result opened by `execute()` unfinished until it is read to the end, which blocks the next query
  on the connection; `fetchall()` works the same in DuckDB 1.5 and 2.0. The package itself did not use either.

### Changed

- The PDF report (`experiments/database/report/Jev-databases-report.pdf`) covers phases 0–14: part II adds open
  decision models as the backend (phases 6–9) and fine-tuning Kev for record matching (phases 10–14), with two new
  figures.
- The `experiments` extra requires DuckDB below 2.0, the version line the experiment scripts were run and checked on.
  The `kevdb` package itself still accepts DuckDB 1.5 and 2.0.
- `experiments/database/p10_train.sh` trains through `p10_kev_train.py`, which keeps a long training run's memory flat on
  Apple GPUs.

## [0.1.0] - 2026-10-14

First public release.

### Added

- `kevdb` package: clients for the decision-model request format (Jev API, local open models, OpenRouter LLMs),
  DuckDB SQL functions (`noul`, `noulc`, `choice`, `score`, `nouls`, `match`, `pick`), cascades, calibration tables
  and macros, a SQLite answer cache, and the `kevdb` batch-labelling CLI.
- Scripts to install and serve Kev, Clef-flash and Laya locally inside a macOS sandbox.
- Experiments: phases 0–9 of decision models inside DuckDB, entity matching, end-to-end table matching, text
  classification, query-plan selection and the first batch-labelling task, each with protocol, scripts and results.
- The protocol and execution plan for phase 10 (fine-tuning Kev on public matching data), not yet run.
