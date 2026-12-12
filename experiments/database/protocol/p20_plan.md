# Phase 20 plan: an outside benchmark

Drafted 2026-12-11. Status: approved by the owner on 2026-12-11 (all three decisions of section 10). The criteria are in
`p20.txt`, frozen before any design was run on real labels; `p20.txt` prevails on criteria, and its section "DEVIATIONS
FROM THE PLAN" lists where it differs from this plan (in particular: DecideBench records the decision models on Products and
Movies at tier S only, so part A and B4 run at tier S).

## 1 Question

Phases 16–19 tested query-aware labelling on our own data, with Jev and Kev-0.8B as the cheap models. On 1 December 2026
IBM released DecideBench and DecideSQL (section 2). DecideBench has three domains whose answers people entered (vehicle
complaints, critic reviews, product reviews). It records every decision of three open decision models on two tiers of
texts, and the answers of 19 more deciders on the smaller tier. DecideSQL answers aggregates from calibrated model
probabilities alone. This phase asks three questions on that benchmark.

- **A (main): a third real join, with other models.** Phases 17 and 19 found that designs ignoring a join's reuse miss the
  coverage line or need 6.7–12× the labels. Both joins used Jev and Kev-0.8B. DecideBench's product reviews come from
  Amazon Electronics, whose raw records carry each review's helpful votes. A query over the votes counts each review once
  per vote. Do the verdicts of phases 17 and 19 hold with three other decision models? Do those models err more on the
  most-voted reviews?
- **B (main): the benchmark's own aggregates, design-based against model-based answers.** On DecideBench's count, per-group
  and HAVING queries, three things are compared at the same number of labels:
  - the designs of phases 16–18, with their design-based intervals;
  - DecideSQL's answer: a Platt-calibrated expected count with an interval computed as if decisions were independent;
  - the benchmark study's rules for choosing which decisions to label.

  Which answers keep the coverage line, and at what labelling cost?
- **C (secondary): who can label.** Several recent systems certify answers against an LLM oracle. If the labels come from
  an LLM, do the intervals still cover the answer people entered? The LLM labellers are the benchmark's three-vendor LLM
  panel and each recorded LLM.

Out of scope:
- top-k queries (T8);
- set queries (T0–T5, T10), where the benchmark study already compares selection rules;
- any model server or new training.

## 2 What earlier work already does

Checked on 2026-12-03 and 2026-12-11 (arXiv to 10 December). "Text" means read in the paper; "abstract" means the
abstract only, to be read in full before the freeze. The rows of `p16_plan.md` and `p17_plan.md` still apply.

| Work | What it does | Relevance |
| --- | --- | --- |
| Kim, "When Plans Change Answers", arXiv 2610.08089 (6 Oct; text) | Gold labels are drawn in proportion to each decision's contribution to the output (in the simplest case its fan-out). The PPI estimate is then unbiased, and its variance is lower when fan-out is skewed. Also per-tuple prices (uncertainty × influence). Synthetic simulations only. Aggregates and GROUP BY are listed as open, and a real-engine evaluation is left for future work. | The design that phases 17 and 19 tested on real joins. It must be credited. |
| Hassanzadeh, Vu, Subramanian (IBM), "Do Semantic Query Engines Need LLMs?", arXiv 2612.00949, and DecideBench (1 Dec; text) | Every engine is calibrated with 200 labels per atom: 40 from each quintile of the model's own probability, with inverse-inclusion weights. Three rules for choosing which decisions to resolve (band, per-tuple prices, expected-error reduction) are compared on set queries. On aggregates no rule wins: the HAVING template T7 on vehicles has an answer error of .305–.425 at the larger tier. | The outside benchmark of this phase. No design-based intervals. |
| Same authors, "DecideSQL", arXiv 2612.00962 (1 Dec; text) | Expected counts and variances from calibrated probabilities, treating decisions as independent (`p_count`, `p_var`). Its 95% count intervals contain the reference count in 92% of groups, and its expected errors are optimistic by 1.22–1.33×. | The model-based answer of part B. |
| Wang et al., "UniBays", arXiv 2612.02918 (2 Dec; text) | Lineage-wide optimisation "building on our earlier formulation (Kim, 2026)". An LLM is the oracle, and ground truth comes from a synthetic workload. | No human labels and no intervals. |
| ACTIS (Marchant et al., 2611.35595), Falcon (Liu et al., 2611.36385), SemViews (Hassanzadeh, Subramanian, 2610.12768), SignalCount (Agius-D'Arrigo et al., 2611.30779), SemMV (Li et al., 2612.05260); all abstract | Guarantees for semantic filters or counts relative to an LLM oracle. ACTIS buys oracle labels with anytime-valid tests and importance sampling. SignalCount finds that a calibration unbiased per record is biased per criterion. | Part C measures how such guarantees carry over to answers that people entered. |
| aPPE (Chen et al., arXiv 2612.14748, 9 Dec; abstract) | Adaptive prediction-powered evaluation: adaptive sampling, inverse-probability weighting and a mixture of betting e-processes. It stays valid under data-dependent stopping; fixed-budget prediction-powered evaluation does not. | Phase 18's approach for one metric; per-output use is not covered. |
| Sifa et al., arXiv 2612.07552 (4 Dec; abstract) | The mean of a typed decision estimates a prevalence only when calibrated on that collection, and models stay confident when the evidence is removed. | Why model-only aggregates need labels. |
| SWAN-AISQL (Zhao et al., arXiv 2612.10198, 7 Dec; abstract) | Shares one semantic answer across the rows that reuse it, and orders predicates by how many rows reuse an answer. | Reuse used for cost, not for labels. |

**Conclusion.**
1. No work compares design-based per-output intervals with an engine's model-based answers on that engine's own
   benchmark.
2. Fan-out-proportional labelling, proposed by Kim in simulation, has two real tests (phases 17 and 19), both with our
   own two models. A third test with other models shows whether the verdicts depend on the model.
3. Guarantees relative to an LLM are now common. How they carry over to answers entered by people has not been measured
   for aggregates; phase 16's S4 did it on one dataset.

**Correction to the assessment of 2026-12-03.** DecideBench has no join that repeats a text: each complaint or review
belongs to one root, and every lineage is read-once. Its only reuse is through complaint components, a few per
complaint. So DecideBench alone is not a third test of fan-out. Part A creates one from the helpful votes of its
product reviews.

## 3 Data

**DecideBench v1.** This is the `decide-study` package, release v1.0, `decide-study-data-v1.tar.gz`, 177.4 MB, checked
against the SHA-256 that the repository publishes (package under Apache-2.0).

| Domain | Atoms (gold, entered by people) | Tier S roots / texts | Tier M roots / texts |
| --- | --- | --- | --- |
| Vehicles: NHTSA complaints 2020–2024, public domain | fire, crash, injury, towed (the complaint form) | 300 / 5,968 | 3,000 / 80,583 |
| Movies: Rotten Tomatoes reviews of SemBench's Movie scenario | positive (the critic's fresh/rotten verdict) | 500 / 9,800 | 5,000 / 97,923 |
| Products: Amazon Reviews 2023, Electronics | positive (4–5 stars), negative (1–2 stars) | 1,250 / 9,460 | 7,500 / 55,742 |

Cheap models: pplx-decider-v1.2 (26B), pplx-decider-flash-v1.2 (4.5B) and elephant-1 (9B), with the raw P(yes) as
recorded on every text of tiers S and M. On tier S the package also holds:
- four open LLMs and two hosted LLMs, with verbal or token probabilities;
- small zero-shot and trained models;
- the text reference: labels from a blind LLM panel of three vendors.

The package ships the Vehicles texts. For Movies and Products it ships the model answers and labels but not the texts,
which this phase does not need.

**Part A also needs the helpful votes.**
- The first 250,000 lines of `Electronics.jsonl` (Amazon Reviews 2023, McAuley Lab): the lines DecideBench was built
  from, checked against the SHA-256 that IBM publishes (`68528fed…`).
- That is about 130 MB of a 22.6 GB file, read with a byte range; the rest is not downloaded.
- The dataset states no license. As in phase 19 it is used locally and not redistributed.

**Joining the votes.**
- Each tier-M product review is joined to its raw record. DecideBench's own builder (`bench_products.py`) is rerun on
  these lines if its item identifiers are not the raw keys.
- P is every tier-M review with at least one helpful vote; weight = votes; year = the review's UTC year.
- Part A runs only if at least 99% of tier-M reviews are matched; otherwise the phase drops part A and reports why.

**Overlap with our data.**
- Movies come from the same SemBench source as phase 16's D1. The overlap is counted and reported, and Movies results
  are not independent of phase 16's data, though the models differ.
- Products are a different Amazon category from phase 19's.

**Optional:** Jev (official API) and Kev-0.8B (local) on part A's population, so that our own two models also face the
third join (section 10).

## 4 Queries

| Query | Data | What | Reuse |
| --- | --- | --- | --- |
| A1 | Products M, P | Vote-weighted share of 4–5-star reviews | Each review counts once per vote |
| A2 | Products M, P | The same per review year (years with fewer than 200 reviews in P pooled) | As A1 |
| A3 | Products M, P | Unweighted share over P (the control: every review weighs the same) | None |
| B1 | all, S and M | The benchmark's count-per-group instances (T6, e.g. fire complaints per make); each group's count is an output | None (the group key only) |
| B2 | all, S and M | Share per root: per vehicle and atom, per movie, per product and atom | None |
| B3 | Vehicles, S and M | The benchmark's HAVING instances (T7: vehicles with at least k complaints that report an atom), exact answers | None |
| B4 | Movies M | Per movie: at least 60% positive, with phase 16's band [.55, .65] | None |
| C1 | all, S | B1 and B2 with an LLM's labels in place of people's | None |

Requirements:
- A1–A3: h = .01.
- B1: phase 16's Q6 rule, h_k = max(.01, .25 × the share).
- B2: h = .10.
- B3 and B4: the verdict; B3 has no band, because its answers are exact counts.

Budgets:
- A: 100–8,000 reviews, with B* = 1,000.
- B1, B2: fractions of the population from 0.25% to 20%, with B* = 1% (B1) and 5% (B2).
- The benchmark study's 200 labels per atom are always one point, so that DecideSQL's protocol is compared at its own
  budget.

## 5 Designs

**Part A.** Phase 19's designs and estimator are reused unchanged: U, C, G (two-stage, group key only), QU (fan-out
only), and QC (`kevdb.allocation`: influence × the model's uncertainty; primary). The setup has:
- 2,000 replications;
- common random numbers across designs and models;
- one cell per decision model.

**Part B.** Each B query is run with these designs and answers:
- **U, C, G and QC**, with phase 16's cross-fitted difference estimator and Student's t intervals.
- **S**, the benchmark study's calibration sample used as a sampling design inside the same estimator: per atom, equal
  numbers from the five quintiles of the model's probability, inverse-inclusion weights.
- **MB**, DecideSQL's model-based answer.
  - A Platt map is fitted on S's labels, or on U's labels at our budgets.
  - The answer is the expected count Σ p_cal ± 1.96 √Σ p_cal(1 − p_cal).
  - For HAVING, the late rule: P(count ≥ k) > .5, with the count's distribution taken as independent decisions.
  - These are DecideSQL's own aggregates. They are reimplemented and checked against its functions on the benchmark's
    instances before the freeze.
- **BET0 and BETX** on B3 and B4: phase 18's betting confidence sequences, labelling each output until it is settled.
- **The study's three rules** on B3 and B4 (band, per-tuple prices, expected-error reduction), run from the study's own
  code. Each starts from 200 labels per atom and gets 100, 200 or 400 further resolutions. If that code does not run
  offline as documented, the rules are reimplemented from the paper's definitions and labelled as such.

**Part C.** U and QC on C1, with y replaced by:
- the text reference's final label (ambiguous counted as no; ambiguous dropped as a check);
- each recorded LLM variant's yes/no.

Coverage is computed against the answers people entered, and also against the labeller's own answers.

## 6 Metrics

- **A:** as phase 19.
  - Labels needed for the same loss (phase 17's finite-population rule).
  - Coverage, mean and worst tenth, with the coverage line at mean ≥ .93 and 10th percentile ≥ .90.
  - Each model's error rate by vote stratum, with the permutation test of phase 19.
  - The part of the model-only answer's error carried by the 1% most-voted reviews.
  - Phase 18's Monte Carlo resampling of every verdict.
- **B:** per output, bias, RMSE, coverage and half-width; labels needed; MB's coverage at each budget.
- **B3, B4:**
  - wrong answers per instance: B3 any membership that differs from the gold, B4 phase 16's band rule;
  - labels used;
  - coverage at stopping, for the sequential designs.
- **C:** coverage of the answers people entered, and of the labeller's own answers.

## 7 Lines and expectations (to be frozen in `p20.txt`)

**A**, per decision model, on A1 and A2:
- Readings, as phase 19: "pays off" if QC meets the coverage line and every prior design (U, C, G) that meets it needs at
  least 1.5× its labels. "Gain in validity" if QC meets it and no prior design does.
- Expectation: QC pays off or gains in validity with all three models.
  - QU is within 1.4× of QC.
  - A3 is identical by construction.
  - The models' errors differ by vote stratum, direction not predicted.

**B1, B2**:
- Readings: the same readings with QC as the primary design and U, C, G and S as prior designs.
- MB is "valid" on a query if it meets the coverage line.
- Expectation: on B2, G and QC pay off against U, C and S, as on phase 16's per-movie shares.
- Expectation: MB misses the coverage line on most tier-M queries and on some tier-S queries. Two reasons:
  - Its intervals treat decisions as independent, yet the study estimates a shared effect per root with a standard
    deviation of 0.7–1.8.
  - Its calibration rests on 200 labels per atom: 0.25% of an atom's decisions at tier M.

**B3, B4**:
- Reading: BETX "pays off" if it meets the coverage line at stopping and the best fixed design meeting it needs at least
  1.5× its labels (phases 17–18).
- The study's rules get no verdict. Their wrong answers at equal labels are reported beside BETX's.
- Expectation: BETX pays off on B4, as on phase 16's movies.
- Expectation: on B3, the study's rules leave errors at every budget below full labelling, while BETX stops only when the
  answer is settled.

**C**:
- Reading: "LLM labels suffice" for a labeller and domain if U and QC with its labels meet the coverage line against the
  answers people entered.
- Expectation: no labeller suffices on at least two of the three domains. The miss is largest on Vehicles, where the form
  and the narrative disagree most.

## 8 Steps, time and cost

1. **Downloads, after the owner's OK** (about 30 minutes, no cost):
   - the archive;
   - the two code repositories, with their commits recorded;
   - the Electronics lines.

   All go under `experiments/database/data/p20/`, which git ignores.
2. **An inventory without labels** (about 1 hour):
   - tiers, roots, texts and group sizes;
   - the vote distribution;
   - part A's matching rule;
   - the overlap with phase 16;
   - DecideSQL's aggregates reproduced on a few instances.

   No model answer is compared with a label before the freeze.
3. **Optional:** Jev and Kev-0.8B on part A's population.
4. **The standard and the code, then the freeze** (about 6 hours):
   - `p20.txt` (the standard);
   - `p20_data.py`, `p20_run.py`, `p20_report.py` and `p20_run.sh`;
   - `tests/test_p20.py`;
   - a rehearsal on labels simulated from the models' answers, with a failure drill.
5. **The run**: replay only, detached, about an hour with 14 processes.
6. **Writing it up** (about 3 hours): a README section with figures, and a row in `docs/overview.md`.

In total about two days. No paid call is needed; the optional Jev answers would cost about $0.3, capped at $0.50.

## 9 Rules and risks

**Rules** (as in phases 16–19):
- Answers entered by people are the truth: the complaint form, the critic's verdict, the reviewer's stars. The LLM panel
  is never the truth; in part C it is the labeller under test.
- Criteria are frozen before any design runs on real labels, and analyses added later are labelled post hoc.
- Timestamps come from `date`. The run is detached from the session.

**Seen before** (disclosed in `p20.txt`): the two IBM papers' results, including model accuracy against the gold, the
calibration tables, the T7 errors and DecideSQL's 92% coverage.

**Risks:**
- **The form and the narrative disagree.** On "towed", the decision models' confident yeses match the form less than half
  the time at tier M. This lowers the gain from labels but not the validity of a design-based interval.
- **Small roots.** Many roots have few texts (about 7 per product at tier M), so per-root intervals are wide at any
  budget. The share of roots with at least two labelled texts is reported.
- **Part A's population is a sample of Electronics.** Tiers sample roots by their number of reviews, so P is not all of
  Electronics.
- **The models may have seen the reviews in training.** The study cannot rule out that its decision models saw Rotten
  Tomatoes or Amazon reviews.
- **The study's code** is a dependency. Its commit is recorded, and failures are handled as in section 5.

## 10 Decisions for the owner

1. **Scope.**
   - Parts A and B main, C secondary, as written. Top-k and set queries are out.
   - Alternative: B and C only, which needs no Electronics download.
2. **Downloads**, all into `experiments/database/data/p20/`, not committed:
   - `decide-study-data-v1.tar.gz`, 177.4 MB, from the v1.0 release of github.com/decidesql/decide-study (Apache-2.0).
   - The study's and DecideSQL's code (about 2 MB and 8 MB, Apache-2.0).
   - The first 250,000 lines of Amazon Reviews 2023 `Electronics.jsonl` from Hugging Face, about 130 MB of a 22.6 GB file.
3. **Spending.**
   - None is required.
   - Optional: Jev on part A's population through the official API, about $0.3, capped at $0.50, plus Kev-0.8B locally
     at no cost.
   - Recommended: yes, so that all three real joins have Jev's answers.
