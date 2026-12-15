# Phase 21 plan: per-group intervals for rare labels

Drafted 2026-12-12. Status: not approved; nothing has run. No interval rule below has been computed on real labels. The
criteria will be frozen in `p21.txt` before any rule runs on real labels, and `p21.txt` will prevail on criteria.

## 1 Question

Every interval of phases 16–20, and of `kevdb.allocation`, is phase 16's. For output k (a group's share):
- the estimate θ̂_k = Σ_i a_ik [ŷ_i + x_i (y_i − ŷ_i)/π_i];
- the variance estimate V̂_k = Σ_i a_ik² x_i (y_i − ŷ_i)² (1 − π_i)/π_i²;
- the 95% interval θ̂_k ± t_df √V̂_k, clipped to [0, 1]; df is the number of the output's labelled rows with π_i < 1,
  minus one. The interval is [0, 1] when df < 1, or when V̂_k = 0 and some row of the output is unlabelled.

Here x_i marks a labelled row, π_i is its inclusion probability, ŷ_i its cross-fitted calibrated prediction and a_ik its
weight in output k. This interval is called T below.

V̂_k is built only from the residuals that were drawn. The large residuals sit on the rows whose label the model gets
confidently wrong. When a group has few such rows and none is drawn, V̂_k is small and the interval is narrow around a
wrong value. Phase 20 met this on DecideBench:
- On the small vehicle tier (5,968 complaints, 80 makes, rare atoms such as fire), no design met the coverage line on most
  of the 36 count-per-group readings at 200 labels (U 10, C 16, G 3, QC 5, S 13 of 36).
- On the same tier, coverage by the group's true count of positives at 200 labels (pplx-decider; `coverage_by_count` in
  phase 20's results): U .95 (1–3 positives), .74 (4–10), .76 (more than 10); QC .85, .77, .77.
- GMC has 316 complaints and one fire. Under U, T covers its fire share 66–83% of the time at 200 labels and 56–80% at
  20% labelled, depending on the decision model. (The example in `p20.txt`'s rehearsal, 179 complaints and one fire
  covered about a third of the time, used simulated labels.)

Phase 20's cells show what decides it (computed while drafting this plan; section 9). Take each output's rarer label (the
one held by fewer of its rows). Under U every row has the same π, so the expected number of labelled rows of the rarer
label is λ_k = (rows of the rarer label) × B/N. Consider the outputs that hold the rarer label, expect at least two
labelled rows, and expect fewer than five labelled rows of the rarer label (0 < λ_k < 5). Pooled over B1, B2 and the three
decision models, T misses the coverage line on them on every tier:

| Tier | Budgets where T misses the line | Mean / worst tenth at 20% labelled |
| --- | --- | --- |
| Vehicles S | every budget (15–1,194 labels) | .77 / .48 |
| Vehicles M | every budget (200–16,117) | .77 / .46 |
| Movies S | from 5% (490) | .95 / .86 |
| Products S | from 1% (95) | .90 / .71 |

On outputs expecting at least five labelled rows of the rarer label, T covers .94–.95 on average at 20% (worst tenth
.91–.94). On the rare outputs, coverage falls as the budget grows: more labels give these groups a finite interval, but
still almost no labelled row of the rarer label.

This phase asks:
- **Main.** Can the per-group 95% interval be made valid on outputs with few labelled rows of their rarer label, without
  losing its width elsewhere? Four kinds of repair are compared on phase 20's draws:
  - exact or betting intervals per group;
  - a conservative variance floor;
  - a Wilson-type correction for Horvitz–Thompson totals;
  - a fallback to the sure bound [known positives, known + unlabelled] for small groups.
- **Main.** Which of them can be valid under unequal inclusion probabilities (the query-aware design QC, the library's
  default), and what does validity cost there?
- **Secondary.** Do the repairs keep the weighted outputs of phase 20's third join (part A) valid and as narrow? Does any
  of them repair the per-year output A2, where QC missed the coverage line with four of five models?

Out of scope:
- The designs, the estimate and the budgets. Only the interval changes, so every estimate, loss and "labels needed" of
  phase 20 stays as it was. A design change (for example a larger uniform share for rare atoms) would be a later phase.
- LLM labels (phase 20's part C) and the sequential verdicts (B4).
- New data, new models, downloads.

## 2 What earlier work already does

Checked on 2026-12-12. "Text" means read in the paper; "abstract" means the abstract or the publisher's page only; "via"
names the source read instead. The rows of `p16_plan.md`, `p17_plan.md` and `p20_plan.md` still apply.

| Work | What it does | Relevance |
| --- | --- | --- |
| Franco, Little, Louis, Slud, "Comparative study of confidence intervals for proportions in complex sample surveys", JSSAM 7(3), 2019 (text, accepted manuscript) | Binomial intervals (Wilson, Agresti–Coull, Clopper–Pearson, Jeffreys and others) with n replaced by an effective sample size p̂(1 − p̂)/Var̂(p̂). Wald under-covers small proportions. With clustering and a simple design-based variance, every interval under-covers; a model-based ("anticipated") variance does better than the adjustments of Korn–Graubard and Dean–Pagano. Recommends Wilson or the uniform-prior Bayes interval. Samples whose estimated variance is 0 are set aside. | The basis of W and of F's floor. The case they set aside, a variance estimate at or near zero, is the one phase 20 met. |
| Korn, Graubard, Survey Methodology 24(2), 1998 (via Franco et al.; the publisher's PDF refused access) | Clopper–Pearson with the effective sample size and a degrees-of-freedom factor (t_{n−1}/t_d)². Recommended for small expected numbers of positives. | The standard survey repair for rare proportions. Labels only: no model. |
| Brown, Cai, DasGupta, Statistical Science 2001; Agresti, Coull 1998 (via Franco et al.) | Wald's coverage is erratic. Wilson or Jeffreys for small n; Agresti–Coull ("add two successes and two failures") for large n. Built for simple random samples, not unequal weights. | The binomial case. |
| Fay, Feuer, Statistics in Medicine 1997 (via the documentation of the R package asht, written by Fay) | Gamma intervals for weighted sums of Poisson counts. The upper limit adds one event of the largest weight. It was the only method keeping at least nominal coverage in every simulation of Ng et al. (2008), and it is conservative; the package's other options add a smaller weight. | A "plus one" repair for Horvitz–Thompson-type totals. With weights 1/π, its upper limit at zero events is set by the smallest π (section 5.2). |
| Shekhar, Xu, Lipton, Liang, Ramdas, "Risk-limiting financial audits via weighted sampling without replacement", UAI 2023 (text) | Confidence sequences for a weighted mean of N values sampled without replacement, under any predictable sampling distribution over the remaining items, by importance-weighted betting (Theorem 1). Side information enters as control variates (Theorem 2). Recovers Waudby-Smith and Ramdas's uniform case (their Appendix E). | Makes betting valid under unequal inclusion probabilities, once Poisson draws are read as such a sequence (section 5.2). |
| Stark, "ALPHA", arXiv 2201.02707, 2022 (abstract) | Betting tests for audits with or without replacement, Bernoulli sampling, weights proportional to size, and comparison audits. | The same tools in election audits. |
| Waudby-Smith, Ramdas, NeurIPS 2020 and JRSS-B 2024 (as in phase 18) | Betting confidence sequences for sampling without replacement in a uniformly random order. | Phase 18's `p18_methods.betting`, used here as B. |
| Chen, Zhou, Lee, Chamandy, Hohnhold, arXiv 2604.03827, accepted by the Annals of Applied Statistics (abstract) | Rate estimation with Horvitz–Thompson weights under importance sampling. States that intervals for rare events need new study; proposes an exponential bootstrap. | The same problem for one rate; approximate. |
| Chen et al., aPPE, arXiv 2612.14748 (abstract) | Adaptive sampling, inverse-probability weighting and a mixture of betting e-processes; valid in finite samples. | One benchmark metric; no groups. |
| Sui, Zhou, Zhou, Dai, "Prediction-powered conditional inference", arXiv 2603.05575 (abstract) | Prediction-powered intervals for a conditional mean at one point; asymptotic. | No rare outcomes, no finite populations. |
| Zrnic, Candès 2024; Li, Zrnic, Candès 2025 (as in phase 16) | π ∝ the model's uncertainty, mixed with uniform for robustness; asymptotic intervals. | QC's design. Their intervals rest on the same approximation as T. |

**Conclusion.**
1. Survey statistics has standard repairs for rare proportions: exact or score intervals with an effective sample size.
   In the works checked they are built for labels alone and evaluated on samples with a positive variance estimate. None
   is evaluated for a model-assisted difference estimate whose variance estimate collapses when no rare label is drawn.
2. Exact sequential intervals under unequal sampling probabilities exist (Shekhar et al.; ALPHA). Phases 16–20's Poisson
   draws can be read as such a sequence (section 5.2; an elementary argument with exponential clocks). Under QC this
   validity has a price: when no rare label is drawn, any interval valid for every labelling is as wide as the smallest
   inclusion probability dictates.
3. No work checked compares these repairs on real labels for many group outputs at once, or under a query-aware design.
   Phase 21 does, on phase 20's frozen draws, at no cost.

## 3 Data

Phase 20's frozen inputs, unchanged. Nothing is downloaded and no model is called.
- DecideBench as built by phase 20 (`experiments/database/data/p20/built/`, not committed):
  - Vehicles S: 5,968 complaints on 300 vehicles (80 makes);
  - Vehicles M: 80,583 complaints on 3,000 vehicles (198 makes);
  - Movies S: 9,800 reviews on 500 movies;
  - Products S: 9,460 reviews on 1,250 products;
  - the 80 instance lineages, the answers people entered (the truth) and the recorded P(yes) of the three decision
    models (pplx-decider-v1.2, pplx-decider-flash-v1.2, elephant-1).
- Part A: the 1,934 tier-S product reviews with at least one helpful vote, with Jev's and Kev-0.8B's answers collected in
  phase 20 (`out/database/p20/answers.*.jsonl`).
- Phase 20's cells (`out/database/p20/cells/`, all 7,451 present): the reference for the replay check.
- Phase 20's rehearsal cells (`out/database/p20_rehearsal/cells/`, simulated labels): the reference for the rehearsal.
- Checked on 2026-12-12: the four built tables, `instances.json`, both answer files, and `p16_methods.py`,
  `p17_methods.py`, `p18_methods.py`, `p20_data.py`, `p20_methods.py` and `p20_run.py` match the SHA-256 frozen in
  `p20.txt`. Step 1 checks the rest.

## 4 Queries

Phase 20's queries, budgets and truths, unchanged:

| Query | Data | Outputs | Use |
| --- | --- | --- | --- |
| B1 | all four tiers | the 36 count-per-group instances (T6); each group's share | main |
| B2 | all four tiers | the 11 share-per-root queries (per vehicle and atom, per movie, per product and atom) | main |
| B3 | Vehicles S and M | the 24 HAVING instances (T7), read from B1's and B2's intervals | groups decided, honesty |
| A1–A3 | Products S, 1,934 voted reviews | vote-weighted share, per year group (10 groups), unweighted share | secondary: weighted outputs |

- Budgets are phase 20's grids: for B1 and B2, 0.25%–20% of the tier plus 200 labels (Vehicles S 15–1,194, Vehicles M
  200–16,117); for A, 50–1,600.
- Each output's requirement h_k enters only the loss, which this phase does not change.
- 2,000 draws per cell, with phase 20's random numbers (SeedSequence([20261211, d, r])).
- Replayed: phase 20's 5,175 B1 and B2 cells and 450 part A cells, of its 7,451. Parts C and B4 are not replayed.

## 5 Designs and interval rules

Phase 20's designs run unchanged on phase 20's draws: U, C, G, QC (primary) and S on B1 and B2; U, C, G, QU and QC on A.
For every draw, each rule below turns the same labelled set, π, ŷ, θ̂_k and V̂_k into an interval. The reported estimate
stays θ̂_k.

Notation for output k:
- L_k: its rows (n_k of them); m_k: its labelled rows;
- s_k: the labelled rows of its rarer observed label (the smaller of its labelled positives and labelled negatives);
- the sure bound: [Σ_{L_k} a_ik x_i y_i, Σ_{L_k} a_ik x_i y_i + Σ_{L_k} a_ik (1 − x_i)]. It holds whatever the unlabelled
  rows are.

### 5.1 Rules

| Rule | Interval | Repair |
| --- | --- | --- |
| T | phase 16's (section 1) | baseline; must replay phase 20 exactly |
| D | the sure bound where m_k < 5; elsewhere T intersected with the sure bound | fallback for small groups |
| F | T with V = max(V̂_k, Ṽ_k), where Ṽ_k = Σ_{i∈L_k} a_ik² (1 − π_i)/π_i · q_ik(1 − q_ik) and q_ik is ŷ_i clipped to [1/(n_k + 1), n_k/(n_k + 1)] | conservative variance floor |
| W | Wilson's interval (Franco et al., eq. 5) with n replaced by n*_k = θ̂_k(1 − θ̂_k)/V̂_k × (z/t_df)² (Dean and Pagano's factor) and X by θ̂_k n*_k. Where the output has no labelled row of one of the two labels, or V̂_k = 0, n*_k is Kish's effective size of its labelled rows, (Σ a_ik x_i/π_i)² / Σ (a_ik x_i/π_i)². | Wilson-type correction for Horvitz–Thompson totals |
| E | T, except where s_k < 5: the exact count interval below | exact per group |
| B | T, except where s_k < 5: phase 18's betting sequence (`p18_methods.betting`'s capital, kinds y and r at α/2 each, unchanged), rows in increasing U1, read after the m_k labelled rows. U only. | betting per group |

- **F.** Ṽ_k is the variance θ̂_k would have if each row's label were a coin with its calibrated probability: the
  "anticipated variance" (Isaki and Fuller) that Franco et al. found better than design-based estimates. Unlike V̂_k it
  uses every row of the group, labelled or not, so it does not vanish when no rare label is drawn. The clip keeps about
  one expected row of each label per group. The maximum keeps V̂_k wherever the drawn residuals show more variance.
- **W.** The score interval does not collapse near 0 or 1 the way θ̂ ± t√V̂ does. With no labelled row of one label, the
  interval is about as wide as Wilson's on a simple random sample of the labelled rows' effective number.
- **E, the exact count interval.** It is computed on the label with fewer labelled rows and divided by n_k.
  - Equal π (U; S approximately, since S draws a fixed number per fifth): given m_k, the labelled rows are a simple
    random sample of the group. The interval is the hypergeometric one in Clopper–Pearson form: every count M with
    P(S ≤ s | M) > .025 and P(S ≥ s | M) > .025, S the number of labelled positives.
  - Unequal π (C, QC): the number of labelled positives is a sum of independent draws, one per positive row, each more
    likely as its π grows. A count M is kept unless the observed count has probability at most .025 in its tail even
    when the M − s unseen positives sit where that is least surprising: on the unlabelled rows with the smallest π for
    the upper end, the largest π for the lower end. Tails are exact Poisson-binomial sums.
  - G: the same, given the pilot. The pilot's labelled rows are known; the second stage's π decide the placement.
  - Not defined for weighted outputs (A1, A2).
- **The switch at five.** E and B replace T only where s_k < 5. T's failures sit on outputs expecting fewer than five
  labelled rows of the rarer label (section 1), and five rows of each label is the usual floor for a normal
  approximation. The switch looks at the labels, so the switched rules are not exact; their coverage is measured.
- **Reported beside, without readings:**
  - W4: the Agresti–Coull ("plus four") form of W (Franco et al., eq. 6);
  - FW: W with n*_k computed from F's variance max(V̂_k, Ṽ_k) (Franco et al.'s model-based effective size);
  - E*: E on every output, not only where s_k < 5 (U and S).

### 5.2 Which rules can be valid when inclusion probabilities differ

"Valid for every labelling" means: whatever the labels are, the interval covers with probability at least .95 over the
draw. The coverage line is a weaker, empirical check on these labels.

| Rule | U | S | C, QC | G |
| --- | --- | --- | --- | --- |
| T, F, W | approximate | approximate | approximate | approximate |
| D | sure where used; T elsewhere | same | same | same |
| E on every output (E*) | exact | near-exact | exact | exact, given the pilot |
| B (phase 18's sequences) | exact | near-exact (not run) | not valid as is | not valid as is |
| BW (importance-weighted betting) | the same as B | — | exact (not run; decision 1) | exact (not run) |

- **T, F and W** use each row's π, so they apply to QC unchanged. They rest on approximations: F on the calibrated
  probabilities, W on an effective sample size.
- **E on every output** is exact under unequal π. A positive is more likely to be labelled the larger its π, and the
  bound takes the least favourable placement consistent with the labels seen. The true placement is never less
  favourable, so the interval covers. (The switched E of section 5.1 is approximate, because the switch looks at the
  labels.)
- **B** needs a uniformly random order. Under U the labelled rows of a group are the first m_k of its rows in increasing
  U1, which is such an order, and phase 18's sequences hold at every step, so reading them at m_k is valid. Under C, G
  and QC the labelled rows are not a uniform prefix.
- **Betting can still be exact there (BW).** Poisson draws are a weighted sequential sample. Put E_i = −log(1 − U1_i)
  and c_i = −log(1 − π_i). Row i is drawn exactly when E_i < c_i. In increasing E_i/c_i, the drawn rows form a sample
  without replacement in which each next row is one of the remaining rows with probability c_j/Σ c over the remaining
  rows (independent exponential clocks). Shekhar et al.'s importance-weighted betting holds for any predictable sampling
  distribution (their Theorems 1 and 2). Their sequences hold at all times at once, so reading them at the last drawn
  row is valid. For G the clocks restart after the pilot with the second stage's π. BW is new code and is not in the
  default scope (decision 1).
- **The price of validity under QC.** QC spreads a fifth of the budget uniformly and moves the rest to rows where the
  model is unsure. A row the model is sure about is labelled with probability about π_min = 0.2 B/N. Suppose an interval
  stops short of a count M whenever none of a group's rare rows is labelled. Hiding M rare rows among the rows the model
  is sure about makes it miss with probability (1 − π_min)^M, which exceeds 2.5–5% below about 3–3.7/π_min. So an
  interval valid for every labelling must reach about that count when no rare row is labelled: about five times U's
  bound at the same budget. E, BW and the Fay–Feuer interval all pay it. Under QC, T, F and W can be narrower
  only by trusting the model about the rows it is sure of; the replay measures whether that trust holds on these
  labels. (Under G the pilot raises π_min to about 0.44 B/N.)

### 5.3 Computation

- E: hypergeometric intervals are cached by (n_k, m_k, s_k). Poisson-binomial tails are a running recursion over the
  unlabelled rows sorted by π, with s_k + 2 states.
- B: each bet is monotone in the candidate count, so the candidates kept form an interval and its ends are found by
  bisection. A test checks bisection against phase 18's full grid.
- One pass over phase 20's draws computes every rule. T's summary of each cell (coverage, half-width and loss per
  output) must equal phase 20's within 1e-12, or the cell fails.

## 6 Metrics

Per output, rule and cell (2,000 draws): coverage, mean half-width, mean lower and upper ends.

Output classes, from the truth and the design (for the analysis only; no rule sees them):
- the rarer label: the label held by fewer of the output's rows (positives on a tie); M_k is its number of rows;
- λ_k = Σ π̄_i over the rows of the rarer label, and μ_k = Σ π̄_i over all the output's rows; π̄_i is the row's mean
  inclusion probability over the draws (π_i itself for single-stage designs);
- **rare-label outputs**: M_k ≥ 1, λ_k < 5 and μ_k ≥ 2. The rarer label is present, fewer than five of its rows are
  expected among the labels, and at least two rows are expected labelled. (Below two, most draws label at most one row,
  and every rule's interval is then close to [0, 1]; including those outputs would only dilute the comparison.)
- **outputs without the rare label**: M_k = 0 and μ_k ≥ 2;
- **well-sampled outputs**: λ_k ≥ 5.

Per tier, design, rule and budget, pooled over the tier's B1 and B2 queries and the three decision models:
- coverage on rare-label outputs: mean and 10th percentile, against the coverage line (mean ≥ .93, 10th percentile
  ≥ .90); assessable with at least 20 outputs;
- coverage on all other outputs, against the same line;
- the width ratio: the median, over well-sampled outputs on which T covers at least .93, of the rule's mean half-width
  divided by T's; assessable with at least 20 outputs;
- the width ratio on outputs without the rare label, reported but not judged. After m labelled rows without the rarer
  label, a group without it and a group hiding a few of it can look alike, so a rule that covers the second must be
  wider on the first.
- phase 20's coverage by true count (0, 1–3, 4–10, more than 10), for continuity.

Also:
- B3: the share of groups decided and the wrong answers among decided, per rule (as phase 20);
- phase 20's readings for B1 and B2, recomputed with each rule's coverage (the multiples do not change; only which
  designs meet the line can);
- part A, per cheap model and query: the coverage line and the median width ratio for D, F and W (E and B are not
  defined for weighted outputs);
- the price of validity under QC: on rare-label outputs with no labelled row of the rarer label, E's mean upper end under
  QC divided by U's, at each budget;
- phase 18's Monte Carlo resampling of every verdict (seed 20261212).

## 7 Lines and expectations (to be frozen in `p21.txt`)

Readings per rule, design and tier:
- **valid on rare labels**: the coverage line holds on rare-label outputs at every assessable budget, and on the other
  outputs at every budget;
- **keeps its width**: the width ratio is at most 1.10 at every assessable budget.

Verdict per rule and design over the four tiers:
- **repairs**: valid on rare labels on every tier, and keeps its width on every tier where that is assessable;
- **valid, wider**: valid on rare labels on every tier, but wider than 1.10 on at least one;
- **partial**: valid on rare labels on at least one tier, not all;
- **does not repair**: valid on rare labels on none.

Rules with verdicts: D, F, W, E, and B (U only). Primary designs: QC (the library's) and U. Secondary: C, G and S.

Expectations (written now, so that they can be wrong):
1. T reproduces phase 20 exactly, and is valid on rare labels on no tier under U or QC. (For U this was seen while
   drafting.)
2. E repairs under U and under QC. Under QC, its mean upper end on rare-label outputs with no labelled row of the rarer
   label is 3–6 times U's at the same budget.
3. B repairs under U. On rare-label outputs it is wider than E where no rare row is labelled (it holds at every step at
   once) and narrower where the model accounts for the labelled ones; the net direction is not predicted.
4. F is valid on rare labels on at least three of the four tiers, under U and under QC, and keeps its width everywhere.
   Where it fails, the model is confidently wrong about one group's rare label far more often than about others'.
   Vehicles is the likely place, where the complaint form and the narrative disagree.
5. W is partial. It repairs outputs with no labelled rare row, not those where one or two are labelled and the model
   accounts for them.
6. D is at best partial: valid on rare labels on at most one tier (Products, whose groups are small). Most failing
   outputs have five or more labelled rows.
7. Every rule keeps its width on well-sampled outputs (ratio at most 1.10). Every rule's HAVING answers stay honest. E, B
   and F decide fewer groups than T, because they are wider on groups without the rare label.
8. Part A: F and W keep A1 valid with a width ratio at most 1.10. Whether any rule repairs A2 under QC is not predicted.

If F repairs, `kevdb.allocation` can take its floor at no cost elsewhere. If only E does, the library needs E's switch,
and under QC its intervals for rare labels will be several times wider than under U.

## 8 Steps, time and cost

1. **Inventory without labels** (about 1 hour):
   - every phase 20 input and script against `p20.txt`'s checksums;
   - the list of cells to replay;
   - π̄ for the single-stage designs.
2. **The standard and the code** (about 6 hours):
   - `p21.txt` (the standard);
   - `p21_methods.py` (the rules, pure functions), `p21_run.py` (the replay, every rule in one pass over phase 20's
     draws, with the per-cell check of T), `p21_report.py` and `p21_run.sh`;
   - `tests/test_p21.py`, including:
     - E covers at least .95 on simulated groups whose rare rows are placed adversarially, under equal π, QC-like π and a
       two-stage design;
     - B read at m_k equals phase 18's sequence at that step, and bisection equals the full grid;
     - the sure bound never misses;
     - F, W, W4 and FW against hand-computed cases.
3. **Rehearsal** on labels simulated by `p20_data.simulate`, as in phase 20 (its planted effect per root also tests F).
   T must reproduce phase 20's rehearsal cells. A failure drill, and a measurement of the run's time. Then the freeze:
   checksums appended to `p21.txt`.
4. **The run**: replay only, detached, about 3 hours with 14 processes. Phase 20's 5,625 replayed cells took 11.8
   CPU-hours; the rules are expected to add two to three times that. If the rehearsal projects more than 8 hours, the
   owner is told before the run.
5. **Writing it up** (about 3 hours):
   - a README section with figures: coverage on rare-label outputs against the width ratio, per rule, for U and QC; and
     the price of validity under QC;
   - a row in `docs/overview.md` and rows in `protocol/README.md`.

In total about a day and a half of work plus the run. No download, no model call, no spending.

Not part of this phase: changing `kevdb.allocation`. If a rule repairs under QC, a follow-up would make it the library's
interval and replay the per-group readings of phases 16–19 as a regression check (answers on disk, no cost).

## 9 Rules and risks

**Rules** (as in phases 16–20):
- The answers people entered are the truth.
- Phase 20's designs, estimate, draws and seeds do not change; only the interval does.
- The criteria are frozen in `p21.txt` before any rule runs on real labels. The rehearsal uses simulated labels.
  Analyses added after seeing results are labelled post hoc.
- Timestamps come from `date`. The run is detached from the session, and no script is edited while it runs.

**Seen before** (disclosed in `p21.txt`):
- all of phase 20's results;
- T's coverage under U by λ_k and μ_k, computed from phase 20's cells while drafting this plan on 2026-12-12 (the table
  in section 1). It set the rare-label class and its threshold of five. No other rule was computed.

**Risks:**
- **The class was drawn around T's failure.** The rules were not tuned on these labels, but the rare-label class was. A
  rule that passes here can still fail where groups differ more from one another.
- **F trusts the calibrated model.** Its floor is too small for a group whose rare label is far more common than the
  model expects. Vehicles' "towed", where the form and the narrative disagree, is the hardest case on hand.
- **The switch looks at the labels.** E and B, switched in where s_k < 5, are not exact; their coverage is measured,
  not proven.
- **Many readings.** Five rules with verdicts, five designs, four tiers. Every reading is reported, and the conclusion
  names a rule only by its pre-registered verdict.
- **Monte Carlo error near the line.** Each output's coverage rests on 2,000 draws, and every verdict is resampled as in
  phases 18–20.
- **Replay drift.** If a numerical library changed since 2026-12-11, T may not reproduce phase 20 exactly. The run then
  stops at the first cell that differs, and the environment is recorded.
- **One benchmark.** Four tiers of DecideBench; Vehicles S has only 80 makes.
- **Computation.** E's worst-case tails and B's sequences run on groups of thousands of rows. The rehearsal measures the
  time.

## 10 Decisions for the owner

1. **Scope.**
   - As written: rules T, D, F, W, E and B on phase 20's B1 and B2 cells (B3 read from them) and on its part A cells;
     replay only.
   - Leaner: B1 and B2 only (no part A), with rules T, F, W and E.
   - Broader: as written, plus BW (importance-weighted betting, section 5.2) for C, G and QC. That is about a day more of
     code and tests, and a longer run. When no rare label is drawn it cannot be much narrower than E under QC
     (section 5.2).
   - Recommended: as written.
2. **Criteria.**
   - As written: QC and U primary. A rule keeps its width if it is at most 10% wider on well-sampled outputs. The width
     on outputs without the rare label is reported, not judged.
   - Alternative: also judge the width on outputs without the rare label.
   - Recommended: as written.
3. **Running it.**
   - As phase 20: detached, 14 processes, outside the command sandbox (which refuses a process pool); about 3 hours.
   - Or inside the sandbox in one process: about 1.5–2 days.
   - Either way: no download, no spending, no model call.
