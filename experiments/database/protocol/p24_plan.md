# Phase 24 plan: robustness of the paper's numbers, and a second reader for phase 23

Drafted 2026-12-15. Status: approved by the owner on 2026-12-15 with the recommended choices of section 8; not
started. Nothing below has run. The criteria will be frozen in `p24.txt` before any new reading runs on real labels, and
`p24.txt` will prevail on criteria. The phase starts only on the owner's word (planned for week 3 of the paper plan, 28
Dec–3 Jan; part E's reading in week 4).

## 1 Question

The evaluation of 15 December (its §2–3 and §8; not in this repository) asks for four checks on numbers the paper will
quote, none of them a new question, and for a second reader of phase 23:

- **A. How concentrated are the weights?** On DecideBench one review carries 29% of the votes and the most-voted 1%
  carry 66%. Report Kish's effective number of rows per weighted output, on citations and on both vote joins.
- **B. Does C1 rest on a few reviews?** On the vote joins, "only designs that use the weight cover" may mean "only
  designs that label the few dominant reviews for certain cover". Remove the most-voted reviews and read phase 22's
  readings again.
- **C. Do the conclusions hold at a stricter coverage line?** The line (mean coverage at least .93, 10th percentile at
  least .90) is our own. Read the conclusions of C1–C3 at a stricter one.
- **D. How large is the Monte Carlo error of each headline number?** Give each at its phase's comparison budget with its
  Monte Carlo standard error, and say how often its verdict holds under resampling.
- **E. A second reader for phase 23** (decided by the owner on 15 December). Phase 23 was read by one reader, the owner,
  who knew the hypothesis. An independent reader reads 100 of the 300 items blind; the draw and the analysis are frozen
  with this phase, before the page is handed over.

Not in this phase:
- **DecideSQL's label planner, replayed on counts.** Check 3 (15 December: a reading of DecideSQL's code and report)
  found that the planner serves set queries, picks labels by a deterministic rule and reports no interval. Extending it
  to counts would be our construction, not DecideSQL's. Left out by the owner on 15 December.
- **The exact count in `kevdb.allocation`** (week 3). It is a correctness fix with tests, using phase 21's rule
  unchanged, not a phase.
- New data, new models, and any phase after this one. The evaluation puts them on hold.

## 2 What earlier work already does

| Work | What it does | Use here |
| --- | --- | --- |
| Kish, *Survey Sampling* (1965) | The design effect of unequal weights; the effective number of rows n_eff = (Σ a)² / Σ a². | Part A. Standard reference. |
| Morris, White and Crowther, *Statistics in Medicine* 38(11), 2019; Koehler, Brown and Haneuse, *The American Statistician* 63(2), 2009 | Simulation studies should report the Monte Carlo standard error of every performance measure; for a coverage c from R draws it is √(c(1 − c)/R), about .005 at c = .95 and R = 2,000. | Parts C and D. Standard references. |
| Cohen, *Educational and Psychological Measurement* 20(1), 1960; Landis and Koch, *Biometrics* 33(1), 1977 | Cohen's κ for two readers on nominal categories; the usual descriptive bands. | Part E. Standard references. |
| Koomullil, arXiv 2611.13215 (v2, 22 November 2026) | Independent readers move an estimated total by 2.7× its sampling interval. | Part E is a check of the same kind on phase 23. |
| Phase 18 part C (`p18_mcerror.py`; used again in phase 20) | Resamples the frozen cell summaries (mean losses from their standard errors, each output's coverage as a binomial over its draws) and recomputes multiples and verdicts. | Part D extends it to the paper's headline numbers. |
| Phase 21 (`p21_methods.kish`) | The Kish effective number of a labelled sample's design weights, used by its W rule. | Part A reports it for the weighted draw at the comparison budget. |

arXiv is checked again from 13 December before the freeze (the related-work search of week 2).

## 3 Data

Everything is on disk. Nothing is downloaded and no model is called.
- Phase 17: 20,058 arXiv papers and their citations, with Jev's and Kev-0.8B's answers (`out/database/p17`).
- Phase 19: 20,000 Amazon reviews in four categories with their helpful votes, with Jev's and Kev-0.8B's answers
  (`out/database/p19`).
- Phase 20: part A, 1,934 DecideBench product reviews and their votes with five models; parts B1 and B2
  (`out/database/p20`).
- Phases 21 and 22: their cells and results, and pgdocket's 500 records as phase 22 stored them (`out/database/p21`,
  `out/database/p22`).
- Phase 23: the 300 items, the key and the owner's readings (`out/database/p23`).

Every input is checked against the checksums frozen in its phase's standard before the freeze.

## 4 Parts

### A. The effective number of rows

Per weighted output: phase 17's A1 (5 topics) and A2 (25: per citing year and topic); phase 19's R1 (4 categories) and
R2 (17 years); phase 20 part A's A1 (1) and A2 (10 year groups). For each output:
- the rows with a weight, and n_eff = (Σ a)² / Σ a²;
- the largest row's share of the weight, and the top 1%'s share;
- under the weighted draw (QU) at the comparison budget: the rows labelled for certain and their share of the weight,
  and phase 21's Kish number of the labelled sample, averaged over 2,000 draws. QU's chances depend on the weights only,
  so no label is read.

Part A reads no label and could run before the freeze; it runs after it, with the rest.

### B. Leave the most-voted reviews out

On both vote joins, remove the k most-voted reviews of each category: phase 19's four categories and DecideBench's one.
k is 1, 10, and 1% of the category's reviews (DecideBench: 19). Ties at the cut are broken by the phase's row order. The
removed reviews are dropped, not labelled for free, and every output is defined again on the rows that remain.

Then run each phase's cells again on the reduced data, with everything else unchanged:
- queries: R1, R2 and the control R3 (phase 19); A1, A2 and the control A3 (phase 20 part A);
- designs: U, C, G, QU, QC, and phase 22's PPS;
- models: Jev and Kev-0.8B (phase 19); all five (phase 20 part A);
- budgets: each phase's grid (phase 19: 100–16,000, B* = 1,000; phase 20 part A: 50–1,600, B* = 200);
- 2,000 draws per cell, with the phase's own random-number streams.

With k = 0 the run must reproduce the frozen cells exactly (a test).

Readings at each k are phase 22's, unchanged: the weight does it; uncertainty adds; the model adds to the estimate.
Beside them: each design's coverage at B*, and part A's measures for the reduced data. **C1 rests on the top k** on a
join if, at some k, the weight no longer does it on a weighted query and model where it did at k = 0.

### C. A stricter line

**The strict line:** mean coverage at least .94 and 10th percentile at least .92; for a single output, the mean only.
The mean line is the nominal 95% less two Monte Carlo standard errors at 2,000 draws, as the evaluation suggests. The
10th-percentile line rises from .90 to .92.

Re-read at the strict line, from the frozen cells (no new draw):
- phase 22's part A readings, on phases 17, 19 and 20 part A;
- phase 20 part B: the queries on which each design and DecideSQL's model-based answer (MB) are valid, in B1 and B2;
- phase 21: every rule on every tier, budget and design;
- phase 22: pgdocket's cells under uniform labels, with its interval, T and E;
- part B's cells.

For each statement of C1–C3 in the outline, the reading is **unchanged** if the same designs meet the line on the same
queries, so every ratio and count in it stands. Otherwise it **changes**, and the write-up says how. The figures and
the paper keep the paper's line; the strict line is reported beside it.

### D. Monte Carlo error of the headline numbers

The numbers, each at its phase's comparison budget:

| Claim | Number | Source |
| --- | --- | --- |
| C1 | U, C and G need 8.5–12.1× QU's labels on citations | phase 22 A, phase 17's cells, B* = 1,000 |
| C1 | U, C and G cover 10–25% of the time on DecideBench's A1 | phase 20 A, B* = 200 |
| C2 | PPS needs 1.74–1.83× (Jev) and 1.40–1.41× (Kev-0.8B) QU's labels on citations, 4.6–5.1× on phase 19, 3.05–3.56× on DecideBench | phase 22 A |
| C2 | QU needs 1.18–1.37× QC's labels on phase 19, 1.30–1.80× on DecideBench (pplx, flash, Kev-0.8B), 0.99–1.06× on citations | phase 22 A |
| C2 | the break-even budgets against the answer without labels | phase 22 A |
| C3 | MB valid on 10 of 108 count queries; U, C, G and the study's sample on 74–88; QC on 68 | phase 20 B1 and B2, 200 labels per atom |
| C3 | MB's coverage by the group's positives: 98% with none, 67% with more than ten | phase 20 B |
| C3 | E at least .989 mean and .975 10th percentile under uniform sampling; T's 10th percentile .46–.48 at 20% of the vehicle tiers | phase 21 |
| C3 | E's width against T's: within 6% under uniform sampling except one setting (10.2%), up to 1.44× under QC; the floor 1.3–1.8× | phase 21 |
| C3 | pgdocket under uniform labels: its interval .826, T .892, E .931 | phase 22 B |

**Method:** phase 18 part C's, unchanged, applied to these cells. Each mean loss is resampled from a normal with its
stored standard error; each output's coverage is a binomial over its 2,000 draws. Each multiple, count and verdict is
recomputed with its phase's frozen rules, in 2,000 resamples.

**Reported per number:** the value, its Monte Carlo standard error, the 95% range of the resamples, and the share of
resamples in which its verdict holds.

The designs share random numbers, so their losses are positively correlated. Resampling them independently makes the
ranges of multiples conservative (wider than the true Monte Carlo error).

### E. A second reader for phase 23

**Draw.** 100 of phase 23's 300 items, in proportion to its strata:
- 40 of the 119 confident disagreements;
- 44 of the 131 other disagreements;
- 16 of the 50 agreements.

The draw uses `Generator(PCG64(SeedSequence([<freeze date>, 24])))`. It is shuffled and numbered 1–100. Phase 23's
page builder makes the page, unchanged: the item number and the text only. The question and the three answers are
phase 23's: positive, negative, or can't tell from the text. The sample, the page and the key are frozen with this
phase's standard.

**Reader.** Someone independent of the project, whom the owner chooses. They have not seen the project's results and are
told only the question. They read on the owner's machine, do not look reviews up, and the owner does not discuss items
with them. About 20–30 minutes.

**Analysis** (frozen before the page is handed over; it runs once on the returned file):
- **κ:** Cohen's κ between the two readers over the 100 items and over the 84 disagreements; the 3 × 3 table and the raw
  agreement.
- **Shares:** phase 23's shares on the disagreements (with the label, with Jev, can't tell) under each reader, on these
  items, with the stratum weights 119/1,362 and 1,243/1,362.
- **Intervals:** 2,000 bootstrap resamples of items within strata.
- **Readings:**
  - **reliability**, Landis and Koch's bands, descriptive: at most .40 fair or worse; .41–.60 moderate; .61–.80
    substantial; above .80 almost perfect;
  - **phase 23 holds with a second reader** if phase 23's Main 1 is material under the second reader too: the lower end
    of the share siding with Jev is at least .10;
  - **the readers differ on what the text settles** if their can't-tell shares on the disagreements differ by more than
    .10.

## 5 Expectations (to be frozen in `p24.txt`, so that they can be wrong)

1. **A.** DecideBench's A1 has n_eff below 10 (known: its two largest shares, 29% and 16%, bound it at 9.1). Every
   output of phase 17 and phase 19's R1 has n_eff of at least 30. Under QU at B*, the rows labelled for certain carry at
   least half of A1's votes on DecideBench, and under a quarter in every phase 19 category.
2. **B.** On phase 19 the weight does it at every k (its top 1% carry 34% of the votes). On DecideBench's A1 it does at
   k = 1 and 10. With the top 1% removed (19 reviews), U, C and G meet the line on A1 with at least three of the five
   models and need under 1.5× QU's labels, so C1 rests on the top 1% there.
3. **C.** On citations and phase 19 every reading of C1 and C2 is unchanged. On DecideBench's A1, QU or QC misses the
   strict line with at least one model (QC covered .936–.955), so some readings change. MB and the design-based designs
   are valid on fewer of phase 20's 108 queries, and U, C, G and the study's sample each on more than MB. E meets the
   strict line on every tier, budget and design under uniform sampling. On pgdocket no interval meets it (E's .931 is
   below .94; known).
4. **D.** Each C1–C2 multiple at its comparison budget has a Monte Carlo standard error below 10% of its value. Phase
   21's width verdict holds in about half the resamples (phase 21 reported 45%).
5. **E.** κ is between .30 and .60 over the 100 items. Phase 23 holds with the second reader. The readers differ on what
   the text settles. Where both give a verdict, they agree on at least 80% of the items.

## 6 Steps, time and cost

1. **The standard and the code** (about 3 hours): `p24.txt`; `p24_methods.py` (n_eff, the removal of the top k, the
   strict-line re-reading, the resampling, κ); `p24_run.py` and `p24_run.sh` (part B's cells); `p24_report.py`;
   `p24_sample.py` (part E's draw and page, with phase 23's page builder); `tests/test_p24.py`:
   - n_eff against hand-computed cases;
   - with k = 0, part B reproduces the frozen cells of phases 19 and 20 part A exactly;
   - at the paper's line, the re-reading reproduces every frozen verdict of phases 20–22;
   - the resampling reproduces phase 20's reported shares of resamples with its seed;
   - κ against a hand-computed table;
   - part E's page carries no row key.
2. **Rehearsal** on phases 19 and 20's simulated labels, with a failure drill; then the freeze, with checksums appended
   to `p24.txt`. Part E's sample, page and key are frozen in the same block.
3. **The run**, detached: part B's cells, then parts A, C and D from the frozen cells. Phase 19's 240 cells took 57
   seconds, so with three values of k and PPS the run takes minutes.
4. **Write-up** (about 1.5 hours):
   - one robustness figure (n_eff and leave-top-k-out; figure 2 of the outline);
   - a table of headline numbers with their Monte Carlo errors;
   - the strict-line table;
   - a README section, and rows in `docs/overview.md` and `protocol/README.md`.
5. **Week 4: part E.** The second reader reads, which takes 20–30 minutes of theirs. The analysis runs once. Phase 23's
   figure is redrawn with two readers. About 1 hour of mine.

In total about 5–6 hours of work. No download, no model call, $0.

## 7 Rules and risks

**Rules (as in phases 16–23):**
- The answers people entered are the truth.
- The earlier phases' designs, estimates, draws and seeds do not change.
- The criteria are frozen in `p24.txt` before any new reading runs on real labels, and the rehearsal uses simulated
  labels.
- Analyses added after seeing results are labelled post hoc.
- Timestamps come from `date`. The run is detached, and no script is edited while it runs.
- pgdocket's files are only read.

**Seen before** (disclosed in `p24.txt`): every result of phases 16–23, the evaluation of 15 December, and check 3.
Parts A, C and D re-read numbers already seen. What is new is part B's cells, the strict-line verdicts, the Monte Carlo
errors, and part E. The strict line's mean (.94) is the evaluation's suggestion. Its 10th-percentile value (.92) was set
here, after the coverage of phases 16–22 was seen, and the owner chose it on 15 December.

**Risks:**
- **Removing the top reviews changes the question.** Leave-top-k-out says how much of C1 rests on a few reviews. It does
  not estimate the original query.
- **Part D's ranges for multiples are conservative**, since the designs' shared random numbers are resampled
  independently.
- **The second reader may not be fully independent.** The owner chooses someone who has not seen the results, but a
  reader may guess the purpose from how many texts are ambiguous.
- **100 items give wide intervals on the shares.** κ is the main reading.
- **The texts state no license.** The page stays on the owner's machine, where the reader reads it.

## 8 Decisions for the owner

**Decided on 15 December** (the owner took the recommended choice on each open point):
- phase 24 in week 3, frozen before running, with no model calls;
- a second, independent reader on 100 of phase 23's items in week 4, whom the owner finds;
- the strict line: mean at least .94 and 10th percentile at least .92;
- k: 1, 10, and the top 1% of each category;
- DecideSQL's planner is not replayed on counts (a part F would have labelled the most uncertain decisions first on
  phase 20's count cells, with MB's interval);
- the second reader reads on the owner's machine.

**Open:** the start, on the owner's word.
