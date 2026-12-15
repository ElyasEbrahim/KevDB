# Phase 22 plan: the weighted draw as the baseline, and where intervals break

Drafted 2026-12-12. Status: scope approved by the owner on 2026-12-12; not started. Nothing below has run. The criteria
will be frozen in `p22.txt` before any new design or reading runs on real labels, and `p22.txt` will prevail on
criteria. The phase starts only on the owner's word.

## 1 Question

The owner's progress and plan of 11 December lists six checks for the analysis paper ("where decision-model errors land
in join aggregates"). Phase 20 already ran the third join (check 6). This phase takes three of the others; the owner
chose them on 2026-12-12:

- **A. The weighted draw as the main baseline (check 5).** Every earlier comparison was made against the query-aware
  design. The paper's baseline is the simpler one: labels drawn in proportion to each record's weight in the answer
  (Kim 2026; `kevdb.allocation` without the model's uncertainty, design QU). Against it: what do the designs that ignore
  the weight need, what does the model's uncertainty add, what does the model add to the estimate (the same draw, labels
  only), and how far off is the answer without any label?
- **B. Where intervals break (check 2).** pgdocket found that labelling where the model is unsure broke the coverage of
  its counts (#18); phases 16–19 did not see this, phase 20 did. Is it one mechanism, an interval that fails when few
  labelled rows carry the model's errors, and does one quantity predict where it fails in both systems and under every
  design?
- **C. A cross-check with pgdocket (check 1), KevDB's side only.** Export the three real joins and KevDB's draws, so that
  pgdocket's `estimate --weight` can be run on the same rows. The run and its reading belong to pgdocket.

Not in this phase: replaying DecideSQL's label planner (check 3, left out by the owner); the hand audit of Rotten
Tomatoes disagreements (check 4), which becomes phase 23 (250 disagreements and 50 agreements as controls, labelled
blind, as the owner decided on 2026-12-12).

**What is known already** (all seen; most of task A re-reads these numbers):

| Join | Designs that ignore the weight | Weight only (QU) against query-aware (QC) | Answer without labels |
| --- | --- | --- | --- |
| Phase 17, arXiv × citations | 8.6–12× | 0.99–1.06× | machine learning +20.9 points (yes answers) |
| Phase 19, Amazon × votes | 6.7–10.5× (Kev-0.8B 6.5–11.8×) | 1.18–1.24× (Kev-0.8B 1.34–1.37×) | 0.8–4.3 points low |
| Phase 20 part A, DecideBench products × votes | 7.5–9.7× | 0.95–1.80× (by model) | +6 to +17 points |

pgdocket's #18 (its `active_counts`, read on 2026-12-12 while reviewing the progress plan, read-only): 500 Kubernetes
issues, budgets of 50–150 labels, five answers, uniform, uncertainty-guided ("active") and half-and-half designs, the
same kind of difference estimator with a normal interval. Every cell that covered less than 87% of the time had fewer
than seven expected labelled rows where the model's answer was wrong (λ_err below). Uniform sampling failed too
(storage, 50 labels: λ_err 0.5, coverage .41). At similar λ_err the active design covered less (scheduling, 100 labels:
λ_err 5.6, coverage .45; node, uniform, 100 labels: λ_err 5.0, coverage .92): its confident errors get tiny chances and
huge weights.

## 2 What earlier work already does

The rows of `p16_plan.md`, `p17_plan.md`, `p20_plan.md` and `p21_plan.md` still apply; arXiv is checked again from 10
December before the freeze.

| Work | What it does | Relevance |
| --- | --- | --- |
| Kim, "When Plans Change Answers", arXiv 2610.08089 (text, read for phase 20) | Labels drawn in proportion to each decision's contribution to the output (its fan-out in the simplest case), with a PPI estimate; synthetic simulations only. | The weighted draw of task A is Kim's design. The paper credits it and shows it on real joins. |
| Hansen and Hurwitz 1943; Horvitz and Thompson 1952; Särndal, Swensson and Wretman 1992 (model-assisted estimation) | Sampling in proportion to size; inverse-probability estimates; the difference estimator that corrects a model's answers with a sample. | Task A's labels-only weighted draw is the classical design; KevDB's estimate is the model-assisted one. Standard references (pgdocket's `weights.md` cites Hansen and Hurwitz). |
| Zrnic and Candès 2024 (active inference); Li, Zrnic and Candès 2025 (robust mixing) | Label where the model is unsure, with known probabilities; mix in uniform sampling for robustness. | What pgdocket's #18 and KevDB's QC both do. |
| pgdocket #18 (`docs/research/2026-10-frontier-review.md`), #26 (`docs/phase1/weights.md`), #30–#31 (`docs/phase1/rare-answers.md`) | Uncertainty-guided labelling broke coverage for small answers; drawing by weight (sequential Poisson sampling) took 53–94% fewer labels than random; betting below a floor of five labelled rows each way. | The sibling project. Task B explains #18 with KevDB's data; task C prepares the replay of KevDB's joins through #26. |
| Phase 21 (this repository) | An exact count interval where a group has fewer than five labelled rows of either label is valid under every design tried. | Task B reads the failure and the repair on one axis. |

**Conclusion.** The weighted draw is not new and the paper must not present it as KevDB's. What phases 17, 19 and 20
add is evidence on three real joins, and this phase states it against that baseline. Where per-output intervals fail,
as a function of how many labelled rows carry the model's errors, has been seen in pieces by pgdocket and by phases
20–21; whether one quantity accounts for both systems and every design is open.

## 3 Data

Everything is on disk; nothing is downloaded and no model is called.
- Phase 16: 15,388 movie reviews with Jev's cached answers and the critics' verdicts; its frozen cells
  (`out/database/p16`).
- Phase 17: 20,058 arXiv papers and their 2021–2025 citations, Jev's and Kev-0.8B's answers (`out/database/p17`).
- Phase 19: 20,000 Amazon reviews and their helpful votes, Jev's and Kev-0.8B's answers (`out/database/p19`).
- Phase 20 part A: 1,934 DecideBench product reviews and their votes, five models; phases 20 and 21's B1 and B2 cells
  (`out/database/p20`, `out/database/p21`).
- pgdocket's #18, read-only: `~/Projects/Postgres-Jev/results/check-k8s-sig` (500 issues with Jev's answers and the
  labels) and `results/frontier-2026-10/results.json`. Their checksums are recorded at the inventory; nothing there is
  written.

Every input of phases 16–21 is checked against the checksums frozen in its standard before the freeze.

## 4 Queries

- **Task A**, the weighted queries: phase 16's box-office-weighted mean (Q3b) and its joins with simulated heavy-tailed
  reuse (Q4b-1, Q4b-2, Q4b-2t; semi-synthetic, marked so); phase 17's citation-weighted topic shares (5 outputs) and per
  citing year (25); phase 19's vote-weighted share per category (4) and per year (17); phase 20's vote-weighted share
  (A1) and per year (A2). The unweighted controls of each phase are read too.
- **Task B**, every output of every cell of phases 16, 17, 19, 20 and 21 under every design, and pgdocket's 45 cells
  (five answers × three designs × three budgets).
- **Task C**, the joins of phases 17, 19 and 20 part A.

## 5 Designs and estimates

As run in the earlier phases (re-read from their cells): uniform (U), model confidence (C), group key only (G), weight
only (QU: each row's weight in the answer, water-filled, a uniform fifth mixed in, rows the weight alone would put at
certainty labelled for certain) and query-aware (QC: weight times the model's uncertainty). QU is the weighted draw of
task A.

New in this phase:
- **PPS-HT**, the classical weighted draw: chances in proportion to the weight, capped at one (capped rows labelled for
  certain), with no uniform floor; the estimate uses the labels only (Horvitz–Thompson: θ̂ = Σ a_i x_i y_i / π_i, the
  weights a_i known for every row), with phase 16's interval form and the Horvitz–Thompson variance. It draws with the
  same uniform numbers per row and draw as the earlier single-stage designs, so the comparison is paired.
- **No labels**: the model's yes answers counted (and its probabilities summed) over every row; an error, no interval.
- **pgdocket's cells replayed** with phase 16's interval (T) and phase 21's exact count (E), on its own designs and
  budgets (Poisson sampling with its known chances), 2,000 draws per cell. Its own normal interval is read from its
  results file.

## 6 Metrics

**Task A**, per weighted query, cheap model and design:
- labels needed for the weighted draw's (QU's) error at the phase's primary budget (as in its standard: 1,000 labels in
  phases 17 and 19, 200 in phase 20 part A, phase 16's own), as a multiple of QU's labels, from the frozen error curves
  with each phase's interpolation and finite-population rule;
- the coverage line (mean coverage at least 93%, the worst tenth of the outputs at least 90%) at that budget;
- for the answer without labels: its error per output, and the break-even budget, the fewest labels at which a design's
  typical error falls below it.

**Task B**, per output, design and budget, from the frozen cells (π̄_i: row i's mean chance of being labelled over the
cell's draws; a "wrong" row: the human label differs from the model's yes/no answer):
- λ_err = Σ π̄_i over the output's wrong rows (expected labelled rows where the model is wrong);
- λ_half = Σ π̄_i over the fewest wrong rows that carry half of Σ a_i² (1 − π̄_i)/π̄_i over the wrong rows (expected
  labelled rows among those that carry most of the estimate's variance);
- coverage of T (and of E where phase 21 has it), pooled per bin of λ_err and of λ_half (below 0.5, 0.5–1, 1–2, 2–5,
  5–10, 10–20, 20 and more): mean, worst tenth and the number of outputs; per design and pooled. pgdocket's cells are
  placed in the same bins.

**Task C**: per join, the rows (id, group, weight, the model's probability and answer, the label) and, for QU and QC at
the primary budget, every draw's labelled rows with their chances and KevDB's estimate and interval per output. A check:
the exported draws reproduce the frozen cells' coverage and half-widths exactly.

## 7 Lines and expectations (to be frozen in `p22.txt`)

Readings for task A, per query and cheap model:
- **the weight does it**: every design that ignores the weight and meets the coverage line needs at least 1.5× QU's
  labels, or none meets it;
- **uncertainty adds**: QU needs at least 1.1× QC's labels and QC meets the line; **no gain**: 0.9–1.1×; **costs**: below
  0.9×;
- **the model adds to the estimate**: PPS-HT needs at least 1.5× QU's labels, or misses the line where QU meets it;
  **a little**: 1.1–1.5×; **nothing**: at most 1.1×.

Readings for task B:
- **one mechanism**: pooled over designs, T's mean coverage is below .93 in every λ_err bin below 2 and at least .93 in
  every bin from 10 up, in KevDB's outputs; pgdocket's cells fall on the same side of the line in the same bins (read
  descriptively, since they were seen);
- **the design matters beyond λ_err**: within a λ_err bin, C's or QC's mean coverage is at least .03 below U's in at
  least two bins; **λ_half accounts for it** if binned by λ_half that gap is below .03 in every bin.

Expectations (written now, so that they can be wrong):
1. The weight does it on every weighted query of phases 17, 19 and 20 part A, with every cheap model (known from the
   frozen readings; re-read as a check).
2. Uncertainty adds on phase 19 and on phase 20 part A with pplx, flash and Kev-0.8B; no gain on phase 17 (known).
3. The model adds to the estimate where the models are mostly right (phase 19, phase 20 part A: 93–95% right), and adds
   a little or nothing on phase 17, where Jev is wrong on a quarter of the papers.
4. Without labels the answer is worse than every design's from fewer than 100 labels on phases 17 and 20 part A, where
   it is off by 6–21 points; on phase 19 the break-even budget is higher.
5. One mechanism holds: T fails below λ_err 2 and holds from 10, under every design.
6. The design matters beyond λ_err: C and QC cover less than U at the same λ_err, and λ_half accounts for the gap.
7. Phases 16–19's outputs had λ_err of 10 or more under every design at their primary budgets, which is why they never
   showed the failure.
8. E repairs pgdocket's cells: every one of the 45 covers at least .93.

## 8 Steps, time and cost

1. **Literature check** from 10 December (abstracts; any that bears on the weighted draw or on per-group coverage read
   in full before the freeze), about 1 hour.
2. **Inventory without labels**: the checksums of phases 16–21's inputs and cells; pgdocket's two files recorded; the
   list of cells and outputs; π̄ for every design (two-stage G from its draws).
3. **The standard and the code** (about 5 hours): `p22.txt`; `p22_methods.py` (PPS-HT, λ_err, λ_half, the re-reading
   with any reference design), `p22_run.py`, `p22_report.py`, `p22_export.py`, `p22_run.sh`; `tests/test_p22.py`:
   - the re-reading with QC as the reference reproduces phases 17, 19 and 20's frozen multiples exactly;
   - PPS-HT is unbiased on simulated data, and capped rows count exactly;
   - λ_err and λ_half against hand-computed cases;
   - the replay of pgdocket's uniform cells with its normal interval reproduces its coverage within Monte Carlo error.
4. **Rehearsal** on the simulated labels of phases 17, 19 and 20, with a failure drill; then the freeze: checksums
   appended to `p22.txt`.
5. **The run**: replay only, detached, about an hour with 14 processes (to be measured in the rehearsal): the PPS-HT
   cells, pgdocket's 45 cells with T and E, the re-readings and the export (`out/database/p22/export`, not committed).
6. **Writing it up** (about 3 hours): a README section with figures (labels each design needs relative to the weighted
   draw, per join, with PPS-HT and the break-even budget; coverage against λ_err and λ_half for both systems); rows in
   `docs/overview.md` and `protocol/README.md`.

In total about a day of work plus the run. No download, no model call, no spending.

## 9 Rules and risks

**Rules** (as in phases 16–21): the answers people entered are the truth; the earlier phases' designs, estimates, draws
and seeds do not change; the criteria are frozen in `p22.txt` before any new design or reading runs on real labels, and
the rehearsal uses simulated labels; analyses added after seeing results are labelled post hoc; timestamps come from
`date`; the run is detached and no script is edited while it runs. pgdocket's files are only read.

**Seen before** (disclosed in `p22.txt`): every result of phases 16–21; pgdocket's #18 results and the λ_err of its 45
cells (section 1), computed on 2026-12-12; the owner's progress and plan of 11 December and pgdocket's own.

**Risks:**
- **Task A is mostly known.** Its QU and QC readings exist; only PPS-HT, the break-even budget and the rebased multiples
  are new. They are reported as re-readings, not as tests.
- **PPS-HT can fail its own intervals.** Without a floor, light rows get tiny chances and, when drawn, huge weights.
  That is a finding about the classical design, not a fault of the replay.
- **λ_half is a summary of the chances, not of the draws.** For two-stage designs π̄ is estimated from the draws.
- **pgdocket's part is descriptive.** Its cells were seen; only the replay with E is new on its data.
- **The export carries no text.** The Amazon reviews state no license, so the files stay local.

## 10 Decisions for the owner

Decided on 2026-12-12 ("Just follow your own suggestion!"): tasks A, B and C as above; pgdocket's #18 data read-only,
its figure in KevDB's paper only; DecideSQL's planner not replayed; the audit is phase 23.

Open:
1. **Running it.** As phase 21: detached, 14 processes, outside the command sandbox (which refuses a process pool);
   about an hour. Recommended.
2. **Phase 16's semi-synthetic joins (Q4b) in task A.** In, marked semi-synthetic (recommended), or out.
3. **pgdocket's cells replayed with E** (task B), on its data, read-only. In (recommended) or reading its results only.
4. **The start.** On the owner's word.
