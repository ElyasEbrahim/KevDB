# Phase 17 plan: real join reuse, and labelling until the requirement is met

Drafted 2026-11-01. Status: approved by the owner on 2026-11-01 ("Approved, go ahead with all three!"); the criteria are
in `p17.txt`, frozen at 12:15:39Z before any design was run on real labels. `p17.txt` prevails on criteria; where it
differs from this plan (the population, the citation table, the mixture, the budgets, part B's designs), it says so.

## 1 Question

Phase 16 found that choosing rows by the query pays off beyond the GROUP BY key only when a join repeats rows many times
(1.7–21× fewer labels; 1.7–13× once the finite population is counted, see `p16.txt`), and that result rests on
simulated repetitions. It also left the threshold case at a 1.23× gain
with fixed budgets.

- **A (main): real join reuse.** A model labels entities (papers, products, questions) and the query aggregates a fact
  table that refers to them (citations, sales, votes), so each entity's label is counted as many times as it has fact
  rows, with a heavy-tailed count. Does labelling entities in proportion to their fact rows give reliable answers with
  fewer labels on real data? And are the model's errors related to how often an entity is reused (popular entities may
  be easier or harder), which would make the bias grow exactly where the answer is most sensitive?
- **B (secondary): label until the requirement is met.** The user states a requirement per output (a 95% half-width, or
  a HAVING decision); the engine labels in rounds and stops on each output as soon as it is met, with intervals that stay
  valid however long it keeps labelling. How many labels does that save over phase 16's fixed budgets?

Out of scope: pooling information across many small groups (section 2); a second model as the reference (phase 16:
unreliable against human labels); any change to a model server.

## 2 What earlier work already does

Checked on 2026-11-01. "Text" = read in the paper; "abstract" = abstract or summary only, to be read before the freeze.

| Work | What it does | Relevance |
| --- | --- | --- |
| PAS (Li, Ignatiadis, ICML 2025; text) | PPI estimates of many means shrunk towards the model's predictions; shrinkage tuned for overall MSE; point estimates | pooling across groups exists, for point estimates |
| Multi-task PPI (Emmenegger, Stahler, Podimata, MIT, arXiv 2605.29249; text) | valid per-task PPI across many tasks; shares a nonlinear recalibration, not the correction, because pooling corrections is biased when the model's bias differs between tasks | phase 16's group-bias point, with a valid way to share |
| Small area learning (Reluga et al., arXiv 2610.15953; text) | small-area estimation with flexible learners; partial correction lowers error, full correction stays valid under misspecification; shrinkage can give over-optimistic intervals | the pooling trade-off is mapped |
| Robust EB intervals (Armstrong, Kolesár, Plagborg-Møller, Econometrica 2022; abstract) | shrinkage intervals with at least 95% coverage on average across groups, whatever the distribution of the means | honest pooling, average not per-group coverage |
| Anytime-valid PPI (Kilian, Cortinovis, Caron, NeurIPS 2025; text) | prediction-powered confidence sequences, valid uniformly over time (asymptotically) | stopping rules for one mean |
| CELEUS (Zhou et al., arXiv 2606.20820; abstract) | samples until a target interval width, surrogate answers for the rest, anytime-valid; 54–62% fewer samples | requirement-driven stopping for one score |
| Active sequential PPI (Sfyraki, Wang, ICLR 2026; text) | the narrowest intervals come when sampling is nearly uniform; the uncertainty term adds little | matches phase 16: the pilot did not beat confidence |
| Prediction-powered e-values (Csillag et al., ICML 2025; abstract); efficient sequential LLM evaluation (Hsu, Shekhar, arXiv 2607.17409; abstract) | anytime-valid inference with predictions; one quantity each | — |
| Thresholding bandits (Locatelli, Gutzeit, Carpentier, ICML 2016; abstract) | which arms lie above a threshold with the fewest samples; no predictions | the HAVING case without a model |
| Confidence sequences without replacement (Waudby-Smith, Ramdas, NeurIPS 2020; JRSS-B 2024; abstract) | exact time-uniform intervals for a finite population sampled without replacement | the tool for B on a finite table |
| Evergreen (Lee et al., arXiv 2604.26180; text, phase 16) | early stopping of HAVING-like comparisons on semantic aggregates, relative to the LLM's own labels | stopping, but not against human labels |
| Phase 16's check (BaS, InferF, OPAL, ABae-GroupBy) | none weights a record's labelling budget by the rows a join makes of it | A is still open |

**Conclusion.** Pooling across groups (the second idea of the proposal after phase 16) is now well covered, so this phase
does not repeat it. Stopping rules exist for one quantity, and for comparisons relative to the model's own labels, but
not per output across a GROUP BY or HAVING with human labels: B is a modest, engine-level combination. A, real join reuse,
is the part of the original guidance ("a record reused across multiple joins") that remains untested on real data.

## 3 Data

**A: new data, to be fetched after the owner's OK** (recommended source; one alternative):

- **arXiv + OpenAlex (recommended).** Computer-science papers of one year (for example 2020), a fixed hash sample of about
  20,000. From the arXiv API: title, abstract and the primary category the authors chose (the human label). From
  OpenAlex: citations received per year, 2021–2025 (the fact table's row counts per paper; heavy-tailed). Both APIs are
  open and need no key; metadata is CC0. About 30 MB. Step 1 checks on 100 papers that every arXiv DOI resolves in
  OpenAlex with yearly counts, before anything else is fetched.
- Alternative: one Stack Exchange site's public dump (questions with their tags as the human label, and the votes table
  as the fact table). Larger, and newer dumps need a login.

Five yes/no questions per abstract, asked in one request (phase 4: packing leaves Jev's answers unchanged), each with the
authors' primary category as its truth: computer vision (cs.CV), natural language (cs.CL), machine learning (cs.LG),
robotics (cs.RO), security (cs.CR). Cheap model: Jev, official API, about 20,000 requests, roughly $0.3–1. Kev-0.8B,
local and free, as a second cheap model.

**B: existing data**, all replayed: phase 16's movie reviews (per-movie shares and the 60% line; 1,492 publications) and
A's citation shares.

## 4 Queries

| Query | What | Reuse |
| --- | --- | --- |
| A1 | share of 2021–2025 citations that go to papers about topic t (5 outputs) | each paper counts once per citation |
| A2 | the same per citing year (5 years × 5 topics); a paper counts in every year it was cited | overlapping groups, weights from the fact table |
| A3 | share of papers about topic t, no citations (control) | none |
| B1 | per movie: share within ±10 points for every movie | — |
| B2 | per movie: fresh or not at 60% (±5-point band) | — |
| B3 | per publication: within ±10 points | — |
| B4 | A2 with a ±2-point requirement per output | as A2 |

## 5 Designs

A uses phase 16's designs and estimator unchanged (`kevdb.allocation` implements QC): uniform; confidence; group key only
(citing year, or none); fan-out only (inclusion ∝ the paper's citation count); fan-out × confidence (the query-aware
design). Equal budgets, 2,000 draws, the same coverage line and labels-needed reading as phase 16.

B adds a sequential design. Within each output, rows are labelled in a random order without replacement; labels come in
rounds; each round goes to the outputs not yet settled, in proportion to their remaining need (interval width over the
requirement, or closeness to the line). Intervals are confidence sequences for sampling without replacement, valid at any
stopping time; an output stops when its interval meets the requirement, or lies entirely on one side of the band. Compared
with phase 16's best fixed design at the budget it needs to meet the same requirement.

## 6 Metrics

A: labels needed for the same error; coverage (mean and worst tenth of the outputs); the model's error rate against the
paper's citation count (by quantile of citations), and the share of the answer's error carried by the 1% most-cited
papers. B: total labels until every output is settled; coverage at stopping; wrong decisions outside the band.

## 7 Lines and expectations (to be frozen in `p17.txt`)

- A: fan-out-proportional labelling pays off if it meets the coverage line and the best design without the fan-out needs
  at least 1.5× its labels on A1 and A2. Expectation: it pays off on A1 and A2 (citation counts are heavy-tailed) and not
  on A3; the model's errors differ by citation quantile.
- B: requirement-driven labelling pays off if it needs at most 1/1.5 of the labels of the best fixed design meeting the
  same requirement, with coverage at the line. Expectation: it pays off on the decision query B2 (most movies are far from
  60%), not on the precision queries B1 and B3, where anytime-valid intervals are wider than fixed-budget ones.

## 8 Steps, time and cost

1. Fetch A's data (about 1 hour; a 100-paper check first). No cost.
2. Jev's answers on A (minutes; roughly $0.3–1); Kev-0.8B's (1–2 hours, free).
3. `p17.txt`, scripts and offline tests, a rehearsal on simulated labels, the freeze (3–4 hours).
4. The run (replay; minutes).
5. README section with figures (about 2 hours).

## 9 Rules and risks

As phase 16: human labels are the truth; criteria frozen before any design runs on real labels; post-hoc analyses
labelled; timestamps from `date`. Risks: the authors' primary category is a human choice among overlapping fields, so the
model will disagree with it more than with a crisp label (this lowers accuracy, not validity); OpenAlex may split citations
between an arXiv record and its published version (step 1 checks this and falls back to Semantic Scholar's merged
counts); one year of one field.

## 10 Decisions for the owner

1. The direction: A as the main question, B as secondary, pooling dropped (section 2).
2. Data: fetch about 20,000 arXiv abstracts and their OpenAlex citation counts (about 30 MB, open APIs).
3. Spending: Jev's answers on the new data, roughly $0.3–1 on the official API (Kev-0.8B runs free alongside).
