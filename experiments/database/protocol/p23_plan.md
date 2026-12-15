# Phase 23 plan: are the movie-review "errors" the model's or the label's?

Drafted 2026-12-14. Status: design approved by the owner on 2026-12-12 (a blind audit of 250 disagreements and 50
agreements) and started on the owner's word on 2026-12-14. The criteria are frozen in `p23.txt` before any audit label
is collected; `p23.txt` prevails on criteria.

## 1 Question

Phases 16–22 treat the critics' score (Rotten Tomatoes' positive or negative sentiment) as the truth for phase 16's
15,388 movie reviews, and count every disagreement with Jev's answer as Jev's error: 1,362 reviews (8.9%). The owner's
progress plan (check 4) asks whether those are model errors or label errors. A review's text is a short quote (median
146 characters); the score belongs to the critic's whole review. Where the quote alone reads the way Jev answered, the
"error" is a mismatch between the label and the text Jev saw, not a misreading. The audit measures how often.

## 2 What earlier work already does

- Koomullil (arXiv 2611.13215, November 2026): three people reading the same texts under one codebook disagree, and
  independent readers move an estimated total by 2.7× its sampling interval (v2 of 22 November; v1, read first, said
  2.2×).
- pgdocket #56 (the sibling project): guarantees with imperfect labels, a free proxy and a few careful labels.
- Design-based supervised learning with noisy human labels (arXiv 2607.15455): a second design-based correction when
  the human labels themselves are audited.
None audits the labels of these reviews; phases 9 and 16 noted only that the truth is the critic's overall verdict.

## 3 Sample

From the 1,362 disagreements (Jev's yes/no answer, p ≥ .5, differs from the label):
- all 119 where Jev was confident (p ≥ .9 or p ≤ .1);
- 131 of the other 1,243, drawn at random;
- and 50 of the 14,026 agreements, drawn at random, as controls.
300 reviews, shuffled. Each is shown as its text only: no movie, critic, publication, label or answer.

## 4 Procedure

The owner reads each review and answers the question Jev was asked ("Is the movie review positive?"): positive,
negative, or can't tell from the text. A local page shows one review at a time, keeps the answers in the browser, and
exports them as a CSV. The key (which reviews are disagreements, the labels and Jev's answers) is kept apart and not
opened until the analysis. About 1.5–2 hours.

## 5 Readings

For each disagreement the reading sides with the label (Jev erred), with Jev (the text supports Jev's answer), or can't
tell. Population shares combine the confident stratum (all of it read) with the other stratum (a sample), with a 95%
interval from the sample. The controls give how often the reader departs from the label where Jev agrees. Readings:
whether the text supports Jev on a material share of the disagreements; whether more often where Jev was confident;
whether the audit stands out from the reader's own departures on agreements; Jev's agreement with the reader.

## 6 Steps, time and cost

1. The standard (`p23.txt`), the sampling and page script (`p23_sample.py`), the analysis (`p23_report.py`) and
   tests; a rehearsal on simulated readings; the freeze, with the sample's checksums.
2. The owner's reading (1.5–2 hours).
3. The analysis (minutes) and a short write-up.
No model call, no download, $0. The texts stay local: the source data state no license.

## 7 Risks

- One reader: the owner. The controls measure how often the reader departs from the label, not whether the reader is
  right; a second reader would be a separate phase.
- The reader knows the project. Blinding hides which reviews are disagreements, but a reader may guess from how
  ambiguous a text is.
- A quote is not the whole review: "the text supports Jev" says the quote misleads, not that the critic's score is
  wrong.
