# Pre-registered criteria

These files are the original records of the experiments: for each phase, the primary analysis, success criteria and
stopping rules written before the run, followed by notes on deviations appended afterwards.

| File | Content |
| --- | --- |
| `p0.txt` | rule for choosing the upper-tier LLM |
| `p3.txt` | primary analysis of semantic aggregation |
| `p4.txt` | selectivity, the restaurant pre-check, the packing comparison, ordering with Jev only |
| `p5.txt` | follow-up with a stronger upper-tier model |
| `p6.txt` | can open, Jev-compatible models replace Jev as the default backend? (from 2026-10-09) |
| `p6_plan.md` | phase 6 execution plan: steps, acceptance checks, rules for mishaps. `p6.txt` prevails on criteria |
| `p7.txt` | does a local decision model inside DuckDB offer anything a cloud API cannot? (from 2026-10-11) |
| `p7_plan.md` | phase 7 execution plan. `p7.txt` prevails on criteria |
| `p8.txt` | semantic joins: a left record's candidates pair by pair or in one request? (2026-10-13) |
| `p9.txt` | does phase 8's packed form carry over to joins other than record matching? (2026-10-13) |
| `p10.txt` | does fine-tuning Kev on public record-matching data reach Jev's zero-shot level on unseen matching data? (written 2026-10-13, frozen 2026-10-15, run 2026-10-16 to 2026-10-20; the execution record and every deviation are appended at its end) |
| `p10_plan.md` | phase 10 execution plan. `p10.txt` prevails on criteria |
| `p11.txt` | why did fine-tuning not improve Kev-4B on dblp-acm in phase 10? Three arms, each adding one ingredient (written and frozen 2026-10-20, run 2026-10-20 to 2026-10-21; the execution record is appended at its end) |
| `p12.txt` | with how many of their own labels does Kev-4B reach Jev's zero-shot level on a matching dataset it has not seen? (written 2026-10-20, frozen and run 2026-10-21 to 2026-10-22; the execution record is appended at its end) |
| `p13.txt` | are phase 10's close verdicts stable when only the training seed changes? (arms chosen by a rule on 2026-10-20, frozen and run 2026-10-22 to 2026-10-23; the execution record is appended at its end) |
| `p14.txt` | is Kev-0.8B's drop on movie reviews in phase 10 a property of seed 1 or of training without padding? (written, frozen and run 2026-10-23; a false start before the rehearsal and the execution record are appended at its end) |
| `p16.txt` | can the query decide which rows get the expensive answer? (written and frozen 2026-10-31 before any design was run on real labels, then run; one deviation and the execution record are appended at its end) |
| `p16_plan.md` | phase 16 plan, with the check of earlier work in the papers' own text. `p16.txt` prevails on criteria |
| `p17.txt` | on a real join, should the records it reuses most get the labels, and does labelling until the requirement is met save labels? (written 2026-11-01 before any model answer was collected, frozen before any design was run on real labels, then run; the freeze block and the execution record are appended at its end) |
| `p17_plan.md` | phase 17 plan, with the check of earlier work. `p17.txt` prevails on criteria |
| `p18.txt` | can betting confidence sequences let the model's probabilities save labels when labelling until a requirement is met, and how much of phases 16–17 is Monte Carlo noise? (written and frozen 2026-11-13 before the betting designs were run on real labels, then run; the post-hoc Monte Carlo part is disclosed in it; the freeze block and the execution record are appended at its end) |
| `p19.txt` | does labelling the records a join reuses most pay off on a second real join, Amazon reviews and their helpful votes? (written 2026-11-13 before any model answer was collected, frozen before any design was run on real labels, then run; the freeze block and the execution record are appended at its end) |
| `p20.txt` | an outside benchmark: on IBM's DecideBench, a third real join with three other decision models, design-based intervals against DecideSQL's model-based answers on the benchmark's own aggregates, and LLM labels in place of people's (written 2026-12-11 before any model answer was collected, frozen before any design was run on real labels, then run; the deviations from the plan, the freeze block and the execution record are in it) |
| `p20_plan.md` | phase 20 plan, with the check of earlier work (Kim 2026, the two IBM papers and later work). `p20.txt` prevails on criteria |
| `p21.txt` | can the per-group intervals be made valid for rare labels without being wider elsewhere, also under unequal chances of labelling? (written 2026-12-12 before any rule but phase 16's was computed on real labels, frozen before the run, then run; the deviations from the plan, the freeze block and the execution record are in it) |
| `p21_plan.md` | phase 21 plan, with the check of earlier work (Korn and Graubard, Franco et al., Fay and Feuer, Shekhar et al.) and which rules can be exact under unequal inclusion probabilities. `p21.txt` prevails on criteria |
| `p22.txt` | the weighted draw as the baseline, and where per-group intervals break, with pgdocket's #18 replayed (written 2026-12-14 before any phase 22 design or reading was run on real labels, frozen before the run, then run; the deviations from the plan, the freeze block and the execution record are in it) |
| `p22_plan.md` | phase 22 plan: three of the checks in the owner's progress plan of 11 December (the weighted draw as baseline, the coverage contradiction with pgdocket, the export for pgdocket). `p22.txt` prevails on criteria |
| `p23.txt` | are phase 16's disagreements between Jev and the critics' scores the model's errors or the label's? A blind reading of 300 reviews (written and frozen 2026-12-14 before any review was read, read by the owner, analysed 2026-12-15; the freeze block and the execution record are in it) |
| `p23_plan.md` | phase 23 plan: the sample, the blinding and the readings. `p23.txt` prevails on criteria |
| `p24.txt` | do the numbers of phases 17–22 rest on a few reviews, a lenient coverage line or simulation noise? Kish's effective number of rows, the helpful-vote joins without their most-voted reviews, a strict line (mean 94%, 10th percentile 92%), Monte Carlo errors of the headline numbers, and a second reader for 100 of phase 23's reviews (written 2026-12-16 before any phase 24 reading was run on real labels, frozen 2026-12-17 before the run, then run; the second reading is pending; the deviations from the plan, the freeze block and the execution record are in it) |
| `p24_plan.md` | phase 24 plan: the four checks of the owner's evaluation of 15 December and the second reader. `p24.txt` prevails on criteria |

## Paths and checksums

Each protocol records the paths and SHA-256 checksums of the scripts at the time it was written. Those records are
historical and are not updated:

- `p0.txt`–`p5.txt` refer to scripts under `exp/…`, the folder used before the experiments moved to `database/`.
- `p6.txt`–`p10.txt` refer to `database/…` and `src/jevsql/…`.
- `p11.txt` and later were written after the move and refer to the current paths; their checksums are those of the
  files in this repository at the time they were frozen.
- For the public release the experiments moved again (`database/` → `experiments/database/`, `src/jevdata/` and
  `src/jevsql/` → `src/kevdb/`, `database/open_models.sh` → `scripts/open_models.sh`), and every script's comments,
  docstrings and printed messages were translated into English. No code, question, prompt or threshold changed, but the
  current files no longer match any recorded checksum. The original files are preserved outside the repository.

## Edits made for the public release

The protocols are otherwise unchanged. The only edits:

- `p5.txt`: the upper-tier model's name is shortened to "Opus 5.5".
- `p7.txt`: two references to the README section of phase 7 now use its English title.
- `p6_plan.md`, `p7_plan.md` and `p10_plan.md` were written in Chinese and are English translations of the originals.
