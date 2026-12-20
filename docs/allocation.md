# Reliable aggregates from a few human labels: `kevdb.allocation`

A cheap model can answer every row of a large table, but its answers are biased: on movie reviews Jev is right 91% of
the time, yet the share of positive reviews it implies is 5.9 points too low, and per movie a quarter of the shares are
off by more than 10 points. `kevdb.allocation` turns the cheap answers plus a few human labels into estimates that are
unbiased against the human labels, with 95% intervals. It also chooses which rows get a label, from the query: the
rows its answer depends on most.

## Use

```python
import duckdb
from kevdb import allocation, open_backend, register

con = duckdb.connect()
register(con, "kev", open_backend("kev-4b"))          # any backend works; this one runs locally
con.execute("""CREATE TABLE scored AS
               SELECT id, movie, review, kev_noul(json_object('review', review), 'Is the movie review in `review` positive?') AS p
               FROM reviews""")

plan = allocation.plan(con, "scored", key="id", p="p", group="movie", budget=2000)
plan.rows()                       # the rows a person should label: key, p, inclusion_probability
labels = {...}                    # key -> 0 or 1, for every row in plan.rows()
plan.estimate(labels)             # per movie: estimate, low, high, labelled, rows, interval
```

Each output is a share, `sum(weight × label) / sum(weight)` over the rows of its group:

| Argument | What it says about the query |
| --- | --- |
| `group` | the GROUP BY column; a list column when a row counts in several groups (a review counted in every genre of its movie, through a join) |
| `weight` | a non-negative weight per row: a measure (box office), or how many output rows a join makes of the row |
| `h` | the 95% half-width each output should reach, as one number or per group; equal for all outputs by default |
| `budget` | the expected number of labels |

`key`, `p`, `group` and `weight` are SQL expressions on the table, so `p` can be the model call itself. Leave rows that
are not part of the query out of the table: a row of weight 0 still takes a share of the uniform part of the budget.
[experiments/database/p16_demo.py](../experiments/database/p16_demo.py) runs all three kinds (per movie, per genre
through a join, weighted by box office) on Jev's cached answers.

## What it guarantees

- **No bias from the model, as long as the labels are the truth.** The labels correct the model's answers on every row,
  each weighted by its inclusion probability, so a biased or miscalibrated model costs precision, never validity.
- **Every chosen row must be labelled, and no other label may be added.** A missing label, or labels chosen by hand,
  breaks the guarantee; `estimate` refuses a missing one.
- **95% intervals from the labels themselves**, with Student's t on the number of labels behind each output, except where
  a group's label is rare (next point). With the t interval, an output with too few labels gets [0, 1], and a point only
  when every row of it was labelled.
- **An exact interval where a label is rare.** Where fewer than five labelled rows of an unweighted group carry its rarer
  label, the t interval can miss far more often than 5%: in [phase 21](../experiments/database/README.md#phase-21-can-the-per-group-intervals-be-made-valid-for-rare-labels),
  on phase 20's DecideBench draws under the design described below, it covered the worst tenth of such groups as little
  as 54% of the time. There `estimate` gives the exact interval for that label's count instead (when the group's rows had
  unequal chances of a label, it assumes the worst about which unlabelled rows carry it), and the `interval` column says
  `exact` instead of `t`. In phase 21 this covered such groups at least 98.3% of the time in the worst tenth. It is wider
  on those groups, where the t interval was too narrow; on well-sampled groups it was within 2% of the t interval's width
  at the largest budgets but 17–44% wider at three others.
- **A variance floor on weighted shares.** A weighted share has no exact interval, and phase 21 found the t interval
  under-covers there too: on DecideBench's vote-weighted shares per review year it missed the coverage line with four of
  five models at 200 labels. On every output whose rows carry unequal weights `estimate` raises the variance to at least
  what it would be if each row's label were a coin with the model's corrected probability (phase 21's rule F), and the
  `interval` column says `floor`. It is never narrower than the t interval. In phase 21 it repaired those per-year
  shares at 1.3–1.8× the t interval's width, and cost 1.1–2.6× on the vote-weighted shares where the t interval already
  held. It is not a guarantee: the floor leans on the model, so where the model rates a rare label's rows like the
  others it helps but can still fall short (in a test case of 300 weighted rows with 5 positives at 60 labels, 87.5% of
  1,000 draws against the t interval's 76.1%). Set `allocation.FLOOR = False` for the t interval.
- **A second model's answers are not labels.** In phase 16, intervals for the share of positive reviews built that way
  covered the second model's own share 94–95% of the time and the human truth 0–0.1%: when Jev is wrong, other models
  are wrong 64–85% of the time.

## How it picks rows, and what that saves

A row's chance of being labelled is proportional to its influence on the outputs (its weight over its group's total,
summed over the groups it counts in) times the model's uncertainty `sqrt(p(1 - p))`. A row whose chance would reach one
this way is labelled for certain, and a fifth of the rest of the budget is spread uniformly over the other rows, so that
no row's chance is negligible where the model is confidently wrong. Small groups are therefore labelled far more densely
than large ones, and rows a join repeats many times are labelled more often, the heaviest for certain.

The labels other designs need for the same error as this one, whose 95% intervals covered the truth as required on every
query. Movie reviews and restaurant sentences: [phase 16](../experiments/database/README.md#phase-16-can-the-query-decide-which-rows-get-the-expensive-answer)'s
data and draws, re-measured with this rule after [phase 17](../experiments/database/README.md#phase-17-should-the-records-a-join-reuses-most-get-the-labels-and-when-can-labelling-stop)
([p17_posthoc.py](../experiments/database/p17_posthoc.py), post hoc); arXiv papers: phase 17, and Amazon reviews:
[phase 19](../experiments/database/README.md#phase-19-does-labelling-by-reuse-pay-off-on-a-second-real-join), whose design is this one.
A design never needs more labels than there are rows; phase 16's frozen rule, which extrapolated past the table's size,
gave larger multiples.

| Query | Uniform sampling | The model's confidence alone |
| --- | --- | --- |
| Share per movie (172 groups of 4–503 reviews) | 5.9× | 5.5× |
| Share per genre, through a join | 5.1× | 4.6× |
| Box-office-weighted mean of the movie shares | 9.7× | 7.9× |
| A join repeating reviews with a heavy-tailed count (simulated repetitions) | 2.1–18× | 1.7–17× |
| Citation-weighted topic shares of 17,797 cited arXiv papers (a real join) | 11.7× | 10.1× |
| Vote-weighted share of 4–5 star reviews per category, 20,000 Amazon reviews (a real join) | misses the line\* | misses the line\* |
| The overall share of positive reviews | 1.2× | 1.0× |
| 21 restaurant predicates over the same sentences, many rare | 1.0× | 1.0× |

\* At 1,000 labels their 95% intervals fall short of the coverage line, so the labels they would need are not given: per
category they cover the truth 92% and 91% of the time (worst tenth 89% and 87%), per review year 86% (worst tenth 69%
and 70%).

Labelling the capped rows for certain also lowers the error: with the uniform fifth on every row, as before phase 17,
the design needs 1.06–1.53× these labels where rows are capped (1.53× per movie), and nothing changes where none is.
Spending 30% of the budget first on a human pilot to find the model's errors did not help: this design needs
0.79–1.10× the labels of phase 16's pilot design, so there is no pilot stage.

## Limits

- Shares only. A count is a share times the group's known number of rows.
- Small groups need most of their rows labelled to get a narrow interval; with a few hundred labels and many tiny groups,
  many intervals stay wide.
- Heavy weights or heavy reuse need more labels before the intervals hold: in phase 16, 162 labels were not enough for
  the heavy-tailed join on 5,001 rows.
- The labels must come from the person or process that defines the truth; labels from a model inherit its errors.
