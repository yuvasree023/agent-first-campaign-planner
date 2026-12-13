# Live runs: usage and evaluator results (aggregates only)

Revision 31119e7 for every pass below. The three passes are measured live runs on
31119e7. Where this document mentions a later check refusing one of their notes,
that is a regression replay of the recorded rows, not a new live run, and it is
labelled as such where it appears. Model gemini-3.1-flash-lite, free tier only,
max 15 steps, 2 s minimum between calls. No case ids, ad ids or amounts appear here;
the per-row categorical table is `evidence-live-rows-31119e7.csv`.

## Pass 1 (complete, 37 of 37 rows)

| measure | value |
|---|---|
| rows produced | 37 |
| chosen by the model | 21 |
| chosen by the rules (fallback) | 16 |
| allocations different from the rules' plan | 0 |
| evaluator verdicts | 37 PASS, 0 REVIEW |
| model calls | 163 |
| prompt tokens | 550,165 |
| completion tokens | 16,250 |
| model time | 675.3 s |

Fallback causes in this pass: 8 "plan rejected twice", 7 "no plan proposed by the
agent", 1 "forced finish after step limit". Every fallback kept the rules'
allocation, so a fallback cost the model's wording, not the money.

For comparison, the earlier revision on the same 37 requests: 276 model calls,
1,050,562 prompt tokens, 26,118 completion tokens, 1,193.7 s, 8 fallbacks and 3
allocations that differed from the rules.

## Pass 3 (complete, 37 of 37 rows)

| measure | value |
|---|---|
| rows produced | 37 |
| chosen by the model | 21 |
| chosen by the rules (fallback) | 16 |
| allocations different from the rules' plan | 0 |
| evaluator verdicts | 36 PASS, 1 REVIEW |

The one REVIEW was the note, not the money: the model's sentence named an ad the
row does not fund and never quoted the protected limit. The allocation was the
rules' plan. That gap is now closed: the pre-write check runs the evaluator's own
rationale rules on the prospective row, and replaying both completed passes
through it refuses exactly that one note and none of the other 73.

## Pass 2 (partial, 17 of 37 rows)

Stopped by the free daily request cap: the project returned HTTP 429 "quota
exhausted" on the 18th case, and the pass was not retried. Of the 17 rows: the
evaluator passes 17 of 17 and no allocation differs from the rules' plan. This is
a partial run and is reported as such; it is not pooled with pass 1.

## Two complete passes, compared case by case

| measure | value |
|---|---|
| cases present in both passes | 37 |
| same origin in both passes | 25 |
| fell back to the rules in both | 10 |
| model-chosen in both | 15 |
| origin changed between passes | 12 |

Ten cases are refused by the one-cited-change rule every time, which points at those
cases rather than at general instability. Twelve flip between the two outcomes, so
the fallback rate itself is not stable: 16 of 37 in each pass is a coincidence of
totals, not a fixed rate.

## What these numbers do and do not show

- The delivered plan matched the rules' plan in every row of every completed pass,
  and the evaluator passed every row. The checks work.
- They do not show the model adding value on allocation. When the rules already
  match every worked sample, the samples can only show ties or losses.
- A fallback rate of 16 of 37 in one pass is the price of the stricter check: the
  model may now change the rules' plan only by one cited edit, and it usually
  cannot justify one.
