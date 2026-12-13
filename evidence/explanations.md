# Do the model's explanations add anything?

A measured comparison, on the two completed live passes over the 37 sample
requests. Counts only; no case ids and no amounts.

## What was compared

Forty-two rows across the two passes had a plan the model chose. For each, the
sentence that shipped was compared with the sentence the Python template would
write for the same allocation, using the evaluator's own rationale rules.

## Results

| measure | model-chosen rows | template |
|---|---|---|
| rows | 42 | 42 |
| sentences with a factual problem | 1 | 0 |
| sentence identical to the template | 41 | 41 |
| mean words | 68.0 | 69.1 |
| mentions a pending report | 23 | 23 |
| names an ad the template does not | 1 | 0 |

## What this means

The model's own wording survives on one row out of 42. On the other 41 the
shipped sentence is the template's, because the note failed the fact check and the
row fell back to the checked wording while keeping the plan the model chose. So
`plan_source=agent` in the run records who chose the plan, not who wrote the
sentence, and the two are not the same thing.

The one row where the model's sentence did survive was also the only row with a
factual error: it named an ad the row does not fund and left out the protected
limit. The pre-write check now refuses exactly that, so on the current code that
sentence would be replaced by the template too.

Conclusion: on this evidence the model adds no measurable value to the written
explanation, and the checked template should stay the default. The model's useful
role is what it already does: reading the request's terms and choosing which
evidence to inspect.
