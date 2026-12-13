# Three live runs on synthetic edge cases

A small live check of the shapes the worked samples do not cover. The dataset is
`code/demo_dataset.py`, so every figure here is invented; nothing from the
supplied data is involved. Model gemini-3.1-flash-lite on a free-tier project,
one case per run, same revision for all three.

| case | who chose the plan | correct source | exact values | hold decision |
|---|---|---|---|---|
| conflicting terms (a $30 term not effective until April) | model | yes: the $12 term from the row effective at the cutoff | yes: $60 and $40, net $200 | not applicable |
| superseded cap (a newer $25 cap) | model | yes: the $25 cap binds | yes: $25 booked, and the term survives the cap revision | not applicable |
| no eligible placement | rules (the model proposed nothing) | yes | yes: nothing funded, $100 unallocated | yes: the row says it commits nothing |

## What the runs found

The superseded-cap run exposed a real defect: when a later row revises the cap and
does not restate the contribution, the term was being lost, so the booking's net
value fell back to the historical figure instead of the projection. The rule now
carries the term forward from the most recent row that states one. Measured: on the
500-row supplied set the change moves nothing (the delivered CSV is byte-identical
before and after), and the edge case now reports the projection with the new cap
still binding.

## Caveat

Three cases, one run each, on invented data. This shows the rules behave on these
shapes; it is not a benchmark, and it says nothing about the supplied data beyond
the 500-row check above.
