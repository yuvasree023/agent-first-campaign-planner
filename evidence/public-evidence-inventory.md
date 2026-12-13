# Public evidence inventory (candidate, not pushed)

Revision 31119e7. Nothing here has been pushed. Three buckets: what can go public
after a final read, what stays private, and what is synthetic.

## A. Publishable after a final read (sanitized real evidence)

| artifact | what it says | risk |
|---|---|---|
| README test-count paragraphs | 77 tests with dataset/ (76 pass, 1 skip); 21 run and 56 skip in a plain clone, with the reason | none: no case ids, no amounts |
| `code/tests/fixtures.py`, `code/tests/test_public_fixture.py` | the rules checked on a hand-written dataset | none: every number invented here, none taken from the client data |
| `code/tests/support.py` | per-test skip when dataset/ is absent | none |
| `code/hr_orch/*.py`, `code/evaluation/*.py` | the rules, the evaluator, the agent loop | none, already public in an earlier revision |
| aggregate live results, phrased as counts | e.g. "37 of 37 rows pass the evaluator; 21 chosen by the model, 16 by the rules; 0 allocations differ from the rules" | low: counts only, no case ids, no money |

## B. Private originals (must not be published)

| artifact | why |
|---|---|
| `dataset/` (26 MB, CSVs + sqlite) | the challenge data, not ours to publish |
| `output.csv`, `samples_out.csv` | generated from the challenge data; contains case ids and client amounts |
| `agent_live_*.csv`, `agent_samples_live_*.csv`, `.usage.jsonl`, `.provenance.jsonl` | per-case rows: case ids, ad ids, dollar amounts, prompt/completion counts |
| `agent_first_traces/`, `agent_traces/` | per-case reasoning and tool observations over real rows |
| `AGENTS.md`, `SUBMISSION.md`, `problem_statement.md`, `agent_trace_instructions.md` | challenge-provided instructions |
| `code/evaluation/evaluation.md`, `usage_report.md` | per-case verdict tables with ids and amounts |

## C. Synthetic examples (safe to publish, built here)

- `code/tests/fixtures.py`, with every figure invented for the test: five ads, three
  placements (one ineligible), deliveries,
  outcome and secondary reports, and ad-limit rows that state a $12 and an $8
  contribution term, plus a $500 cap that only takes effect after the cutoff.
- The 19 fixture tests, on numbers invented here: the projection from the term
  ($12 x 25 - $100 = $200), the
  historical figure kept apart ($80), a negative projection never funded (-$20), a
  limit that is not yet effective ignored, an ineligible placement excluded, the
  budget never overspent, the evaluator flagging a dropped term, baseline-first
  accepting the rules' plan, refusing two changed rows, refusing a citation that
  was never read, refusing a read citation for a worse booking, and refusing a note
  that miscounts what remains.

## D. What cannot be published at all

- Any row-level live result: the case ids, ad ids, placements and dollar amounts are
  the client's data.
- The dataset and anything derived from it at row level, including the evaluator's
  per-case verdict tables.
- The traces, which quote the client's request text and report contents.
- The challenge's own instruction files.

## E. What the public set can honestly claim

- The rules and their checks are covered by 77 tests, 76 passing with the data and 21
  running in a plain clone without it.
- In one completed pass over the 37 sample requests, the plan the agent delivered is
  identical to the rules' plan in 37 of 37 rows and passes the evaluator in 37 of 37.
  That is one pass, not an average of three: the second pass was stopped by the free
  daily cap at 17 of 37, and the third was still running when this was written.
- In that pass the model wrote the note in 21 of 37 and the rules' template in 16; the
  money is the same either way.
- Nothing has been submitted anywhere, and the live runs used free-tier keys only.
