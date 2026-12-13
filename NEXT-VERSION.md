# Next version: what changed, what is verified, what is not done

This directory is an experimental copy. The delivered submission ZIP and CSV, and both
public branches, are unchanged by anything here. Nothing in this copy has been uploaded
or submitted; the challenge upload is a separate step only the account holder can take,
and whether it happened is not recorded here.

Model: no live vision call was made in this copy. Today's Gemini free quota was already
exhausted when this work started, and no paid call was made. Every check below is offline
and reproducible.

## 1. Creatives are read once, per file, and traced

`code/hr_orch/vision.py`

- the cache is keyed on the file's sha256, not the ad id, so two ads that share a file
  share one description and one read, and a re-encoded file cannot keep a stale one;
- every stored description carries `media_path`, `sha256` and `byte_size`, and
  `verify_entry` re-hashes the file, so a description always traces to real bytes;
- sampling covers the opening three seconds (0, 1, 2, 3 s), the timestamps the data
  records (`video_segment_metrics.segment_start_ms`), and 50/90% for spread. The old
  spread of 0/15/50/90% could miss the opening on a long video;
- fields: `first_scene`, `product`, exact `on_screen_text` with a readable flag, exact
  `cta_wording` with a present flag, per-frame `visible`/`text_visible` with the frame's
  timestamp, and an explicit `unreadable` list;
- audio is reported as `absent`, `unavailable` or `present_not_transcribed`. No
  transcript is claimed because no audio-capable read was run;
- `code/main.py` wires the reader in cache-only: a clean run uses cached descriptions
  with no key and no model call, and an ad without one falls back to record evidence.

Tests: `code/tests/test_vision_cache.py`, 6 tests on a real supplied image with a canned
model (shared file shares one entry and one read; a run with no model still returns the
description with 0 calls; an edited file invalidates it; missing file and blank path
return nothing; sampling covers the opening and the data timestamps; the fingerprint is
stable and directory-safe).

## 2. Creative suggestions are specific, or absent

`code/hr_orch/explain.py`

Each suggestion names one detail that exists in the records — an exact copy line, the
exact CTA wording, an on-screen line with its frame timestamp (when a cached description
exists), or a measured video segment with its timestamps and engagement — then one
concrete change, a reason, and the metric it will be judged on with the protected limit.
Where nothing supports a suggestion the list is empty. 93 rows carry a suggestion, 407 do
not.

Hand-check: `handcheck_suggestions.py` re-reads each cited source without the planner's
helpers. 20 of 20 checked suggestions: 20 details traced to the records, 20 changes are
real edits, 20 reasons name the metric and the limit. Two defects were found and fixed
during that check: the checker formatted video windows differently from the record (four
false failures; the references were right), and one copy quote carried a line break into
the sentence.

## 4. The evaluator is harder, and deliberately broken rows fail

`code/evaluation/main.py`

- it imports only the dataset loader from the planner, never a term-reading pattern; the
  term arithmetic it checks is its own;
- new: an analyzed comparison's `finding` has to quote a number its own arms' records
  support (counts, spend, or a rate computed from them);
- new: a creative suggestion has to cite a detail that exists — exact copy, exact CTA, a
  recorded video window — and name the metric it is judged on;
- `benchmark/broken_rows.py` mutates a clean row eight ways (allocation over cap, invented
  dollar amount, metric value moved, limit verdict flipped, suggestion with no detail,
  suggestion citing a detail that is not in the record, finding quoting unsupported
  numbers, rationale with no deciding numbers). 8 of 8 are caught, with the check named.

The sharpened checks refuse 93 of the 500 delivered rows, all in the creative column: the
delivered suggestions cite no detail. That is a real finding about the delivered file, not
a pass. The delivered CSV itself is untouched.

Known leniency, stated rather than hidden: the evaluator accepts either the primary or the
secondary deciding number for a funded placement, so a rationale that drops only the
projection can still pass there. The writer-side gate in the agent path insists on the
projection; the evaluator does not.

## 3. The agent extracts facts, and Python checks every one

`code/hr_orch/facts.py`, `code/hr_orch/agent_plan.py`

- four fact kinds: contribution term, price, deadline, measurement caveat. Each is
  `{kind, source_id, quote, value}` and is used only if the verifier accepts it;
- refused, with the reason: a paraphrase (the quote is not in the named source), a value
  that is not in the quote, a source that is not a record for this case or was published
  after the cutoff, an unknown kind, a deadline that is not a date;
- the agent gets a `propose_facts` tool that returns `verified` and `rejected` separately,
  and the plan keeps the rules' result for anything not verified;
- hand-labelled controls, `benchmark/facts_labelled.py`: five real requests, seven labelled
  facts, a scripted extractor. found 6/7, missed 0/7, unverifiable 1/7 (its quote carries
  "January 31" with no year, which this check cannot verify either way), wrong 0, bad
  proposals refused 4/4;
- the controls caught a real defect in the verifier: a caveat with a value the quote did
  not contain was accepted, because the value check only ran for contribution and price
  facts. Fixed; the case is now one of the four refusals.
- live model extraction is unmeasured: the quota was spent and no paid call was made. The
  extraction path and the verifier are measured; a model's extraction behaviour is not.

## 5. Evidence cites only what carried the decision

`code/hr_orch/explain.py` `evidence_refs`

Measured against a ground truth computed from each row's own funded placements, comparison
and creative source:

| | precision | recall | mean sources cited per row |
|---|---|---|---|
| delivered CSV | 0.372 | 0.719 | 10.18 |
| this copy | 0.839 | 0.719 | 4.52 |

Recall is unchanged and still short of 1: some report ids behind a funded placement are
not cited. That is a real gap, not a rounding.

Also done in this item: the extra `historical` field is gone from `decision_metrics_json`,
because the field guide asks for name, value, unit and status and nothing else; and every
analyzed comparison now states what varied and what was held fixed (0 of 185 comparison
objects are missing either field, down from 76 and 38).

## 6. Docs

`README-run.md` now says the evaluator shares only the dataset loader, that this copy ships
the tests it runs (the public branch does not), that `output.csv` comes from
`code/main.py`, and that the code is not evidence of a submission.

## Checks that hold after every change

`python3 verify.py` prints and enforces:

- allocations, unallocated amounts and decision metrics identical to the delivered CSV on
  all 500 rows (0 moved);
- evaluator 500 pass, 0 review;
- 37 worked samples: 37/37 placements and 37/37 amounts;
- the CSV's own sha, which now differs from the delivered one in the creative and evidence
  columns only.

Full suite in this copy: 84 tests, 1 skipped (needs no dataset), all passing.

## Not done, and limits to keep in view

- A live vision read: unexercised, so image-derived details and the cache population are
  untested. Item 1's cache is proven with a canned reader on a real file, not with a model.
- Audio transcription: reported as present-not-transcribed, not implemented.
- Item 2's checks are textual: 20 of 20 suggestions trace to copy, CTA or a video segment;
  none was checked against an image, because no image was read.
- Live model extraction for item 3: unmeasured.
- The evaluator accepts either the primary or the secondary deciding number for a funded
  placement; the writer-side gate in the agent path is stricter.
