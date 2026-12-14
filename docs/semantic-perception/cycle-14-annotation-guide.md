# Cycle 14 independent contextual annotation guide

The private packet is `.semantic/cycle-14/annotation/blind-packet.jsonl`; the first20
records have a small CSV view beside it. The public manifest contains hashes and
provenance, not conversation text or reviewer identities. It queues200 standalone
messages and100 multi-turn sequences from pinned MultiWOZ2.2. These are existing
human task-oriented utterances, not generated contextual gold. Existing slot labels
are deliberately hidden and are not a substitute for this review. Completed reviews:
zero. No annotators have been contacted.

## First pass and visible context

Review only the turns in the provided prefix, in their original order. Use
`perception.annotation_review.blind_prefix(record, prefix)` to make an earlier view;
it removes later turns and all labels/reviews, including expected answers. Never use
later clarification to label an earlier unresolved state. Keep each whole dialogue
in one split. The manifest preserves upstream train/dev/test partitions; final means
intended held-out review, not that review has happened. Authored examples below are
instructions only and never evaluation records.

A first pass hides model outputs, scores and preferred graphs. Reviewers work
independently. Record pseudonymous reviewer ID, timestamp, method
`human_blind_first_pass`, an independence declaration and `saw_model_predictions:false`.
Store each review's original labels. Final quality requires two distinct reviewers.
Disagreement needs an adjudicator and rationale, retaining acceptable alternatives
when the source does not decide the issue. Do not invent agreement or use an agent's
self-review as independent annotation. Keep private reviewer identity mappings local.

## Labels and uncertainty

All spans use zero-based Unicode code-point offsets `[start,end)` into the exact
recorded turn text. Do not normalize text. `text[start:end]` must reproduce the
annotated surface. Discontinuous occurrences can use separate component occurrence
records linked in an event/relationship; never silently stretch a span over words
that are not part of the expression. Label occurrence kind as entity, concept, event,
argument, quantity, time, other or unresolved. Keep mentions distinct from the things
they may denote.

Identity labels distinguish instance identity from concept membership. Mark same,
explicit nonlink, or unresolved; do not infer equality solely from a repeated name.
An event identifies its trigger, predicate/frame-specific roles and argument
occurrences. Preserve ambiguous attachment as alternatives. ARG0 is a frame-specific
label, not a universal Agent alias. Quantities, dates and nested arguments count even
if an extraction model might suppress them. Missing roles can remain UNKNOWN.

For relations label directed endpoints, all supported predicates, supporting source
spans and support status: supported, unsupported or unresolved. An absent annotation
is never an unsupported label. Evidence should substantiate the interpretation,
not merely contain both endpoints. Scope always records attribution, polarity,
modality and time; UNKNOWN is allowed. A statement reported by a speaker is supported
as that attributed claim, not as an unconditional fact about the world.

Corrections specify the correcting turn, affected label IDs and whether the source
is authorized to correct that evidence (true/false/unresolved). Preserve the earlier
statement and the correction relationship; do not erase history. Queries identify
the exact evaluation prefix, a structural read-only native pattern/template,
acceptable sets of bindings, support status and evidence spans. The adapter returns
unresolved/unreviewed outcomes separately. No source string is executed as code.

Every section has an explicit boolean completeness mask. False means partial or
unreviewed: unlabeled content remains UNKNOWN and is not scored as negative. A mask
must never be changed to true just because a list is empty. Eligible denominators
must be fixed before model evaluation and include failed predictions/abstentions.

## Authored examples (not gold)

- Positive: “Mira repaired the pump yesterday.” Annotate the repair trigger, Mira
  and pump arguments, temporal qualifier and direct source attribution.
- Unsupported: for that same sentence, “The pump was manufactured by Mira” is not
  supported by the repair statement. A reviewer explicitly assesses this proposed
  interpretation; lack of an original annotation alone is not evidence of absence.
- Unresolved: “Jordan called Jordan.” Without more context, preserve alternatives
  for the two referents; do not force equality or nonlink.
- Prefix dependence: “I meant the vehicle” may disambiguate a later Jaguar mention,
  but it must not appear in the earlier prefix or its expected answer.
- Attribution: “Mira says the pump did not leak” supports an attributed negative
  statement. It does not justify an unqualified positive leak assertion.

## Validation and import

Validate unreviewed delivery with:

```sh
.venv-semantic/bin/python -m perception.annotation_review .semantic/cycle-14/annotation/blind-packet.jsonl
```

Import independently reviewed records into a new private destination with:

```sh
.venv-semantic/bin/python -m perception.annotation_review reviewed.jsonl --reviewed --output .semantic/cycle-14/annotation/import-v1.jsonl
```

The importer refuses overwrite, unknown envelope keys, impossible spans, changed
text hashes/versions, dangling references, invisible-prefix evidence, split overlap
and missing review provenance. JSON Schema is the envelope contract; the Python
validator enforces cross-record semantic constraints. Tests use clearly authored
fixtures only; successful tests do not increase the reviewed count.

Use `evaluate_native(space, record, turn_messages=mapping)` against the actual journaled contextual space
after ingesting exactly its visible prefix. Expected-answer alternatives are compared
as sets, while unreviewed masks/unresolved queries remain unscored. The graph adapter
must report projection losses and missing mappings, not silently omit them. Independent
graph/query and commitment claims remain BLOCKED_ANNOTATION until valid reviewed
imports, calibrated thresholds and a frozen evaluation protocol exist.

The next external action is independent blinded human review and held-out double
review/adjudication. That action is outside this cycle's authorization.

Native graph projection and prefix checks
-----------------------------------------

Use `perception.annotation_review.evaluate_graph(space, row, turn_messages)` with an
isolated native journal containing exactly the messages visible at this prefix.
`turn_messages` maps packet turn IDs to native Message IDs. The adapter rejects
missing, later or unrelated messages and text-version mismatches before scoring.
Reviewed direct query evaluation requires the same mapping. Never reuse a full
conversation journal to score an earlier prefix.

After blind labels are complete, pass a separate `projections` dictionary keyed by
label ID to `evaluate_graph`; preserve the original reviewed labels unchanged. A
projection can also be included as `native_expectation` in the original reviewed
label when the reviewer supplies it directly. Each projection contains a structural `pattern`, an optional
`template`, and `acceptable_answers` as a list of alternative answer sets. These
are native queries, not executable source strings. Preserve explicit external
roles, source-qualified assertions, evidence and scope in the patterns. A supported
relation expectation should join its Assertion/Support/Active evidence, not merely
match a classifier Proposal. Same-referent and nonlink expectations must distinguish
an occurrence-local referent from a tentative identity hypothesis. Corrections
should test active support and its dependencies as well as preserved history.

Occurrence spans receive an automatic exact code-point span lookup. A full type
expectation still needs an explicit schema projection. Missing richer projections
are recorded as `PROJECTION_LOSS` and remain in the denominator; span-only matches
do not pass full occurrence scoring. Unresolved labels without a definite native
expectation remain explicitly unscored. Graph records preserve actual answers,
review evidence and every projection loss. Query alternatives accommodate genuine
ambiguity. This adapter does not prove reviewer independence or invent missing
full-graph gold.

Cycle 14 acquired no independent reviews. The next external action is to assign
blinded first passes to independent reviewers, double-review the final split,
retain disagreements and adjudication, then import into a new immutable private
JSONL path. No reviewers were contacted and no labels were purchased.
