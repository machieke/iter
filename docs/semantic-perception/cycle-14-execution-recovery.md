# Cycle 14 operational recovery after freeze

Semantic implementation, models, thresholds, selected treatments and gate code remain
frozen at `99c49f0a036cf2b516ab267a0c027b57882d8ce4`. This change only repairs
monitoring and partitions independent source evaluations. No old lock is rewritten.

The original role-final supervisor terminated its child at 08:55:19 UTC after three
`du` invocations returned an error. Last healthy memory/disk samples were below the
ceilings. The old supervisor did not preserve `du` stderr, so the exact filesystem
error cannot be established retrospectively. Concurrent temporary-file deletion is
a supported failure mechanism, not a proven diagnosis. The failed job, 40 complete
source triplets and the extra two records for source index40 remain intact.

The new wrapper keeps the existing supervisor, leases, absolute windows, admission
limits and five-second monitor-gap requirement. It counts allocated blocks with an
inode-aware, non-following walk, skips only files that have disappeared, and fails
closed on other errors or a scan exceeding two seconds. It also samples cumulative
CPU from `/proc`, including reaped children. Earlier jobs lack CPU counters; do not
invent a full-cycle CPU total. An initial optional CPU sampler failed because psutil
was absent; this is retained and replaced with the standard-library sampler.

Resume role indices40 through53 using the unchanged frozen evaluator. The primary
complete result combines original indices0 through39 with these14 resumed triplets.
Compare the two overlapping completed records at index40 for exact metric agreement.
All54 sources remain in the denominator; no model, threshold or source is selected
using final outcomes. Failed attempts retain separate cost and availability records.

Complete native ReDocRED regression is substantially slower than the two-source
pilot. Execute the same36 sources in four fixed partitions: [0,9), [9,18), [18,27),
[27,36). Each source already owns an isolated native journal; model, context, message
ID, selection, identity policy and cap256 are unchanged. Keep the existing sequential
job for the first partition and stop it once those27 source/arm records are durable.
Retain any duplicate or partial work and its cost. Run the other partitions with the
new wrapper on CPUs0–3, leaving the locked runtime matrix on CPUs4–7. Merge exactly
one complete record per source/arm according to this partition, never by score.

This is execution recovery, not another hypothesis/model search. Original attempts
remain in the failure census. Semantic gain gates and the locked main matrix are not
relaxed; resource failures and unresolved cells remain explicit.

At 09:07:41 UTC the same original `du` monitor failed around the actual-main
matrix. Fourteen trials had completed; `idle-restart-1` was interrupted and nine
later cells had not started. Resume these ten cells in the original order with
unchanged load, cache conditions, profile and 240-second batch budget. Keep the
original incomplete trial and its logs/queue in the all-attempt census. Report
completed recovery trials separately: a successful retry cannot establish the
required all-attempt progress pass. No five-second deadline is extended.

A separate post-freeze development readback audit reopens existing gold oracle
journals. The legacy adapter collapses repeated roles to one nearest head when
EVENT_FRAME metadata is absent. The supplemental reader checks every native
Participants head without changing that adapter, the frozen scores, or their
denominators. It is an error diagnosis, not a new selected treatment.

Post-freeze reporting additionally checks the actual RETIRED_SUPPORT tombstones
and informative PLN premises before/after withdrawal. The frozen fault harness
looked for a nonexistent RETIRED_EVIDENCE label and tested an absent direct_evidence
field, so those two reporting assertions were insufficient. Saved native atoms and
the actual PLN results support the corrected checks; frozen outputs remain intact.

The source-type diagnostic first assumed every source emitted a role-local view;
four development sources had no automatic composition. The corrected report keeps
that absence explicit. A subsequent diagnostic read the Occurrence offset-convention
field as kinds; those invalid character counts are retained in a separately named
private output and excluded from reports. The replacement reads kinds from native
REGISTRATION metadata and reuses only the independently matched relation records.
These are reporting repairs, not changes to automatic semantic behavior or scores.

The resumed `loaded-correction-1` trial reached the unchanged240-second main-loop
batch deadline: native warmup and corrected-source jobs reached their expected
terminal states, but only8 of10 planned tool calls completed. Its result is FAIL;
no further attempt is substituted. The frozen gate helper's progress predicate
checks native terminal/query state, so it alone passes that narrower condition.
The report also requires the already specified complete actual main execution:
clean exit, no batch timeout and all ten tool calls. That finite-main gate fails.
Both the original frozen predicate and this stricter execution outcome are reported.
