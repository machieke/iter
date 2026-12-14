# Cycle 14 architecture audit

The executed reference is a new reconciliation of Cycle 13 component choices.
Global contextual mention selection (64) governs identity and the fixed global
relation plan (256); composition has a separate syntax-selected role view (64).
The strict manifest retains the pinned 398-feature predicate classifier and BGE
representation. Historical component scores belong to the original frozen checkout,
not to this combined execution path.

`integrated_profile.py` validates contracts, asset hashes, finite arrays, dimensions
and bounded configuration before startup. Asset paths resolve relative to the
manifest, itself relative to the caller configuration. The effective portable
identity excludes filesystem locations and includes actual artifact hashes and
semantic choices. Native EXECUTED_PROFILE metadata and guarded work tickets carry
that identity. Read tools obtain it from native state without model construction.

The original actual tool path synchronously started a worker with a 30-second
subprocess timeout, a native client could wait 40 seconds, and context injection
had separate per-RPC limits. Those mechanisms could exceed the unchanged five-second
ordinary tool deadline. Cycle 14 replaces refinement with bounded durable ingress
inspection/submission and a persistent worker. Models and parser load once outside
job slices and are explicitly charged. A native RPC client now enforces remaining
aggregate time across connect, send and receive, including partial reads. Context
injection has a 1.5-second aggregate budget; ordinary read/refine uses four seconds
inside the unchanged outer five-second guard.

SQLite holds immutable messages, admission bounds, leases and cancellation requests.
PeTTa remains the sole semantic authority. Native Work, source versions, context
versions, configuration identities and deterministic Delta receipts govern execution.
A lost acknowledgement is reconciled from native state; replay cannot create another
independent observation. Dispatch is fair across conversations and preserves
chronology within each conversation. Repeated phase exhaustion without native
progress fails explicitly. Bounded worker lifetime, queue, message length and job
slices make hidden work measurable. Traces record monotonic ingress, queue age,
startup, operation preparation/completion, encoder forwards/tokens, RPC and response.

Cancellation stops future publication and retains valid partial support. A correction
from the same trusted channel source/context explicitly withdraws the replaced
source's support and dependent derivations while preserving history and unrelated
sources. Source text cannot authorize correction. Profile switching is an explicit
stopped-worker maintenance operation: acquire its exclusive lock, version and
invalidate pending source work, retire the old active profile, and activate the new
one. Completed old observations keep their original provenance. Start the replacement
worker with the replacement configuration; read tools never switch a profile.

The learned role family uses one bounded ridge attachment head and role head, with
syntax-only or shared contextual trigger/argument/intervening features. Scores are
uncalibrated. `external:ARG*` roles remain local to the observed predicate event;
there is no universal ARG0/Agent or ARG1/Patient rewrite. Automatic PropBank sense
identification is unavailable, and head-role evaluation is not sense-resolved or
full-span evaluation. Independent and existing joint assignment use identical scores.

The new relation family adds 64 interaction features to the frozen 398, with the
same training pairs and at most two positive-margin alternatives. Evidence locators
are explicitly candidates, not verified support. It does not infer a NONE class or
calibrated existence from missing labels. No ontology promotion, new alignment maps,
solver family, or experimental default was added.
