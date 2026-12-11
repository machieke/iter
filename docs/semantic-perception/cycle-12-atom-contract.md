# Cycle 12 native atom contract

Contract `registration-v1` extends the existing isolated native schema; historical
journals and defaults remain compatible. Opt-in stores with an incompatible source
contract require explicit fresh ingestion. No migration mutates old identities.

| Native form | Meaning |
|---|---|
| `Message(id, context, source, timestamp, text, count)` | Immutable source ingress |
| `Occurrence(id, message, components, surface, payload)` | Source-version + exact Unicode span identity |
| `Proposal(id, REGISTRATION, occurrence, metadata, SOURCE_ONLY)` | Multiple kinds, parser head, lexical/type/number/sentence metadata |
| `Proposal(version, EVIDENCE_VERSION, message, source, ACTIVE_INPUT)` + `Active(version)` | Current evidence version |
| `Proposal(version, CONTEXT_VERSION, context, source, ACTIVE_INPUT)` + `Active(version)` | Context snapshot guard |
| `Work(occurrence, version, operation, contract, rank)` | Pending resumable operation, no truth claim |
| `Refinement(id, occurrence, version, operation, status, payload)` | Immutable operation completion or invalidation |
| `View(id, occurrence, contract, path, checksum)` | Immutable representation reference |
| `Hypothesis(...)`, `Proposal(..., IDENTITY_BINDING, ...)` | Alternatives, NIL, unresolved or reversible tentative binding |
| `Reference(occurrence, localReferent, OCCURRENCE_LOCAL_ONLY, message)` | Local identity only, no uncertain transitive merge |
| `Proposal(..., DOCUMENT_RELATION, occurrence, [version,a,b,channels,UNKNOWN], UNVERIFIED_NOT_SUPPORT)` | Directed candidate with provenance, no forced predicate |
| `Relation`, `Proposition`, scoped `Assertion`, `Support` | Existing event expression and source-specific support contract |
| `Proposal(..., RETIRED_SUPPORT, ...)` | Permanent evidence retirement marker |
| `Proposal(..., PLN_SUGGESTION, ..., NOT_POSTERIOR_NOT_SUPPORT)` | Actual native inference suggestion with stamps |

The table uses argument notation; actual wire values are typed JSON arrays.
See `perception/atomspace.py` for root arities. Occurrence components are validated
against original text, sorted, disjoint within each occurrence, and may be
discontinuous. Different occurrences may overlap. Duplicate exact components share
one ID and retain multiple proposal kinds. Source, discourse and revisions are part
of identity. Existing source IDs cannot be reused with changed text.

REGISTERED has pending representation; REPRESENTED has pending retrieval;
CANDIDATES has pending identity/composition/relation/inference; REFINED has no
pending operation. INVALIDATED remains valid historical data; re-entry uses a new
version. No embedding, referent or assertion is necessary for registration.

Atomic apply supports `require`, `absent` and `max_counts` guards in validation and
transaction execution. Required evidence/context versions and the exact Work item
must still exist. Replay of a committed Delta is idempotent. Guard failure leaves
no durable journal intent. Source withdrawal preserves historical assertions,
removes active support/dependents, and prevents resurrection after re-entry.
Explicit targeted revision checks source ownership and preserves unrelated claims.

Runtime bounds: source 32768 characters; selected registration cap 512, hard 1024;
64 occurrences per insertion batch; native pending Work 32768; entity candidates
16/32/64/128, alternatives eight; ordered relation candidates 256; local frame
limits and native query limits remain explicit. Budget cancellation/deadlines are
cooperative, not hard realtime. State/history grows with ingress; archival is off.

Exact journal restart includes all atoms. Independent recomputation excludes only
Delta hashes and OPERATION_COST timing telemetry, whose elapsed values naturally
differ; all semantic atoms must match. Fixtures are engineering guarantees, not
estimates of population risk.
