# Cycle 18 native and delivery contract

S18 retains `contextual-revision-v17`, `composition-binding-v16`, `frame-roles-v16` and `native-answers-v16`. Its effective schema is 6, with admission contract `coordinated-referents-v18` and admission revision 2. R18 retains the selected v16 semantic profile. S17 control retains its v17 profile exactly.

## Inventory metadata

| Field | Meaning |
|---|---|
| `extraction_policy` | Registered single-token compatible subjects, bounded conjunction ancestry and the declared narrow comma-list parse forms |
| `scan_complete` | The declared message and ancestry scans finished; this is not natural-language coverage |
| `admission_overflow` | More than sixteen eligible occurrences were found |
| `eligible` | The actual retained occurrences in native source/span order, using the final-sixteen policy |
| `retrieved` | Retained eligible occurrence/version pairs plus at most sixteen exclusion-audit records |
| `eligible_count` | Exact eligible count only after a complete declared scan; otherwise null |
| `eligible_lower_bound` | Number known from the executed scan; never an invented total |
| `admission_complete` | Scan finished and no eligible occurrence was omitted by the bound |
| `excluded_audit_complete` | All considered exclusions fit in the sixteen-record audit |
| `scan_source_versions` | All active source versions considered by the inventory, including sources outside the retained sixteen |
| `semantic_coverage` | `UNESTABLISHED`; independent natural-language coverage has not been measured |

The source scan is capped at 256 messages, with a sentinel record detecting truncation. Ancestry and embedded-list child scans each have a bound of 32. Incomplete admission cannot authorize a unique referent. The two-active-clarification limit, sixteen affected-event limit and existing recovery fanout/depth limits remain unchanged. Supported choices, unresolved alternatives and conflicts retain their separate native representation.

## Native recovery

`CONTEXTUAL_BINDING_V17` and `CONTEXTUAL_BASE_V17` remain the binding/history representation. The binding's `DependsOn` atoms include scanned versions even while unresolved. `INVENTORY_SOURCE_V18` is a once-per-source-version operational marker, not evidence. First Support publication advances `CONTEXT_VERSION` atomically and schedules affected `revise-context` Work. Current inventory and original-source guards reject obsolete publication. No Python candidate cache becomes an authority.

An original occurrence may affect several events; an event may contain several separate bindings. Reinterpretation preserves the original observation/correlation group and does not add independent weight. Clarification dependencies within one justification are conjunctive; alternative surviving justifications remain separate paths. Withdrawing the original source prevents recovery from resurrecting it. Unrelated facts retain their Support identities. Historical queries remain available without labeling withdrawn evidence current.

## Readiness and bounded delivery

`semantic-readiness-v18` binds a readiness observation to context revision, source/profile versions, SQL status and pending native revision. Required targets, expected versions, failures, cancellations, omitted records and capacity are explicit. Readiness is false when status is incomplete or inconsistent. SQL completion alone is insufficient.

The opt-in page-cost descriptor is version 18: `remaining` counts actual later pages, `verification` is one, and `bounded` distinguishes a known count from unknown. Counting includes the complete escaped JSON envelope and cursor fields. It is bounded to 64 pages; the existing 5,000-character envelope limit remains. It does not change semantic scope or add native evidence.

The opaque continuation token retains the existing scoped native-view digest and owner epoch. Every page and final verification rebuild the native view. Profile, query scope, relevant source/native state or owner restart cannot silently mix pages. Repeated pages, malformed cost descriptions and changed snapshots are rejected. At most one stale restart is admitted by the controller.

The terminal contract distinguishes `CURRENT_COMPLETE` from `INCOMPLETE`, carries the remaining obligations, and supplies resumable scope/target/cursor/profile state requiring revalidation. A completed reconstruction with pending semantic work is incomplete. Any included old document carries its own scope, snapshot and historical status. Finalization does not certify unresolved candidate coverage or independent calibration.
