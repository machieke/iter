# Cycle 13 native atom contract

Cycle 12 occurrence identity and representation contracts are unchanged. Cycle 13 is opt-in. Scores are raw margins, never probabilities or independent evidence.

| Native record | Meaning and authority |
|---|---|
| `Proposal … SELECTION_SNAPSHOT message [source-version context-version operation-contract rows] NOT_SUPPORT` | Each row contains occurrence ID, SELECTED/DEFERRED, score and reason. Exactly one active snapshot per source version. |
| `Active snapshot` | Current selection; guarded by every interpretation ticket. It is not assertion support. |
| `Proposal … TYPED_FACTORS …` | Bounded nonneutral compatibility records; full edge count and retained count are explicit. At most 2,048 factors serialized. |
| `Work occurrence version operation contract rank` | Existing native work. Selection precedes interpretation; relation rank advances by 10,000 per cursor step. |
| `Refinement … COMPLETED …` | Deterministic completion record. Timing remains in excluded operational telemetry. |
| `Proposal … ROLE_ACTIVATION …` | Bounded role-local alternatives and UNKNOWN; role activation can exceed the global mention selection set. |
| `Proposal … JOINT_ASSIGNMENT …` | Role-head assignment, solver, raw objective, expansions and assignment-space size. No new Support. |
| `Reference occurrence referent ROLE_HEAD_ONLY message` | A source-local head binding for composition/readback. It does not assert identity between occurrences. |
| `Proposal … RELATION_FRONTIER anchor queue NOT_SUPPORT` | At most 16 directed candidate entries, channels and scores. Native cursor markers make restart resumable. |
| `Active frontier-cursor` | Current position. Completed positions remain historical proposals. |
| `Active relation-count` | Versioned document counter; every publication requires its previous value, preventing concurrent budget overshoot. |
| `Proposal … DOCUMENT_RELATION … UNKNOWN` | Visited pair and source/version provenance; unverified, not Support. |
| `Proposal … PREDICATE_ALTERNATIVES …` | Optional typed predicate, raw score, UNKNOWN, ABSTAIN, model contract, source and endpoint spans. No calibrated NONE or assertion. |
| `Proposal … MEMORY_TIERS …` | Logical tier receipt; no archival or physical-history bound is claimed. |

`semantic_atoms` exposes paginated `occurrences`, `selected` and `unselected` views with reasons, scores, version and pending operation. Existing context validation also applies to occurrence refinement requests. Such a request reactivates attention under the current version; it cannot revive retired assertion support. Native snapshots and source history rebuild caches after restart.

Registration creates no assertion. Selection and retrieval create no support. The retained source-observation assertion builder alone supplies source-stamped evidence, with correlation stamps preventing it from masquerading as independent observations. Explicit source-authorized revision retires old support and dependent derivations. Stale source, context, selection, cursor or budget tickets fail atomic publication; exact replay remains idempotent. Untrusted source strings remain quoted data in the contextual space, never executable input to `&self`.
