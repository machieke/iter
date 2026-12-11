# Cycle 11 native atom contract

`composition-v1` uses the existing typed PeTTa whitelist and arities. These are
structural expressions, transported as typed JSON arrays and inserted into the
native space. Source strings are data and are never evaluated as MeTTa code.

| Native expression | Meaning |
| --- | --- |
| `(Message id context source timestamp text sequence)` | Original source observation and declared provenance |
| `(Occurrence id message ((start end) ...) surface EXACT_UNICODE_OFFSETS)` | Half-open Unicode character components, including discontinuous spans |
| `(Concept id label lifecycle context)` | Existing or scoped provisional concept |
| `(Referent id context source kind)` | Discourse instance or declared speaker, independent of coordinates |
| `(Reference occurrence referent status message)` | Reversible observed/candidate mention link |
| `(Predicate id 1 (Roles ...) status)` | Immutable contextual predicate declaration; provisional predicates stay provisional |
| `(Event id message predicate)` | Source-trigger event occurrence, distinct from event type |
| `(Proposition id message (Relation predicate (Arg event event-id) (Arg agent ref) ...))` | Ordered, named, potentially n-ary role bindings |
| `(Assertion id message proposition speaker polarity modality temporal attribution quotation)` | Scoped attribution of a proposition, including questions and hypotheses |
| `(Evidence id message occurrence)` | Source evidence span |
| `(Support evidence assertion message correlation COMPOSITION_OBSERVATION)` | Support from that observation; repeated views do not multiply it |
| `(Active evidence)` | Present support; removal does not delete history |
| `(Hypothesis id subject candidate score status message)` | Candidate identity/type, including UNKNOWN; score is uncalibrated |
| `(Derived id context expression strength confidence stamps)` | Actual PLN result with its separate truth semantics |
| `(DependsOn derived evidence)` | Selective invalidation dependency |
| `(Supersedes new-assertion old-assertion reason)` | Historical correction link |
| `(View id occurrence contract path sha256)` | Immutable typed vector view, never symbolic identity |

The engine additionally retains Annotation, Contains, Stage, Focus, Indicator,
Prior and Episode under the unchanged signatures. `Proposal` has five fields
after its root: `(Proposal id kind subject payload status)`. Versioned proposal
kinds include ATOM_CONTRACT, MENTION_V1, EVENT_FRAME, PREDICATE_CANDIDATE,
REVISION_REQUEST, RELATION_EXISTENCE, RELATION_CANDIDATE and ATTENTION.
EVENT_FRAME retains trigger, extraction form and source argument-head indices;
ordinary frame queries join this metadata to actual active native claims.

New predicate declarations use `(Roles event NAMED_CONTEXTUAL_ROLES)` so missing
arguments cannot mutate an existing type's declaration. Existing seed declarations
remain unchanged, including legacy signatures that omit an event slot. Actual
event and named-role bindings are carried by Proposition and EVENT_FRAME, with
unique role names validated structurally. This is not a full ontology-level role
type checker against the seed metadata.

Role names are sorted after the event argument. Coordinated values use a nested
`Participants` expression; embedded contents reference scoped propositions. UNKNOWN
is explicit and is not a fabricated referent. Event, proposition, assertion,
evidence and correlation IDs include their distinct source/scope inputs. Equivalent
normalized graphs can describe different real-world events; normalization does
not merge native IDs or discard event multiplicity.

For example, the mechanic/repair fixture produces an Event and a Proposition
whose Relation has `event`, `agent` and `patient` arguments. The repair claim is
reachable only through its Assertion/Support/Active chain. It does not insert an
unconditional executable `(repair mechanic engine)` fact. Active/passive variants
may normalize equally while retaining separate original messages and occurrences.

Only Active, Derived, DependsOn and Focus are removable. Historical identities,
source text, assertions and evidence remain immutable. Transactions and the
durable intent journal preserve exact replay. Changed source content, atom payload
or revision payload under an existing identity fails explicitly. Bounded native
queries, rather than a Python copy of a graph, determine current claims and paths.

Old completed stages lacking the `composition-v1` marker are incompatible with
resuming under this pipeline. A fresh isolated store/ingest is required; no
automatic migration or silent reinterpretation is provided. Experimental mode,
permanent ontology promotion and permanent identity merges remain disabled by
default. Hypotheses, structural existence states and attention are not posterior
probabilities, world facts or additional source evidence.
