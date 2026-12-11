# Cycle 12 architecture audit

The opt-in path is `iter.metta !(main)` → `utils.py` channel ingestion →
`perception/integration.py` → durable `SQLiteStore` ingress →
`perception/atom_worker.py` → `LazyPipeline` → native `AtomSpace` socket service →
`atomspace_bridge.pl` over the pinned PeTTa runtime. SQLite holds source delivery,
leases and dispatch receipts; occurrence, evidence, work and interpretation state
are native atoms. The normal response channel and executable `&self` stay separate.
Source text is JSON data in the isolated perception space, never evaluated code.

`RegistrationLattice` shares the pinned spaCy parser with Cycle 11 but admits
bounded overlapping token, entity, phrase, argument, trigger and proposition
occurrences before interpreting any of them. `LazyPipeline.register` writes
source/version markers and batches of at most 64 occurrences. The first worker
dispatch registers new input; later dispatches consume independently budgeted
operations. `claim_registration` favors unregistered ingress, with oldest work
served every fourth dispatch. Source length is bounded at 32768 characters,
registration at 1024 occurrences per source, pending native Work at 32768 per store.
A source may be partially registered after cancellation; committed batches replay.

The operation chain is represent → candidates → identity → optional compose →
relations → optional infer. Each operation has a native Work item and a versioned
Refinement receipt. `prepare_operation` computes against a source/context snapshot;
`publish` validates required active versions and exact work inside the native
transaction. Validation precedes journal append. Cancellation or stale state cannot
publish a partial semantic delta. Context ingress invalidates prepared context
snapshots. Explicit source invalidation permits re-entry. Retired support tombstones
prevent old/recomputed claims from reactivating withdrawn evidence.

`LazyContextEncoder` preserves BGE-M3's frozen contract while retaining immutable
FP64 token states and prefix sums in a 128 MiB LRU. Pooling new spans makes no model
call. Admission preflights a complete source (8192 tokens maximum); partial token
contexts are not silently substituted. Persistent View files have checksums.
Derived in-process vectors are capped at 4096; FastCoref retains four source
predictions. Historical evidence/journals and immutable vector files are not
archived or bounded in total. Growth measurements must not be read as a total
memory guarantee.

`identity_ranking.py` is shared by production and component comparisons. Learned
resolver spans must exactly match registered occurrences. Lexical, contextual,
resolver and type/number compatibility signals remain source-correlated scores.
The “graph” arm is registration type/number compatibility, not a graph reasoning
claim. Selected edges are reversible hypotheses over occurrence-local referents;
no transitive equality is asserted. Composition currently retains those local
referents instead of propagating tentative bindings into event arguments.

`registration_relations.py` shares production and evaluation candidate selection:
ranked shared-64, local frames, exact lexical cross-sentence links, bounded vector
neighbors, and a quota union. Ranked candidates exclude overlapping spans.
Document candidates remain native UNKNOWN proposals; the positive-only classifier
is a separate cached component comparison, not a production fact generator.
Local events use actual scoped Relation/Proposition/Assertion atoms.

Existing attention combines bounded uncertainty, relevance and dependency
heuristics (`scheduling.py`, `context_attention.py`, `composition.py`). Cycle 12
adds operation-level task requests and utility divided by measured operation cost,
with FIFO aging. It does not introduce another learned attention accumulator.
OPERATION_COST is operational telemetry, never semantic support. Source versions,
conflicts and task requests are available at dispatch; final labels are not.
Actual native PLN returns strength/confidence/stamps; these are neither candidate
posteriors nor independent evidence for premises.

`tools/semantic_atoms.py` exposes unresolved occurrence pages and occurrence-targeted
refinement. The real main-loop fixture uses scripted loopback transport only;
it tests control flow, source isolation and channel preservation, not generative
quality. Public component evaluation persists candidate/binding comparison atoms
and reads them back, but its batched cached timing is not production latency.
