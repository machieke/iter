# Cycle 9 architecture audit

Baseline `c2967b19936703990921ece8641523efa64b96fa` was verified against
`fork/research/semantic-perception` and the GitHub branch API. Its clean detached
checkout passes 224 tests in 89.64 seconds, reusing installed dependencies.

## Actual runtime

Iter's entrypoint is `iter.metta`, running under PeTTa. Its experience is a MeTTa
state containing message expressions. `utils.metta` invokes channels, tools and
transformations through `utils.py --invoke`. Successful channel `receive` calls
already enqueue their original text through `perception.integration.capture`.
That hook preserves the original return value and is disabled without
`ITER_SEMANTIC_CONFIG`. The existing worker uses SQLite job leases and separate
Python hypothesis/ledger state; those ledgers are not an AtomSpace.

The verified local PeTTa checkout is revision
`ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`. `src/spaces.pl` implements
`'add-atom'/3`, `'remove-atom'/3`, `match/4`, and `'get-atoms'/2` over actual SWI
dynamic predicates. Named spaces are supported. Add permits duplicates; remove
removes all matching copies. Function-definition atoms have executable effects,
so perception insertion must prohibit them. `src/translator.pl` supports native
SWI transactions. There is no durable semantic journal or dependency index in
the observed native space implementation.

An actual runtime probe confirmed duplicate insertion, complete removal,
transaction rollback, a conjunctive contextual query, named-space separation,
and absence of unconditional ownership facts when only wrapped claims exist.
The pinned `lib/lib_pln.metta` answered a two-link query with strength 0.65712,
confidence 0.6480000000000001 and evidence stamps (1 2 3). The probe calls the
real compiled PLN implementation, not a Python inference substitute.

Iter's main loop schedules fast/slow agent cycles. The perception package has
deadline/operation budgets and an optional policy, but no shared semantic
attention accumulator exists in the audited code. A new opt-in work scheduler
will expose compatible stages and explicit priority inputs; it will not be
described as an existing attention subsystem.

## Integration boundary

Use a persistent pinned PeTTa process as the authoritative semantic store.
A bounded JSON transport constructs typed Prolog/MeTTa terms without parsing
untrusted text as executable code. The adapter calls the runtime's actual atom
operations and native transactions. A durable, hash-linked intent journal
replays idempotent deltas after interruption; it is a recovery log, not a second
authoritative graph. Readback, joins, feedback and PLN premises come from the
runtime. A local Unix socket allows the worker and Iter tools to share that one
store. It is an explicit process boundary, not a claim that the store is the
main loop's `&self` space. No external service or hosted model is required.

Cycle 8 representation contracts, immutable view identities and numerical
invariants are reusable. Its failed calibration and native-parity results are
preserved. Existing chunk extractors, SQLite ingress and the pinned PLN library
are reusable; Python graph/ledger results are not substituted for runtime atoms.

Exact command and resource receipts are published with final validation.
