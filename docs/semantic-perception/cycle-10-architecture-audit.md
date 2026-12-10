# Cycle 10 architecture and contract audit

Baseline `81598b89d975c64c38388329be2b1b2b94855dbf` was resolved locally and
against the fork's GitHub branch API. The 245 baseline tests passed in 103.38 s;
the actual Cycle 9 channel/worker/PLN receipt reproduced with stages 1/3/4.
That first suite used tests from a detached baseline checkout and the unchanged
baseline modules in the working checkout, with the existing environment. Final
validation separately runs entirely from a new checkout. This distinction is
retained rather than calling the first run a newly installed environment.

## Native authority and ordinary cognition

PeTTa remains pinned to `ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8`; the Python
bridge is `acf15c3fac8aaac573cb9cb1b570313fde5fd9a9`. The native bridge uses real
`add-atom`, `remove-atom`, `match`, SWI transaction/snapshot and `PLN.Query`.
The Cycle 9 whitelist, immutable identity checks, native uniqueness, durable
fsynced journal, recovery boundary and fail-closed torn-tail behavior are retained.
The Python owner and local Unix socket expose one `&iter-perception` authority.
SQLite stores ingress, job leases and an operational dispatch cursor only.
Python dictionaries used during a bounded extraction/query are transient, not a
parallel authoritative semantic graph. Native queries remain bounded scans;
no new scalable semantic index or throughput guarantee is claimed.

The main agent's `&self` stays distinct. `transformations/semantic.py` now reads
actual active contextual claims through the existing transformation interface
when `atomspace.cycle10` is true. It appends bounded, explicitly untrusted JSON
observations to the model request. The source content is never evaluated as
MeTTa. Existing `semantic_atoms` tools expose claims, paths, safe structural
queries, evidence, attention, PLN and explicit bounded worker refinement. Optional
neural work is best run in the background worker: the ordinary tool subprocess
deadline can be shorter than a cold encoder load.

The actual `iter.metta` entrypoint and main/LLM/tool loop run against a loopback
OpenAI-compatible scripted transport in the receipt. Requests, responses, tools,
channel receipt, atom deltas, corrections and restart are real control flow;
model decisions and response text are deterministic fixtures. No hosted model,
paid API or live generative-quality evaluation is claimed. `ITER_MAX_CYCLES=18`
allows normal bounded completion; zero/unset retains the persistent loop. Two
early harness attempts had incorrect working-directory setup. A later successful
interaction trace ended with a SWI/Janus signal-shutdown crash; this prompted
normal bounded return rather than accepting a clean-stop claim from that trace.

Channels may provide a trusted adapter `perception_metadata()` dictionary with
source/message/conversation IDs, timestamp and provenance. The original channel
return remains unchanged. This establishes adapter-supplied identity, not sender
authentication. Missing metadata stays `channel:unspecified`; such a source
cannot authorize cross-turn referent reuse or ownership withdrawal. Multi-sender
fixtures show Bob cannot retract Alice's support. Context separation remains
explicit. Cancellation is cooperative between native/model operations; durable
admitted intents may commit on restart, as in Cycle 9.

## Contextual identity, proposals and attention

`ContextPipeline` is separately opt-in. Ranked lattice selection preserves exact
Unicode/component offsets and nested spans. Budgets are 32/64/96; redundancy
penalties require repeated surface and kinds, not containment. The primary matched
native baseline uses the frozen Cycle 9 algorithm at budget 64; a separate
`baseline96` control retains its original 96-span configuration. Additional head
occurrences created for argument construction are counted in graph metrics.

Occurrence, referent, concept, predicate, assertion and event identities remain
distinct. Canonical hashes are recomputed after scoping provisional predicates,
including dependent assertions/evidence and nested proposition references.
Unknown verbs receive discourse-scoped predicate IDs. Provisional concept reuse
uses observed entity type, governor surface and grammatical role signatures.
These are conservative heuristic compatibility cues, not gold lexical senses.
Aliases alone cannot establish entity identity. Repeated named mentions require
matching observed NER type, separate sentences, direct unquoted context and no
explicit different/another distractor. Pronoun candidates are bounded and prior
focus is restricted to the same declared sender. Unresolved alternatives remain.

Existing `Proposal` atoms record concept occurrence lifecycle (proposed, reused,
active observation, withdrawn), contextual link hypotheses, relation candidates
and attention. Historical identities are never deleted or permanently promoted.
Assertion supersession and dependency invalidation remain source-scoped. The
new conditional and quote parser preserves possible/quoted/unknown scope;
arbitrary linguistic scope and nested attribution quality remain unvalidated.

There was no semantic attention accumulator in the existing main loop: its
fast/slow pacing and existing budget/priority worker are reused by the adapter.
Native activation spreads over active contextual assertion/argument edges with
two hops, fanout eight, 64 nodes, .5 per-hop and .8 per arrival-step decay.
Max-path aggregation prevents cycles from multiplying activation. Attention is
not truth, confidence, posterior or independent evidence. Withdrawn support is
excluded from spreading and scheduler priority. FIFO every fourth dispatch is
preserved across short worker invocations by the SQLite operational cursor.
The finite scheduling comparison includes FIFO, local salience, graph spreading
and an explicitly authored oracle priority; it cannot establish population utility.

## Relationship and encoder contracts

Candidate pairs are ordered, nearest first, within eight neighbors and capped
at 256/document. Omitted annotated relations remain in recall denominators.
Features use the same token windows: ordered span pools, signed difference,
product, intervening pool, predicate/head pool, signed distance and parser-derived
kind/subject/object flags. A fixed seed-10 1024-to-64 projection gives 398 features.
Prototypes and ridge classifiers share the same 1,987 annotated positive training
pairs. No unannotated pair is manufactured into a negative. Raw scores, UNKNOWN
alternatives and provenance enter native Proposal atoms; they neither become
facts nor add independent support. The optional `RelationEncoder` verifies the
scorer checksum, feature width and exact encoder contract before attachment.

The narrow English/Wikidata mapping is versioned in `context_relations.py`:
ownership maps possessed-to-owner to [P127](https://www.wikidata.org/wiki/Property:P127),
and explicit brother/sister kinship maps to
[P3373](https://www.wikidata.org/wiki/Property:P3373). Other English predicates
are explicitly unmapped. Corpus relation classifiers predict the benchmark's
versioned IDs as hypotheses; this does not assert equivalence of generic English
verbs. Annotation-relative precision includes unmatched automatic endpoints as
unverified predictions. Gold-endpoint and end-to-end results stay separate.

BGE-M3's exact layer-24 contextual contract is reused. Independent mxbai layer-24
has a separate tokenizer and BERT position contract, with verified local assets.
Both use FP32, 512-token/64-overlap windows, FP64 mean accumulation and L2 pooling.
Actual forward/token counts include all context windows. Native target encoding
for transfer controls is separately counted; transferred queries use source
vectors only. Entity and 398-dimensional relation maps are fitted independently
at exactly 1k and 5k matched pairs. Persistent concept transfer is unavailable
without independent concept labels. No old layer-12 map or incompatible fallback
is used. No new high-dimensional model grid is admitted.

## Evaluation limits

Full independently reviewed contextual graph and correction labels remain absent:
0/200 messages and 0/100 sequences. Re-DocRED supports narrow entity, coreference
and relation diagnostics only. Gold mentions, candidate antecedents, referents,
relations and full atom substitutions are distinct oracles. No pinned local
pretrained coreference resolver is available. Authored scenarios establish
mechanics; actual PLN uses authored diagnostic truth constants, not calibrated
reliability. Calibration remains unavailable, and scores are never called
probabilities. Final selection and all acceptance margins are locked before
opening final labels. Component multiplicity family is eight; all 24 secondary
transfer contrasts use family 24. Semantic gates retain family six.
