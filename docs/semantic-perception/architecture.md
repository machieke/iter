# WP01: Iter integration decisions

Status: experimental implementation; the full research specification is not yet validated.

## Repository findings

This checkout is Iter's MeTTa branch (baseline `bae037f`), not a repository with an
existing Omega perception subsystem. `iter.metta` owns the agent loop; `utils.metta`
starts short-lived Python workers for channels, tools and transformations. Their
default deadline is five seconds. `utils.py` also receives fullscreen terminal
input directly. `experience.json` is a bounded conversational history, and
`memory/` consists of prompt text files. Neither is a probabilistic concept store.

There is no asynchronous scheduler, ontology, vector backend, evidence ledger,
calibration artifact, or semantic-perception interface to reuse. `tools/metta.py`
imports `lib_nal` and `lib_pln` from an external `~/PeTTa` installation. That
installation is absent on this machine. A nearby checked-out PLN library uses
`(stv strength confidence)` and `|~pln`; that is evidence for an adapter contract,
not verification of Iter's runtime library. Existing TUI components are untouched.

## Decisions

1. **Keep the MeTTa loop and existing channel return values.** Capture actual
   channel receives in `utils.dynamic_worker` and terminal input in `ui_input`,
   before the main loop flattens them into timestamped text. Internal autonomous
   prompts, LLM retries and tool results are not source messages. Legacy channels
   provide no speaker identity; preserve this as `source_identity_known=false`.
   A connector can call `capture` with its original IDs and timestamp.
2. **Make activation explicit through `ITER_SEMANTIC_CONFIG`.** With it unset,
   ingestion and the transformation do no I/O. No model or remote API is invoked.
   Source messages remain deliverable if perception fails.
3. **Use a persistent worker outside the five-second plugin lifetime.** The
   standard-library ingress writes an inbox. A separate worker caches encoders,
   executes bounded stages, and atomically publishes updates and evidence state.
   A small transformation reads those results on later agent cycles. This is
   eventual perception; the first model response may precede the interpretation.
4. **Separate contracts from adapters.** Core records are JSON-compatible Python
   dataclasses. SQLite is the local inbox and checkpoint adapter, not an assumed
   universal memory backend. Encoders can be local token models or explicitly
   configured marked-target HTTP embedding endpoints. No service is selected
   automatically, and the HTTP adapter never masquerades as late chunking.
5. **Use exact space identity and immutable transformations.** Model commit,
   layer, pooling, dimension, normalization and preprocessing all participate in
   identity. Keep native vectors. Compose complete affine maps. Projection and
   rotation are separately named. Registry files are content-addressed.
6. **Keep probability separate from retrieval and evidence confidence.** Without
   a calibration artifact, lexical/vector retrieval activates prior hypotheses
   and abstains from claiming calibrated semantic grounding. Evidence sharing
   observations or correlation groups is pooled rather than multiplied.
   Revision invalidates dependent conclusions transitively.
7. **Bound native execution with processes.** Cooperative cancellation alone
   cannot interrupt a transformer forward pass. Cached component processes are
   terminated on deadline/cancellation and restarted on a subsequent request.
   One worker owns a database, preventing competing conversation snapshots.
8. **Do not invent an Omega PLN contract.** Explicit truth-value conversion and
   externally supplied inference are required before feeding PLN results into
   posterior updates. There are no hard-coded Jaguar domain rules in production.

## Deliberate limitations

The conservative extractor is a lexical/clause baseline, not a dependency parser
or a coreference resolver. The optional spaCy adapter preserves source clauses
and unresolved qualifier scope; parsing alone does not establish a fact. The
current worker revisits preceding mentions inside the bounded context. Long-term
episodic selection, semantic coreference, production ontology import, calibrated
information-gain estimation and large-scale concept lifecycle policy require
further integration and experiments. Unknown clusters are proposals, never
automatically accepted concepts. Full Omega regression cannot be claimed from
this Iter checkout.

## Primary references checked

- [Transformers token offsets](https://huggingface.co/docs/transformers/main_classes/tokenizer)
- [Transformers hidden-state outputs](https://huggingface.co/docs/transformers/main_classes/output)
- [Late Chunking](https://arxiv.org/abs/2409.04701)
- [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987)

These motivate experiments; none demonstrates that this implementation improves
semantic perception. Training, calibration and evaluation must remain separate.
