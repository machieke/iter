# Iter

Iter is a persistent tool-using agent. `iter.metta` runs its main loop under
MeTTa/PeTTa, `utils.metta` provides runtime helpers, and `utils.py` bridges model
calls and dynamically loaded Python plugins. Channels live in `channels/`, tools
in `tools/`, and context transformations in `transformations/`.

## Experimental semantic perception

The optional `perception/` package implements the first experimental integration
of [the semantic perception specification](omega-semantic-perception-spec.md).
It captures source messages, extracts overlapping spans, runs contextual
encoders, retrieves competing concepts, and checkpoints revisable hypotheses.
It also provides alignment training, a transformation registry and evaluation
utilities. The full specification's research acceptance criteria remain open.

Perception is **disabled unless `ITER_SEMANTIC_CONFIG` is set**. Existing channel
return values and the default persistent loop are preserved. A separate worker
handles expensive computation, and a transformation makes available results
visible to Iter on subsequent cycles. Cycle 10's additional `atomspace.cycle10`
opt-in connects native contextual atoms to ordinary cognition; its real main-loop
checks use a local scripted model transport. Full semantic quality and calibration
remain unresolved.

Cycle 11's `atomspace.cycle11` opt-in adds native events, named roles and scoped
revision. Its fresh suite passes 304 tests. Argument extraction and contextual
encoding show component gains; identity, relation coverage and cross-model
alignment remain below the locked research gates.

Cycle 12's `atomspace.cycle12` opt-in separates high-recall native occurrence
registration from bounded, resumable interpretation. The fresh suite passes 330
tests. Mention recall rises from 46.9% to 88.5% and tentative identity pair F1 from
5.0% to 17.4% on new component cohorts. Precision remains low, relation discovery
does not improve, and independent semantic quality/calibration gates remain open.

- [Setup, configuration, interfaces and demo](docs/semantic-perception/usage.md)
- [Architecture and repository integration decisions](docs/semantic-perception/architecture.md)
- [Work-package status and remaining acceptance criteria](docs/semantic-perception/status.md)
- [Initial three-model smoke results and limitations](docs/semantic-perception/results.md)
- [Cycle 2: contextual evidence, calibration and alignment quality](docs/semantic-perception/cycle-2-results.md)
- [Cycle 3: full-width transfer, 50k training and grounding limits](docs/semantic-perception/cycle-3-results.md)
- [Cycle 4: native 1024D/2560D transfer, contextual evidence and grounding limits](docs/semantic-perception/cycle-4-results.md)
- [Cycle 4 work packages and gates](docs/semantic-perception/cycle-4-package-matrix.md) · [Protocol](docs/semantic-perception/cycle-4-protocol.md) · [Reproduction](docs/semantic-perception/cycle-4-reproduction.md)
- [Cycle 7: spectral alignment, contextual evidence and calibrated-grounding limits](docs/semantic-perception/cycle-7-results.md)
- [Cycle 7 work packages and gates](docs/semantic-perception/cycle-7-package-matrix.md) · [Protocol](docs/semantic-perception/cycle-7-protocol.md) · [Reproduction](docs/semantic-perception/cycle-7-reproduction.md)
- [Cycle 9: actual contextual AtomSpace, Late Chunking and semantic-quality limits](docs/semantic-perception/cycle-9-results.md)
- [Cycle 9 atom contract](docs/semantic-perception/cycle-9-atom-contract.md) · [Work packages](docs/semantic-perception/cycle-9-package-matrix.md) · [Reproduction and opt-in setup](docs/semantic-perception/cycle-9-reproduction.md)
- [Cycle 10: integrated contextual cognition, relationship grounding and transfer quality](docs/semantic-perception/cycle-10-results.md)
- [Cycle 10 contracts and audit](docs/semantic-perception/cycle-10-architecture-audit.md) · [Work packages and environment](docs/semantic-perception/cycle-10-package-matrix.md) · [Reproduction and opt-in setup](docs/semantic-perception/cycle-10-reproduction.md)
- [Cycle 11: compositional atoms, contextual identity and component quality](docs/semantic-perception/cycle-11-results.md)
- [Cycle 11 native contract](docs/semantic-perception/cycle-11-atom-contract.md) · [Work packages and limits](docs/semantic-perception/cycle-11-package-matrix.md) · [Reproduction and opt-in setup](docs/semantic-perception/cycle-11-reproduction.md)
- [Cycle 12: high-recall registration and lazy native grounding](docs/semantic-perception/cycle-12-results.md)
- [Cycle 12 native contract](docs/semantic-perception/cycle-12-atom-contract.md) · [Work packages and limits](docs/semantic-perception/cycle-12-package-matrix.md) · [Reproduction and opt-in setup](docs/semantic-perception/cycle-12-reproduction.md)
- [Cycle 17: bounded execution and reversible contextual memory](docs/semantic-perception/cycle-17-results.md)
- [Cycle 17 native contract](docs/semantic-perception/cycle-17-atom-contract.md) · [Work packages and gates](docs/semantic-perception/cycle-17-package-matrix.md) · [Reproduction](docs/semantic-perception/cycle-17-reproduction.md)
- [Cycle 18: answer completion and referent inventory limits](docs/semantic-perception/cycle-18-results.md)
- [Cycle 18 native contract](docs/semantic-perception/cycle-18-atom-contract.md) · [Work packages and gates](docs/semantic-perception/cycle-18-package-matrix.md) · [Reproduction](docs/semantic-perception/cycle-18-reproduction.md)
- [Cycle 19: native reference resolution and bounded contextual delivery](docs/semantic-perception/cycle-19-results.md)
- [Cycle 19 native contract](docs/semantic-perception/cycle-19-atom-contract.md) · [Work packages and gates](docs/semantic-perception/cycle-19-package-matrix.md) · [Reproduction](docs/semantic-perception/cycle-19-reproduction.md)

Run the optional tests in a separate environment:

```bash
uv venv --python 3.11 .venv-semantic
uv pip install --python .venv-semantic/bin/python -r requirements-semantic.txt
.venv-semantic/bin/python -m pytest -q tests
```

The lightweight ingestion hooks use only the standard library and remain
compatible with Iter's Python 3.8 interpreter. The optional worker and model
experiments were validated with Python 3.11. No hosted inference API is needed
for the offline tests or the native-model smoke benchmark.
