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

Perception is **disabled unless `ITER_SEMANTIC_CONFIG` is set**. It does not
change the existing model, prompt, channel return values or MeTTa loop. A
separate worker handles expensive computation, and a transformation makes
available results visible to Iter on subsequent cycles.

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
