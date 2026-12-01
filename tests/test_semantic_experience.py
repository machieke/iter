import json

import numpy as np
import pytest

from perception.contracts import UNKNOWN, Concept
from perception.experience import ExperientialConceptMemory, LabeledExperience


def observation(identifier, vector, reliability=1.0, **kwargs):
    return LabeledExperience(
        identifier,
        "sense:a",
        "space",
        vector,
        "source:" + identifier,
        reliability,
        "context:" + identifier,
        "annotator:training",
        **kwargs,
    )


def test_experience_poison_withdrawal_versions_and_restart():
    memory = ExperientialConceptMemory([Concept("sense:a", ["bank"])])
    good = observation("good", [1.0, 0.0])
    poison = observation("poison", [-1.0, 0.0], 0.1)
    memory.add_experience(good)
    memory.add_experience(poison)
    current = memory.concepts["sense:a"]
    assert current.version == 3 and current.aliases == ["bank"]
    assert current.semantic_prototypes[0].vector[0] > 0
    assert current.confidence_metadata["experiential_prototypes"][0]["sources"] == 2
    memory = ExperientialConceptMemory.restore(
        json.loads(json.dumps(memory.snapshot()))
    )
    memory.withdraw("poison", "training label audit found an error")
    assert memory.concepts["sense:a"].version == 4
    np.testing.assert_array_equal(
        memory.concepts["sense:a"].semantic_prototypes[0].vector, [1.0, 0.0]
    )
    before = memory.snapshot()
    memory.add_experience(poison)
    memory.withdraw("poison", "another request")
    assert memory.snapshot() == before
    assert len(memory.versions["sense:a"]) == 4
    with pytest.raises(ValueError):
        memory.add_experience(observation("good", [0.0, 1.0]))


def test_conflicting_zero_centroid_is_not_a_valid_prototype():
    memory = ExperientialConceptMemory([Concept("sense:a", ["bank"])])
    memory.add_experience(observation("one", [1.0, 0.0]))
    memory.add_experience(observation("two", [-1.0, 0.0]))
    assert not memory.concepts["sense:a"].semantic_prototypes
    assert (
        memory.concepts["sense:a"].confidence_metadata["experiential_prototypes"][0][
            "status"
        ]
        == "CONFLICT_ZERO_RESULTANT"
    )
    with pytest.raises(ValueError):
        LabeledExperience(
            "unknown", UNKNOWN, "space", [1.0], "s", 1.0, "hash", "unlabeled"
        )
    with pytest.raises(ValueError):
        memory.add_experience(
            LabeledExperience(
                "new", "new-concept", "space", [1.0], "s", 1.0, "hash", "label"
            )
        )


def test_supervised_and_weak_tracks_and_spaces_remain_separate():
    memory = ExperientialConceptMemory([Concept("sense:a", ["bank"])])
    memory.add_experience(observation("one", [1.0, 0.0]))
    memory.add_experience(
        observation("two", [0.0, 1.0], supervision="weakly-supervised")
    )
    assert len(memory.concepts["sense:a"].semantic_prototypes) == 2
    with pytest.raises(ValueError):
        memory.add_experience(observation("wrong-width", [1.0]))
