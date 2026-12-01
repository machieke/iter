"""Authored smoke fixtures, not a representative scientific evaluation corpus.

Each expression and its concept IDs belong to one split. Definitions form the
retrieval inventory, including held-out identities; they are not alignment pairs.
No production code imports these domain examples.
"""

ENTRIES = [
    (
        "bank",
        "train",
        "finance-geography",
        [
            (
                "finance",
                "A bank accepts deposits and lends money.",
                "The bank approved the business loan.",
                "She deposited her salary at the bank.",
            ),
            (
                "river",
                "A bank is the land along the edge of a river.",
                "The river flooded its bank after the storm.",
                "We sat on the grassy bank beside the stream.",
            ),
        ],
    ),
    (
        "bat",
        "train",
        "sport-zoology",
        [
            (
                "animal",
                "A bat is a flying mammal active at night.",
                "The bat flew out of the cave at dusk.",
                "A bat hunted insects with echolocation.",
            ),
            (
                "equipment",
                "A bat is sporting equipment used to hit a ball.",
                "The player swung the bat at the baseball.",
                "She gripped the wooden bat before taking a swing.",
            ),
        ],
    ),
    (
        "bass",
        "train",
        "music-fishing",
        [
            (
                "fish",
                "A bass is a fish living in fresh or salt water.",
                "The angler caught a bass in the lake.",
                "A bass swallowed the lure beneath the water.",
            ),
            (
                "instrument",
                "A bass is a musical instrument producing low notes.",
                "The musician tuned the bass before the concert.",
                "He played the bass through an amplifier.",
            ),
        ],
    ),
    (
        "crane",
        "train",
        "construction-ornithology",
        [
            (
                "bird",
                "A crane is a tall bird with long legs and a long neck.",
                "The crane spread its wings over the marsh.",
                "A crane nested among the wetland reeds.",
            ),
            (
                "machine",
                "A crane is a machine used to lift heavy loads.",
                "The crane lifted steel beams onto the building.",
                "The operator lowered the crane hook to the load.",
            ),
        ],
    ),
    (
        "seal",
        "train",
        "marine-packaging",
        [
            (
                "animal",
                "A seal is a marine mammal with flippers.",
                "The seal swam through the cold ocean.",
                "A seal rested on the rocks after catching fish.",
            ),
            (
                "closure",
                "A seal is a closure that prevents fluid or air escaping.",
                "The rubber seal stopped water leaking from the pipe.",
                "The jar stayed airtight because its seal was intact.",
            ),
        ],
    ),
    (
        "spring",
        "train",
        "seasons-mechanics",
        [
            (
                "season",
                "Spring is the season following winter.",
                "Flowers bloomed in the warm spring.",
                "Snow melted as spring arrived in the valley.",
            ),
            (
                "coil",
                "A spring is an elastic coil that stores mechanical energy.",
                "The compressed spring pushed the latch open.",
                "A metal spring returned the button to its original position.",
            ),
        ],
    ),
    (
        "mouse",
        "calibration",
        "rodents-computing",
        [
            (
                "animal",
                "A mouse is a small rodent with a long tail.",
                "The mouse nibbled grain in the barn.",
                "A mouse hid from the owl in a hole.",
            ),
            (
                "device",
                "A mouse is a hand-operated computer pointing device.",
                "She clicked the mouse to open the document.",
                "The wireless mouse moved the cursor across the screen.",
            ),
        ],
    ),
    (
        "port",
        "calibration",
        "shipping-networking",
        [
            (
                "harbor",
                "A port is a harbor where ships load and unload cargo.",
                "The ship unloaded containers at the port.",
                "Fishing boats returned to the port before the storm.",
            ),
            (
                "network",
                "A port is a numbered communication endpoint in a computer network.",
                "The firewall blocked the port used by the server.",
                "The application listened on port 8080 for network traffic.",
            ),
        ],
    ),
    (
        "mole",
        "calibration",
        "burrowing-chemistry",
        [
            (
                "animal",
                "A mole is a small mammal that digs underground tunnels.",
                "The mole dug beneath the garden with its claws.",
                "A mole pushed loose soil up from its tunnel.",
            ),
            (
                "unit",
                "A mole is a unit measuring an amount of chemical substance.",
                "The chemist measured one mole of sodium chloride.",
                "Each mole contained Avogadro's number of particles.",
            ),
        ],
    ),
    (
        "Jaguar",
        "evaluation",
        "cats-automobiles",
        [
            (
                "animal",
                "A jaguar is a large spotted wild cat of the Americas.",
                "The Jaguar stalked prey through the rainforest.",
                "A Jaguar climbed a tree with its spotted cub nearby.",
            ),
            (
                "vehicle",
                "A Jaguar is a motor vehicle with wheels and an engine.",
                "The Jaguar needs maintenance because its engine is overheating.",
                "The mechanic replaced the brakes on the Jaguar.",
            ),
        ],
    ),
    (
        "python",
        "evaluation",
        "reptiles-programming",
        [
            (
                "snake",
                "A python is a large nonvenomous constricting snake.",
                "The python coiled around a branch in the jungle.",
                "A python swallowed its prey after constricting it.",
            ),
            (
                "language",
                "Python is a programming language used to write computer software.",
                "The developer used python to parse a JSON file.",
                "The script ran in python and printed a list.",
            ),
        ],
    ),
    (
        "pitch",
        "evaluation",
        "sound-sport",
        [
            (
                "sound",
                "Pitch is the perceived frequency of a musical sound.",
                "The singer raised the pitch of the note.",
                "The tuning fork produced a steady pitch.",
            ),
            (
                "throw",
                "A pitch is a throw of a ball toward a batter.",
                "The batter missed the fast pitch over the plate.",
                "The pitcher delivered a curved pitch to the catcher.",
            ),
        ],
    ),
]


def build_corpus():
    rows, inventory = [], []
    for expression, split, domain, senses in ENTRIES:
        for sense, definition, *sentences in senses:
            concept = expression.casefold() + ":" + sense
            inventory.append(
                {
                    "concept_id": concept,
                    "aliases": [expression],
                    "definitions": [definition],
                    "lifecycle_state": "SEEDED",
                    "evidence_references": ["authored-smoke-fixture"],
                }
            )
            for index, text in enumerate(sentences):
                rows.append(
                    {
                        "id": concept + ":" + str(index),
                        "split": split,
                        "text": text,
                        "expression": expression,
                        "concept_id": concept,
                        "label": concept,
                        "template_id": concept + ":template:" + str(index),
                        "domain": domain,
                    }
                )
        rows.append(
            {
                "id": expression.casefold() + ":unclear",
                "split": split,
                "text": "Someone mentioned the "
                + expression
                + ", without any explanation.",
                "expression": expression,
                "concept_id": expression.casefold() + ":unknown",
                "label": "__unknown__",
                "template_id": expression.casefold() + ":unclear",
                "domain": domain,
            }
        )
    return rows, inventory
