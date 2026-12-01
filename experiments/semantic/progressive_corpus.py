"""Fresh authored diagnostic sequences for cycle 2. Not a natural-language benchmark.

Each entry: expression, split, two inventory senses (definition, two clues), and
one withheld-sense clue. Labels never enter encoders or calibration features.
"""

from perception.contracts import UNKNOWN, Message, record

ENTRIES = [
    (
        "cricket",
        "calibration",
        [
            (
                "insect",
                "A cricket is an insect that chirps and jumps.",
                "It chirps loudly after sunset.",
                "Its six legs and antennae are visible in the grass.",
            ),
            (
                "sport",
                "Cricket is a team sport played with a bat, ball and wickets.",
                "The players scored runs during an innings.",
                "The batsman defended the wicket from the bowler.",
            ),
        ],
        "Here Cricket names a mobile phone carrier. The customer renewed a cellular data plan.",
    ),
    (
        "organ",
        "calibration",
        [
            (
                "body",
                "An organ is a body structure with a specific biological function.",
                "The surgeon examined damaged tissue.",
                "Blood vessels supply this part of the patient's body.",
            ),
            (
                "instrument",
                "An organ is a keyboard musical instrument with pipes.",
                "The musician pressed keys during the service.",
                "Air flowed through the tall pipes to produce musical notes.",
            ),
        ],
        "Here organ means a newspaper expressing a political party's views, not body tissue or an instrument.",
    ),
    (
        "club",
        "calibration",
        [
            (
                "association",
                "A club is an association of people with a shared interest.",
                "Members paid annual subscriptions.",
                "The committee organized meetings for its members.",
            ),
            (
                "weapon",
                "A club is a heavy stick used as a weapon.",
                "The guard swung a heavy piece of wood.",
                "The thick wooden stick struck the shield.",
            ),
        ],
        "Here club is the black three-leaf suit symbol on a playing card.",
    ),
    (
        "trunk",
        "calibration",
        [
            (
                "tree",
                "A trunk is the main woody stem of a tree.",
                "Bark covered its tall upright surface.",
                "Branches grew from this central part of the tree.",
            ),
            (
                "luggage",
                "A trunk is a large rigid box used as luggage.",
                "The traveler packed clothing inside it.",
                "The hinged lid closed over a suitcase-sized storage box.",
            ),
        ],
        "Here trunk means an elephant's flexible nose, used to suck up water.",
    ),
    (
        "palm",
        "evaluation",
        [
            (
                "hand",
                "A palm is the inner surface of a human hand.",
                "She held it facing upward below her fingers.",
                "The creases on her open hand were visible.",
            ),
            (
                "tree",
                "A palm is a tropical tree with a crown of large leaves.",
                "Long green fronds swayed above the beach.",
                "Coconuts grew beneath the leaves at the top of the tree.",
            ),
        ],
        "Here palm is a verb: the magician secretly conceals a coin in his hand.",
    ),
    (
        "bark",
        "evaluation",
        [
            (
                "sound",
                "A bark is the short sharp sound made by a dog.",
                "The dog made a sharp sound at the gate.",
                "The noise came from the terrier's mouth.",
            ),
            (
                "covering",
                "Bark is the protective outer covering of a tree.",
                "The rough surface peeled off the branch.",
                "The tree's outer protective layer was thick and brown.",
            ),
        ],
        "Here bark means a sailing vessel with three masts, sailing across the harbor.",
    ),
    (
        "match",
        "evaluation",
        [
            (
                "contest",
                "A match is a sporting contest between opposing players or teams.",
                "The teams competed for ninety minutes.",
                "The referee recorded the final score of the contest.",
            ),
            (
                "firestick",
                "A match is a small stick that ignites when struck.",
                "She struck the small stick against a rough strip.",
                "A flame appeared on the tip and lit the candle.",
            ),
        ],
        "Here match means a compatible counterpart: this fabric is an exact color match for the curtains.",
    ),
    (
        "sole",
        "evaluation",
        [
            (
                "foot",
                "A sole is the underside of a foot.",
                "The bottom of his foot pressed against the ground.",
                "He had a blister beneath the arch of his foot.",
            ),
            (
                "fish",
                "A sole is a flatfish that lives on the seabed.",
                "The flat fish rested on the sandy seabed.",
                "The fisherman caught it and the chef cooked its fillets.",
            ),
        ],
        "Here sole is an adjective meaning exclusive: she is the sole owner of the business.",
    ),
    (
        "date",
        "evaluation",
        [
            (
                "calendar",
                "A date is a particular day identified on a calendar.",
                "The calendar displayed a day, month and year.",
                "The document was marked 14 June 2025.",
            ),
            (
                "fruit",
                "A date is a sweet brown fruit containing a hard seed.",
                "She ate the sweet brown fruit.",
                "There was a single hard seed inside the sticky flesh.",
            ),
        ],
        "Here date refers to a person accompanying someone romantically: his date arrived for dinner.",
    ),
    (
        "fan",
        "evaluation",
        [
            (
                "device",
                "A fan is a device with rotating blades that moves air.",
                "The spinning blades moved cool air across the room.",
                "An electric motor turned the rotor inside its protective grille.",
            ),
            (
                "supporter",
                "A fan is a person who enthusiastically supports a performer or team.",
                "The admirer cheered for the singer.",
                "She collected the performer's albums and attended every concert.",
            ),
        ],
        "Here fan is a verb meaning spread out: fan the playing cards into a semicircle.",
    ),
    (
        "jam",
        "evaluation",
        [
            (
                "preserve",
                "Jam is a sweet spread made by cooking fruit with sugar.",
                "The sweet strawberry mixture was spread on toast.",
                "The jar contained cooked fruit preserved with sugar.",
            ),
            (
                "traffic",
                "A jam is a congested line of vehicles unable to move freely.",
                "Cars were backed up along the highway.",
                "Drivers sat in stationary traffic for an hour.",
            ),
        ],
        "Here jam means an informal improvised musical session with several musicians.",
    ),
    (
        "draft",
        "evaluation",
        [
            (
                "text",
                "A draft is a preliminary version of a written document.",
                "The author revised the unfinished manuscript.",
                "The editor suggested changes before publication.",
            ),
            (
                "air",
                "A draft is a current of air flowing through an opening.",
                "Cold air entered through the gap under the door.",
                "The moving air made the curtain flutter.",
            ),
        ],
        "Here draft means compulsory recruitment for military service.",
    ),
]


def build_progressive_corpus():
    rows, inventory = [], []
    for expression, split, senses, withheld in ENTRIES:
        concepts = [expression + ":" + sense[0] for sense in senses]
        for concept, (_, definition, _, _) in zip(concepts, senses):
            inventory.append(
                {
                    "concept_id": concept,
                    "aliases": [expression],
                    "definitions": [definition],
                    "lifecycle_state": "SEEDED",
                    "evidence_references": ["cycle-2-authored-definition"],
                }
            )
        ambiguous = {concept: 0.5 for concept in concepts}
        opening = (
            "Please consider the word " + expression + "."
            if split == "calibration"
            else "Someone referred to the " + expression + "."
        )
        for index, (_, _, clue1, clue2) in enumerate(senses):
            sequence = expression + ":" + str(index)

            def msg(suffix, text, provenance=None):
                return Message(
                    sequence + ":" + suffix,
                    "fixture",
                    "authored-source",
                    "2026-12-01T00:00:00Z",
                    text,
                    sequence,
                    provenance or {},
                )

            initial = msg("mention", opening)
            first = msg("clue-1", clue1)
            second = msg("clue-2", clue2)
            repeat = msg("repeat", clue2, {"repeats_message_id": second.message_id})
            other = senses[1 - index]
            conflict = msg(
                "conflict",
                "Another account says: "
                + other[2]
                + " We cannot tell which account is right.",
            )
            correction = msg(
                "correction",
                "Correction: the earlier description was mistaken. " + other[3],
            )
            negated = msg(
                "negated",
                "It is not the case that "
                + other[2][0].lower()
                + other[2][1:]
                + " Instead, "
                + clue1[0].lower()
                + clue1[1:],
            )
            stages = [
                ("ambiguous", [initial], ambiguous),
                ("first_clue", [initial, first], {concepts[index]: 1.0}),
                ("additional_clue", [initial, first, second], {concepts[index]: 1.0}),
                ("repeat", [initial, first, second, repeat], {concepts[index]: 1.0}),
                ("conflict", [initial, first, second, conflict], ambiguous),
                (
                    "correction",
                    [initial, first, second, conflict, correction],
                    {concepts[1 - index]: 1.0},
                ),
                ("negated_contrast", [initial, negated], {concepts[index]: 1.0}),
            ]
            for stage, messages, target in stages:
                rows.append(
                    {
                        "id": sequence + ":" + stage,
                        "sequence_id": sequence,
                        "expression": expression,
                        "split": split,
                        "stage": stage,
                        "messages": [record(m) for m in messages],
                        "target": target,
                        "candidate_ids": concepts,
                        "target_message_id": initial.message_id,
                        "target_start": opening.index(expression),
                        "target_end": opening.index(expression) + len(expression),
                    }
                )
        sequence = expression + ":novel"
        initial = Message(
            sequence + ":mention",
            "fixture",
            "authored-source",
            "2026-12-01T00:00:00Z",
            opening,
            sequence,
        )
        clue = Message(
            sequence + ":clue",
            "fixture",
            "authored-source",
            "2026-12-01T00:00:00Z",
            withheld,
            sequence,
        )
        rows.append(
            {
                "id": sequence,
                "sequence_id": sequence,
                "expression": expression,
                "split": split,
                "stage": "withheld_sense",
                "messages": [record(initial), record(clue)],
                "target": {UNKNOWN: 1.0},
                "candidate_ids": concepts,
                "target_message_id": initial.message_id,
                "target_start": opening.index(expression),
                "target_end": opening.index(expression) + len(expression),
            }
        )
    return rows, inventory
