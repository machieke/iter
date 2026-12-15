"""Authored engineering examples. No independent annotation claims."""

from perception.atomspace import identity


def event(mid, text, trigger, kind, roles, **scope):
    at = text.index(trigger)
    default = dict(
        polarity="POSITIVE",
        modality="ASSERTED",
        attribution="DIRECT",
        quotation="UNQUOTED",
        time="UNKNOWN",
        resolution="SOURCE_QUALIFIED_INTERPRETATION",
        schema_status="DECLARED_LITERAL_FRAME",
        current=True,
        evidence_active=True,
    )
    default.update(scope)
    positions = {}
    bindings = []
    for role, word, *detail in roles:
        extra = detail[0] if detail else {}
        start = (
            -1
            if word == "UNKNOWN"
            else text.rfind(word)
            if extra.get("last")
            else text.index(word)
        )
        position = positions.get(role, 0)
        positions[role] = position + 1
        antecedents = []
        if "antecedent" in extra:
            am, atxt, aword = extra["antecedent"]
            apos = atxt.index(aword)
            antecedents = [[am, [[apos, apos + len(aword)]]]]
        missing = word == "UNKNOWN"
        bindings.append(
            dict(
                role=role,
                position=position,
                observed=[] if missing else [[mid, [[start, start + len(word)]]]],
                antecedents=antecedents,
                status="MISSING_PARTICIPANT"
                if missing
                else extra.get(
                    "status",
                    "SUPPORTED_CONTEXTUAL_REFERENCE"
                    if antecedents
                    else "LOCAL_PARTICIPANT",
                ),
            )
        )
    return dict(
        event=identity(
            "event-v1",
            mid,
            identity("occurrence", mid, [[at, at + len(trigger)]]),
            kind,
        ),
        message=mid,
        predicate="predicate:" + kind,
        bindings=bindings,
        **default,
    )


def development():
    specs = [
        (
            "direction",
            "Mira repaired the pump.",
            [("repaired", "repair", [("agent", "Mira"), ("patient", "pump")], {})],
        ),
        (
            "reverse",
            "The pump repaired Mira.",
            [("repaired", "repair", [("agent", "pump"), ("patient", "Mira")], {})],
        ),
        (
            "shared",
            "Mira repaired and inspected the pump.",
            [
                (v, k, [("agent", "Mira"), ("patient", "pump")], {})
                for v, k in [("repaired", "repair"), ("inspected", "inspect")]
            ],
        ),
        (
            "different",
            "Mira repaired the pump and inspected the engine.",
            [
                ("repaired", "repair", [("agent", "Mira"), ("patient", "pump")], {}),
                (
                    "inspected",
                    "inspect",
                    [("agent", "Mira"), ("patient", "engine")],
                    {},
                ),
            ],
        ),
        (
            "passive",
            "The pump was repaired by Mira.",
            [("repaired", "repair", [("agent", "Mira"), ("patient", "pump")], {})],
        ),
        (
            "coordination",
            "Mira and Leo repaired the pump.",
            [
                (
                    "repaired",
                    "repair",
                    [("agent", "Mira"), ("agent", "Leo"), ("patient", "pump")],
                    {},
                )
            ],
        ),
        (
            "negative",
            "Mira did not repair the pump.",
            [
                (
                    "repair",
                    "repair",
                    [("agent", "Mira"), ("patient", "pump")],
                    dict(polarity="NEGATIVE"),
                )
            ],
        ),
        (
            "hypothetical",
            "Mira might repair the pump.",
            [
                (
                    "repair",
                    "repair",
                    [("agent", "Mira"), ("patient", "pump")],
                    dict(modality="POSSIBLE"),
                )
            ],
        ),
        (
            "quotation",
            'Mira said "Leo repaired the pump."',
            [
                (
                    "repaired",
                    "repair",
                    [("agent", "Leo"), ("patient", "pump")],
                    dict(attribution="REPORTED", quotation="QUOTED"),
                )
            ],
        ),
        (
            "ordinary",
            "The mechanic repaired the engine. The engine overheated.",
            [
                (
                    "repaired",
                    "repair",
                    [("agent", "mechanic"), ("patient", "engine")],
                    {},
                ),
                (
                    "overheated",
                    "overheat",
                    [("participant", "engine", dict(last=True))],
                    {},
                ),
            ],
        ),
    ]
    text = "Alice inspected the engine. She repaired the pump."
    specs.append(
        (
            "reference",
            text,
            [
                (
                    "inspected",
                    "inspect",
                    [("agent", "Alice"), ("patient", "engine")],
                    {},
                ),
                (
                    "repaired",
                    "repair",
                    [
                        (
                            "agent",
                            "She",
                            dict(antecedent=("dev-reference", text, "Alice")),
                        ),
                        ("patient", "pump"),
                    ],
                    {},
                ),
            ],
        )
    )
    text = "Mira and Lena inspected the engine. She repaired the pump."
    specs.append(
        (
            "ambiguous",
            text,
            [
                (
                    "inspected",
                    "inspect",
                    [("agent", "Mira"), ("agent", "Lena"), ("patient", "engine")],
                    {},
                ),
                (
                    "repaired",
                    "repair",
                    [
                        ("agent", "She", dict(status="UNRESOLVED_REFERENCE")),
                        ("patient", "pump"),
                    ],
                    dict(resolution="UNRESOLVED"),
                ),
            ],
        )
    )
    result = []
    for name, text, events in specs:
        mid = "dev-" + name
        result.append(
            dict(
                name=name,
                context=mid,
                messages=[dict(id=mid, text=text)],
                query={"predicates": ["predicate:repair"]}
                if name == "quotation"
                else {},
                expected=[event(mid, text, t, k, r, **s) for t, k, r, s in events],
            )
        )
    return qualify(result + additional_development())


def qualify(cases):
    from perception.contracts import Message
    from perception.registration_lattice import source_version

    for case in cases:
        sources = {
            item["id"]: Message(
                item["id"],
                "fixture",
                item.get("source", "alice"),
                f"2026-12-15T00:00:{seq:02}Z",
                item["text"],
                case["context"],
            )
            for seq, item in enumerate(case["messages"])
        }
        specs = [
            *case["expected"],
            *[s for item in case["messages"] for s in item.get("expected", [])],
        ]
        for spec in specs:
            message = sources[spec["message"]]
            spec.update(
                context=case["context"],
                source_id=message.source_id,
                source_version=source_version(message),
                profile_matches=True,
            )
    return cases


def additional_development():
    cases = []

    def single(name, text, specs, query=None):
        mid = "dev-" + name
        cases.append(
            dict(
                name=name,
                context=mid,
                messages=[dict(id=mid, text=text)],
                query=query or {},
                expected=[event(mid, text, t, k, r, **s) for t, k, r, s in specs],
            )
        )

    single(
        "event",
        "Mira repaired the pump. Leo inspected the engine.",
        [
            ("repaired", "repair", [("agent", "Mira"), ("patient", "pump")], {}),
            ("inspected", "inspect", [("agent", "Leo"), ("patient", "engine")], {}),
        ],
    )
    single(
        "ambiguity-original",
        "Mira and Lena inspected the pump.",
        [
            (
                "inspected",
                "inspect",
                [("agent", "Mira"), ("agent", "Lena"), ("patient", "pump")],
                {},
            )
        ],
    )
    for mode in ["unresolved-prefix-original", "explicit-clarification-original"]:
        base = "dev-" + mode
        intro = "Mira and Lena inspected the pump."
        prefix = "She repaired it."
        p = event(
            base + "-p",
            prefix,
            "repaired",
            "repair",
            [
                ("agent", "She", dict(status="UNRESOLVED_REFERENCE")),
                ("patient", "it", dict(status="UNRESOLVED_REFERENCE")),
            ],
            resolution="UNRESOLVED",
        )
        messages = [
            dict(id=base + "-i", text=intro, expected=[]),
            dict(id=base + "-p", text=prefix, expected=[p]),
        ]
        wanted = [p]
        if mode == "explicit-clarification-original":
            text = "Mira repaired the pump."
            wanted = [
                event(
                    base + "-c",
                    text,
                    "repaired",
                    "repair",
                    [("agent", "Mira"), ("patient", "pump")],
                )
            ]
            messages.append(
                dict(
                    id=base + "-c",
                    text=text,
                    provenance=dict(withdraws_message_id=base + "-p"),
                    expected=wanted,
                )
            )
        cases.append(
            dict(
                name=mode,
                context=base,
                messages=messages,
                query=dict(predicates=["predicate:repair"]),
                expected=wanted,
            )
        )
    base = "dev-authorized-correction"
    old = "The mechanic repaired the engine. The engine overheated."
    new = "The mechanic inspected the engine."
    before = [
        event(
            base + "-o",
            old,
            "repaired",
            "repair",
            [("agent", "mechanic"), ("patient", "engine")],
        ),
        event(
            base + "-o",
            old,
            "overheated",
            "overheat",
            [("participant", "engine", dict(last=True))],
        ),
    ]
    after = [
        event(
            base + "-n",
            new,
            "inspected",
            "inspect",
            [("agent", "mechanic"), ("patient", "engine")],
        )
    ]
    cases.append(
        dict(
            name="authorized-correction",
            context=base,
            query={},
            expected=after,
            messages=[
                dict(id=base + "-o", text=old, expected=before),
                dict(
                    id=base + "-n",
                    text=new,
                    expected=after,
                    provenance=dict(withdraws_message_id=base + "-o"),
                ),
            ],
        )
    )
    single(
        "required-missing",
        "Mira repaired.",
        [
            (
                "repaired",
                "repair",
                [("agent", "Mira"), ("patient", "UNKNOWN")],
                dict(resolution="UNRESOLVED"),
            )
        ],
    )
    single(
        "optional-missing",
        "The engine overheated.",
        [("overheated", "overheat", [("participant", "engine")], {})],
    )
    single(
        "unmapped",
        "Mira danced.",
        [
            (
                "danced",
                "dance",
                [("agent", "Mira")],
                dict(schema_status="UNMAPPED_SCHEMA"),
            )
        ],
    )
    cases[-1]["expected"][0]["predicate"] = "predicate:" + identity(
        "scoped-event-type", "dev-unmapped", "dance", ["agent"], ""
    )
    single(
        "nonidentity",
        "Alice inspected the engine. A different woman repaired the pump.",
        [
            ("inspected", "inspect", [("agent", "Alice"), ("patient", "engine")], {}),
            ("repaired", "repair", [("agent", "woman"), ("patient", "pump")], {}),
        ],
    )
    single(
        "quoted-reference",
        'Alice inspected the engine. Mira said "She repaired the pump."',
        [
            ("inspected", "inspect", [("agent", "Alice"), ("patient", "engine")], {}),
            (
                "repaired",
                "repair",
                [
                    ("agent", "She", dict(status="UNRESOLVED_REFERENCE")),
                    ("patient", "pump"),
                ],
                dict(
                    resolution="UNRESOLVED", attribution="REPORTED", quotation="QUOTED"
                ),
            ),
        ],
        query=dict(predicates=["predicate:inspect", "predicate:repair"]),
    )
    base = "dev-changed-speaker"
    intro = "Alice inspected the engine."
    prefix = "She repaired the pump."
    wanted = [
        event(
            base + "-p",
            prefix,
            "repaired",
            "repair",
            [
                ("agent", "She", dict(status="UNRESOLVED_REFERENCE")),
                ("patient", "pump"),
            ],
            resolution="UNRESOLVED",
        )
    ]
    cases.append(
        dict(
            name="changed-speaker",
            context=base,
            query=dict(predicates=["predicate:repair"]),
            expected=wanted,
            messages=[
                dict(id=base + "-i", text=intro, expected=[]),
                dict(id=base + "-p", text=prefix, source="bob", expected=wanted),
            ],
        )
    )
    base = "dev-reference-clarification"
    intro = "Mira and Lena inspected the engine."
    prefix = "She repaired the pump."
    before = [
        event(
            base + "-p",
            prefix,
            "repaired",
            "repair",
            [
                ("agent", "She", dict(status="UNRESOLVED_REFERENCE")),
                ("patient", "pump"),
            ],
            resolution="UNRESOLVED",
        )
    ]
    after = [
        event(
            base + "-p",
            prefix,
            "repaired",
            "repair",
            [
                ("agent", "She", dict(antecedent=(base + "-i", intro, "Mira"))),
                ("patient", "pump"),
            ],
        )
    ]
    after[0]["message"] = base + "-c"
    cases.append(
        dict(
            name="reference-clarification",
            context=base,
            query=dict(predicates=["predicate:repair"]),
            expected=after,
            messages=[
                dict(id=base + "-i", text=intro, expected=[]),
                dict(id=base + "-p", text=prefix, expected=before),
                dict(id=base + "-c", text='By "she", I meant Mira.', expected=after),
            ],
        )
    )
    return cases


def sealed_variants():
    """Twelve authored variants, frozen before any acceptance execution."""
    cases = []

    def one(name, text, events, query=None):
        mid = "accept-" + name
        cases.append(
            dict(
                name="variant-" + name,
                context=mid,
                messages=[dict(id=mid, text=text)],
                query=query or {},
                expected=[event(mid, text, t, k, r, **s) for t, k, r, s in events],
            )
        )

    one(
        "passive",
        "The valve was inspected by Nia.",
        [("inspected", "inspect", [("agent", "Nia"), ("patient", "valve")], {})],
    )
    one(
        "sharing",
        "Owen inspected and repaired the valve.",
        [
            (v, k, [("agent", "Owen"), ("patient", "valve")], {})
            for v, k in [("inspected", "inspect"), ("repaired", "repair")]
        ],
    )
    one(
        "different",
        "Owen inspected the valve and repaired the motor.",
        [
            ("inspected", "inspect", [("agent", "Owen"), ("patient", "valve")], {}),
            ("repaired", "repair", [("agent", "Owen"), ("patient", "motor")], {}),
        ],
    )
    one(
        "collection",
        "Owen and Nia inspected the valve.",
        [
            (
                "inspected",
                "inspect",
                [("agent", "Owen"), ("agent", "Nia"), ("patient", "valve")],
                {},
            )
        ],
    )
    one(
        "required",
        "Owen inspected.",
        [
            (
                "inspected",
                "inspect",
                [("agent", "Owen"), ("patient", "UNKNOWN")],
                dict(resolution="UNRESOLVED"),
            )
        ],
    )
    one(
        "optional",
        "The motor overheated.",
        [("overheated", "overheat", [("participant", "motor")], {})],
    )
    one(
        "unmapped",
        "Nia danced.",
        [
            (
                "danced",
                "dance",
                [("agent", "Nia")],
                dict(schema_status="UNMAPPED_SCHEMA"),
            )
        ],
    )
    cases[-1]["expected"][0]["predicate"] = "predicate:" + identity(
        "scoped-event-type", "accept-unmapped", "dance", ["agent"], ""
    )
    text = "Nia inspected the motor. She repaired the valve."
    one(
        "reference",
        text,
        [
            ("inspected", "inspect", [("agent", "Nia"), ("patient", "motor")], {}),
            (
                "repaired",
                "repair",
                [
                    (
                        "agent",
                        "She",
                        dict(antecedent=("accept-reference", text, "Nia")),
                    ),
                    ("patient", "valve"),
                ],
                {},
            ),
        ],
    )
    one(
        "ambiguity",
        "Nia and Sara inspected the motor. She repaired the valve.",
        [
            (
                "inspected",
                "inspect",
                [("agent", "Nia"), ("agent", "Sara"), ("patient", "motor")],
                {},
            ),
            (
                "repaired",
                "repair",
                [
                    ("agent", "She", dict(status="UNRESOLVED_REFERENCE")),
                    ("patient", "valve"),
                ],
                dict(resolution="UNRESOLVED"),
            ),
        ],
    )
    one(
        "quotation",
        'Nia inspected the motor. Owen said "She repaired the valve."',
        [
            ("inspected", "inspect", [("agent", "Nia"), ("patient", "motor")], {}),
            (
                "repaired",
                "repair",
                [
                    ("agent", "She", dict(status="UNRESOLVED_REFERENCE")),
                    ("patient", "valve"),
                ],
                dict(
                    resolution="UNRESOLVED", attribution="REPORTED", quotation="QUOTED"
                ),
            ),
        ],
        query=dict(predicates=["predicate:inspect", "predicate:repair"]),
    )
    base = "accept-speaker"
    intro = "Nia inspected the motor."
    prefix = "She repaired the valve."
    wanted = [
        event(
            base + "-p",
            prefix,
            "repaired",
            "repair",
            [
                ("agent", "She", dict(status="UNRESOLVED_REFERENCE")),
                ("patient", "valve"),
            ],
            resolution="UNRESOLVED",
        )
    ]
    cases.append(
        dict(
            name="variant-speaker",
            context=base,
            query=dict(predicates=["predicate:repair"]),
            expected=wanted,
            messages=[
                dict(id=base + "-i", text=intro, expected=[]),
                dict(id=base + "-p", text=prefix, source="bob", expected=wanted),
            ],
        )
    )
    base = "accept-clarification"
    intro = "Nia and Sara inspected the motor."
    prefix = "She repaired the valve."
    before = [
        event(
            base + "-p",
            prefix,
            "repaired",
            "repair",
            [
                ("agent", "She", dict(status="UNRESOLVED_REFERENCE")),
                ("patient", "valve"),
            ],
            resolution="UNRESOLVED",
        )
    ]
    after = [
        event(
            base + "-p",
            prefix,
            "repaired",
            "repair",
            [
                ("agent", "She", dict(antecedent=(base + "-i", intro, "Sara"))),
                ("patient", "valve"),
            ],
        )
    ]
    after[0]["message"] = base + "-c"
    cases.append(
        dict(
            name="variant-clarification-withdrawal",
            context=base,
            query=dict(predicates=["predicate:repair"]),
            expected=[],
            messages=[
                dict(id=base + "-i", text=intro, expected=[]),
                dict(id=base + "-p", text=prefix, expected=before),
                dict(id=base + "-c", text='By "she", I meant Sara.', expected=after),
                dict(
                    id=base + "-w",
                    text="The valve overheated.",
                    expected=[],
                    provenance=dict(withdraws_message_id=base + "-c"),
                ),
            ],
        )
    )
    return qualify(cases)
