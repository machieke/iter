"""Read actual contextual atoms from the opt-in local PeTTa service."""

DESCRIPTION = "Query experimental contextual AtomSpace. action: status, claims, answers, frames, normalized, paths, history, occurrences, selected, unselected, query, evidence, attention, refine, or pln; payload: JSON object. answers returns complete source-qualified native event bindings, scope and active evidence. Claims are revisable observations, not verified facts. refine schedules bounded worker progress."


def run(action, payload):
    import json
    import os
    import time

    started = time.monotonic()

    from perception.atom_pipeline import AtomPipeline
    from perception.atom_service import AtomClient
    from perception.atomspace import variable
    from perception.integration import config_path, load_config

    config = load_config()
    if not config or not config.get("atomspace"):
        return "Contextual AtomSpace is disabled."
    options = json.loads(payload)
    if not isinstance(options, dict):
        raise ValueError("Expected a JSON object")
    if config.get("atomspace", {}).get("cycle14"):
        from perception.integrated_runtime import tool

        try:
            result = tool(config, action, options, started + 4.0)
        except (TimeoutError, ConnectionError) as error:
            result = dict(
                status="UNAVAILABLE_DEADLINE",
                semantic_complete=False,
                reason=str(error),
            )
        except OSError as error:
            result = dict(
                status="UNAVAILABLE_SERVICE_OR_CONFIGURATION",
                semantic_complete=False,
                reason=str(error),
            )
        except (ValueError, RuntimeError) as error:
            from perception.integrated_runtime import requested_id

            if not requested_id(config).startswith(
                (
                    "executed-profile-v16:",
                    "executed-profile-v17:",
                    "executed-profile-v18:",
                    "executed-profile-v19:",
                )
            ):
                raise
            result = dict(
                contract="native-answers-v16",
                status="QUERY_REJECTED",
                complete=False,
                reason=str(error)[:1000],
            )
        from perception.answer_transport import encoded, MAX_CHARS

        version16 = result.get("contract") == "native-answers-v16" or str(
            result.get("profile_id", "")
        ).startswith(
            (
                "executed-profile-v16:",
                "executed-profile-v17:",
                "executed-profile-v18:",
                "executed-profile-v19:",
            )
        )
        if not version16:
            return json.dumps(result, ensure_ascii=False)
        text = encoded(result)
        if len(text) > MAX_CHARS:
            return encoded(
                dict(
                    status="OVERSIZED_TOOL_RESPONSE",
                    complete=False,
                    reason="Use a bounded query or answer continuation",
                )
            )
        return text
    space = AtomClient(config_path(config, "atom_socket"))
    pipeline_class = AtomPipeline
    if config.get("atomspace", {}).get("cycle11"):
        from perception.composition import CompositionalPipeline

        pipeline_class = CompositionalPipeline
    if config.get("atomspace", {}).get("cycle12") or config.get("atomspace", {}).get(
        "cycle13"
    ):
        from perception.lazy_grounding import LazyPipeline

        pipeline_class = LazyPipeline
    if config.get("atomspace", {}).get("cycle13"):
        from perception.joint_grounding import JointPipeline

        pipeline_class = JointPipeline
    context = options.get(
        "conversation_id", os.getenv("ITER_CONVERSATION_ID", "iter-default")
    )
    page = {}
    if action == "status":
        result = space.stats()
    elif action == "claims":
        result = AtomPipeline(space).current_claims(context)
    elif action == "paths":
        result = pipeline_class(space).contextual_paths(context)
    elif action in {"frames", "normalized"}:
        from perception.composition import native_frames, normalized_graph

        result = (
            native_frames(space, context)
            if action == "frames"
            else normalized_graph(space, context)
        )
        # Preserve valid JSON inside the ordinary agent's 5,000-character tool cap.
        # Oversized single frames require a projected structural query.
        offset = max(0, int(options.get("offset", 0)))
        limit = max(
            1, min(64, int(options.get("limit", 1 if action == "frames" else 16)))
        )
        total = len(result)
        result = result[offset : offset + limit]
        while result and len(json.dumps(result, ensure_ascii=False)) > 3800:
            result.pop()
        page = dict(
            total=total,
            returned=len(result),
            next_offset=offset + len(result) if offset + len(result) < total else None,
            status="USE_PROJECTED_QUERY"
            if not result and offset < total
            else "BOUNDED_PAGE",
        )
    elif action in {"occurrences", "selected", "unselected"}:
        from perception.lazy_grounding import LazyPipeline

        message_id = options["message_id"]
        if not space.query(
            [
                "Message",
                message_id,
                context,
                variable("s"),
                variable("t"),
                variable("x"),
                variable("q"),
            ]
        ):
            raise ValueError("Message outside requested context")
        offset = max(0, int(options.get("offset", 0)))
        states = (
            pipeline_class
            if config.get("atomspace", {}).get("cycle13")
            else LazyPipeline
        )(space).state(message_id, 1024)
        if action in {"selected", "unselected"}:
            states = [
                r
                for r in states
                if (r.get("selected") == "SELECTED") == (action == "selected")
            ]
        result = states[offset : offset + min(16, max(1, int(options.get("limit", 4))))]
        while result and len(json.dumps(result, ensure_ascii=False)) > 3800:
            result.pop()
        page = dict(
            total=len(states),
            returned=len(result),
            next_offset=offset + len(result)
            if offset + len(result) < len(states)
            else None,
        )
    elif action == "history":
        result = space.query(
            [
                "Assertion",
                variable("id"),
                options["message_id"],
                *[variable(str(i)) for i in range(7)],
            ]
        )
    elif action == "query":
        result = space.query(
            options["pattern"],
            options.get("template"),
            min(1000, int(options.get("limit", 100))),
        )
    elif action == "pln":
        result = space.pln(context, options["event_id"])
    elif action == "evidence":
        result = space.query(
            [
                ",",
                [
                    "Message",
                    variable("m"),
                    context,
                    variable("s"),
                    variable("t"),
                    variable("x"),
                    variable("q"),
                ],
                [
                    "Support",
                    variable("e"),
                    options["assertion_id"],
                    variable("m"),
                    variable("corr"),
                    variable("kind"),
                ],
            ],
            [
                variable("e"),
                variable("m"),
                variable("s"),
                variable("corr"),
                variable("kind"),
            ],
            100,
        )
    elif action == "attention":
        messages = {a[1] for a in space.atoms("Message") if a[2] == context}
        result = [
            a
            for a in space.atoms("Proposal")
            if a[2] == "ATTENTION" and a[3] in messages
        ][-64:]
    elif action == "refine":
        import subprocess

        interpreter = config_path(config, "worker_python")
        if (
            not (
                config.get("atomspace", {}).get("cycle10")
                or config.get("atomspace", {}).get("cycle11")
                or (
                    config.get("atomspace", {}).get("cycle12")
                    or config.get("atomspace", {}).get("cycle13")
                )
            )
            or interpreter is None
        ):
            raise ValueError(
                "Refinement requires opt-in contextual pipeline and configured worker_python"
            )
        if options.get("occurrence_id") and (
            config.get("atomspace", {}).get("cycle12")
            or config.get("atomspace", {}).get("cycle13")
        ):
            from perception.atomspace import identity

            occurrence_id = options["occurrence_id"]
            found = space.query(
                [
                    ",",
                    [
                        "Occurrence",
                        occurrence_id,
                        variable("m"),
                        variable("s"),
                        variable("t"),
                        variable("x"),
                    ],
                    [
                        "Message",
                        variable("m"),
                        context,
                        variable("who"),
                        variable("when"),
                        variable("text"),
                        variable("q"),
                    ],
                ],
                variable("m"),
            )
            if not found:
                raise ValueError("Occurrence outside requested context")
            request = [
                "Proposal",
                identity("refinement-request", context, occurrence_id),
                "REFINEMENT_REQUEST",
                occurrence_id,
                context,
                "REQUESTED",
            ]
            space.apply(request[1], [request])
        completed = subprocess.run(
            [
                str(interpreter),
                "-m",
                "perception",
                "worker",
                "--config",
                os.environ["ITER_SEMANTIC_CONFIG"],
                "--once",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if completed.returncode:
            raise RuntimeError(completed.stderr[-2000:])
        result = dict(
            status="BOUNDED_WORKER_DISPATCH",
            trace=completed.stdout[-2000:],
            atoms=space.stats(),
        )
    else:
        raise ValueError("Unknown action")
    return json.dumps(
        dict(authority="actual PeTTa contextual AtomSpace", result=result, **page),
        ensure_ascii=False,
    )
