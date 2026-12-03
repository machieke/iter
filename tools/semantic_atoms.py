"""Read actual contextual atoms from the opt-in local PeTTa service."""

DESCRIPTION = "Query experimental contextual AtomSpace. action: status, claims, paths, history, query, or pln; payload: JSON object. Claims are attributed, revisable observations, never verified world facts."


def run(action, payload):
    import json
    import os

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
    space = AtomClient(config_path(config, "atom_socket"))
    context = options.get(
        "conversation_id", os.getenv("ITER_CONVERSATION_ID", "iter-default")
    )
    if action == "status":
        result = space.stats()
    elif action == "claims":
        result = AtomPipeline(space).current_claims(context)
    elif action == "paths":
        result = AtomPipeline(space).contextual_paths(context)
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
    else:
        raise ValueError("Unknown action")
    return json.dumps(
        dict(authority="actual PeTTa contextual AtomSpace", result=result),
        ensure_ascii=False,
    )
