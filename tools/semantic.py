"""Inspect perception without loading an encoder inside Iter's tool worker."""

DESCRIPTION = "Inspect optional semantic perception. action: status or hypotheses; payload: JSON object with optional conversation_id."


def run(action, payload):
    import json
    import os

    from perception.integration import config_path, load_config
    from perception.storage import SQLiteStore

    config = load_config()
    if config is None:
        return "Semantic perception is disabled (ITER_SEMANTIC_CONFIG is unset)."
    options = json.loads(payload)
    if not isinstance(options, dict):
        raise ValueError("payload must be a JSON object")
    store = SQLiteStore(config_path(config, "database", ".semantic/state.sqlite3"))
    try:
        if action == "status":
            return json.dumps(store.status())
        if action == "hypotheses":
            return json.dumps(
                store.latest(
                    options.get(
                        "conversation_id",
                        os.getenv("ITER_CONVERSATION_ID", "iter-default"),
                    ),
                    1,
                ),
                ensure_ascii=False,
            )
        raise ValueError("Unknown action; expected status or hypotheses")
    finally:
        store.close()
