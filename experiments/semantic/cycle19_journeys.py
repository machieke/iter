"""Inherited schedules plus an authored local-reference clarification lifecycle."""

from .cycle17_journeys import plan as inherited
from .cycle19_fixtures import small_case


def plan(scenario):
    if scenario != "journey-local":
        return inherited(scenario)
    case = small_case()
    stages = []
    for item in case["messages"]:
        stages.append(
            dict(
                item,
                query=dict(case["query"], conversation_id=case["context"]),
                input=dict(
                    message_id=item["id"],
                    content=item["text"],
                    source_id=item["source"],
                    timestamp=item["timestamp"],
                    conversation_id=item["context"],
                    provenance=item["provenance"],
                ),
            )
        )
    stages[0]["setup_only"] = True
    return stages
