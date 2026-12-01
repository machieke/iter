"""Optional, bounded view of asynchronously computed semantic hypotheses."""

DESCRIPTION = "When ITER_SEMANTIC_CONFIG is set, include recent revisable semantic hypotheses with source attribution."


def transform(messages, tools):
    from perception.integration import append_context

    return append_context(messages, tools)
