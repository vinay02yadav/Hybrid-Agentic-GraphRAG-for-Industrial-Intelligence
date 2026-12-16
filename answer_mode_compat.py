"""Invoke current and recently deployed legacy PlantOps answer-mode APIs."""

from __future__ import annotations

import inspect


def invoke_with_answer_mode(
    app,
    query,
    answer_mode: str,
    backend_lock,
    grounding_validation_enabled: bool | None = None,
    query_understanding_enabled: bool | None = None,
):
    """Return the app's lazy update stream using the requested mode.

    Streamlit may retain an already-imported App while ``ui.py`` is replaced in
    a Colab runtime. Current App versions take ``answer_mode`` per request. One
    older interface stores the mode on its workflow manager, so apply that mode
    only while consuming its lazy stream, under the shared backend lock.
    """
    if answer_mode not in {"normal", "extractive_fast"}:
        raise ValueError("answer_mode must be 'normal' or 'extractive_fast'")

    invoke = app.invoke
    try:
        parameters = inspect.signature(invoke).parameters
    except (TypeError, ValueError):
        parameters = {}

    options = {"answer_mode": answer_mode}
    requested_options = {
        "grounding_validation_enabled": grounding_validation_enabled,
        "query_understanding_enabled": query_understanding_enabled,
    }
    requested_options = {
        key: value for key, value in requested_options.items() if value is not None
    }
    options.update(requested_options)
    supports_options = all(
        key in parameters
        and parameters[key].kind != inspect.Parameter.POSITIONAL_ONLY
        for key in options
    )
    if supports_options:
        return invoke(query, **options)

    if requested_options:
        raise RuntimeError(
            "The loaded PlantOps backend cannot accept request-scoped grounding and query-understanding settings. "
            "Upload the matching rag_app.py and workflow.py files, then restart the Colab runtime."
        )

    workflow_manager = getattr(app, "workflow_manager", None)
    if workflow_manager is None or not hasattr(workflow_manager, "fast_extractive_mode"):
        raise RuntimeError(
            "The loaded Colab backend is older than the selected answer-mode UI and "
            "does not expose a compatible mode setting. Upload the matching rag_app.py "
            "and workflow.py files, then restart the Colab runtime."
        )

    def legacy_stream():
        with backend_lock:
            previous_mode = workflow_manager.fast_extractive_mode
            workflow_manager.fast_extractive_mode = answer_mode == "extractive_fast"
            try:
                yield from invoke(query)
            finally:
                workflow_manager.fast_extractive_mode = previous_mode

    return legacy_stream()
