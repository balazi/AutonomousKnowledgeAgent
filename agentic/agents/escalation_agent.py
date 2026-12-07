"""Human escalation specialist and support-request integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic.agents.resolver import create_escalation
from agentic.tools.support_actions import create_support_request


def run_escalation_agent(
    state: dict[str, Any],
    *,
    core_db_path: Path | str,
) -> dict[str, Any]:
    """Prepare a handoff and, for known customers, queue local human review."""
    result = create_escalation(state)
    email = state.get("customer_email", "").strip()
    if email and state.get("customer_context"):
        request = create_support_request(
            email,
            state.get("issue_type", "unknown"),
            result["escalation_summary"],
            core_db_path,
            state.get("account_id", "cultpass"),
        )
        result["support_request"] = request
        result["response"] += (
            f" A local support review request was recorded "
            f"(ID: {request['request_id']}; status: {request['status']})."
        )
    return result
