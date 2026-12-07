"""Account specialist agent that composes read-only support tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic.tools.customer_data import (
    get_subscription_status,
    list_customer_reservations,
    lookup_customer,
)


def run_account_agent(email: str, external_db_path: Path | str) -> dict[str, Any] | None:
    """Look up account, subscription, and reservation details without mutation."""
    customer = lookup_customer(email, external_db_path)
    if customer is None:
        return None
    customer["subscription"] = get_subscription_status(email, external_db_path)
    customer["reservations"] = list_customer_reservations(email, external_db_path) or []
    return customer
