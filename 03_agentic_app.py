"""Interactive command-line entry point for UDA-Hub."""

from __future__ import annotations

import argparse
import uuid
from datetime import datetime, timezone

from agentic.workflow import create_workflow
from setup_databases import CORE_DB, EXTERNAL_DB, initialize_databases


def _print_result(result: dict) -> None:
    print(f"\nUDA-Hub [{result.get('issue_type', 'unknown')} / {result.get('priority', 'normal')}]")
    print(result.get("response", ""))
    if result.get("used_article"):
        print(f"Knowledge source: {result['used_article']}")
    if result.get("escalation_summary"):
        print(f"Support handoff summary: {result['escalation_summary']}")
    print()


def chat(customer_email: str = "", metadata: dict | None = None, retrieval_mode: str = "lexical") -> None:
    graph = create_workflow(retrieval_mode=retrieval_mode)
    thread_id = str(uuid.uuid4())
    print("UDA-Hub support assistant. Enter a ticket; type 'exit' to quit.")
    while True:
        try:
            ticket_text = input("\nTicket: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return
        if ticket_text.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            return
        if not ticket_text:
            print("Please enter a ticket message.")
            continue
        ticket_id = str(uuid.uuid4())
        ticket_metadata = dict(metadata or {})
        ticket_metadata["received_at"] = datetime.now(timezone.utc).isoformat()
        result = graph.invoke(
            {
                "ticket_text": ticket_text,
                "customer_email": customer_email,
                "metadata": ticket_metadata,
                "thread_id": thread_id,
                "ticket_id": ticket_id,
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        _print_result(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the UDA-Hub support agent.")
    parser.add_argument("--email", default="", help="Optional Cultpass customer email.")
    parser.add_argument("--channel", default="chat", help="Ticket channel, e.g. chat or email.")
    parser.add_argument(
        "--urgency",
        default="normal",
        choices=("low", "normal", "medium", "high", "urgent"),
        help="Ticket urgency metadata.",
    )
    parser.add_argument(
        "--complexity",
        default="normal",
        choices=("low", "normal", "medium", "high", "complex"),
        help="Ticket complexity metadata.",
    )
    parser.add_argument("--tag", action="append", default=[], help="Ticket tag (repeatable).")
    parser.add_argument(
        "--received-at",
        help="Receipt time in ISO 8601 (UTC if no offset); available with --once.",
    )
    parser.add_argument("--once", help="Resolve one ticket and exit.")
    parser.add_argument(
        "--retrieval-mode", choices=("lexical", "hybrid"), default="lexical",
        help="Choose default lexical search or experimental offline hybrid reranking.",
    )
    args = parser.parse_args()

    if args.received_at and args.once is None:
        parser.error("--received-at requires --once")

    initialize_databases(CORE_DB, EXTERNAL_DB)
    metadata = {
        "channel": args.channel,
        "urgency": args.urgency,
        "complexity": args.complexity,
        "tags": args.tag,
        "received_at": args.received_at or datetime.now(timezone.utc).isoformat(),
    }
    if args.once is not None:
        thread_id = str(uuid.uuid4())
        result = create_workflow(retrieval_mode=args.retrieval_mode).invoke(
            {
                "ticket_text": args.once,
                "customer_email": args.email,
                "metadata": metadata,
                "thread_id": thread_id,
                "ticket_id": thread_id,
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        _print_result(result)
    else:
        chat(args.email, metadata, args.retrieval_mode)


if __name__ == "__main__":
    main()
