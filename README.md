# UDA-Hub

UDA-Hub is a small, runnable LangGraph customer-support workflow seeded with
Cultpass sample data. It classifies incoming tickets, retrieves relevant
knowledge, optionally looks up a customer and prior support outcomes, and
either drafts a grounded answer or recommends human review. It does not issue
refunds, change subscriptions, or claim to have contacted a support platform.

## Requirements

- Python 3.11 or newer
- Packages in `requirements.txt`

No API key or external service is required. Classification and retrieval are
deterministic, so the demo and tests work offline.

## Setup and run

Run commands from this directory:

```powershell
python -m pip install -r requirements.txt
python setup_databases.py
python 03_agentic_app.py
```

For the rubric's notebook-based setup flow, run `01_external_db_setup.ipynb`
first, followed by `02_core_db_setup.ipynb`. The script above performs the
same setup in one step.

The chat accepts a ticket message and optional customer email. Use `exit` to
quit. To process one ticket without entering chat:

```powershell
python 03_agentic_app.py --once "I can't log in to my account" --email alice.kingsley@wonderland.com
```

Optional ticket metadata can be supplied with `--channel`, `--urgency`,
`--complexity`, and repeatable `--tag` flags. High/urgent priority and high
complexity route to human review. For example:

```powershell
python 03_agentic_app.py --once "I need help with my reservation" --email bob.stone@granite.com --channel email --urgency high --tag reservation
```

The setup script creates `data/external/cultpass.db` and
`data/core/udahub.db` from the JSONL files in this folder. It is safe to rerun:
it uses stable sample identifiers and inserts missing seed records without
deleting existing data. The databases are generated locally and excluded from
submission.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests cover knowledge-base size and retrieval, metadata-based routing,
account and support-request tools, human escalation, cross-session memory,
structured logs, and grounded responses. All tests use temporary SQLite
databases and make no network calls.

To inspect an in-memory run while Python is still running, keep the same graph
and `thread_id`, then call `graph.get_state_history(config)`. Persistent
JSONL events (including routes and tool outcomes) are available at
`data/core/logs/udahub.jsonl`.

## Architecture

See [agentic/design/architecture.md](agentic/design/architecture.md) for the
graph, routing policy, retrieval scoring, and memory boundaries.

## Data, memory, and logging

The sample knowledge base contains 15 articles spanning reservations,
subscriptions, payments, login, accessibility, account changes, and support
policies. Long-term memory stores a redacted ticket summary, issue category,
response, and explicit contact preference in the local core database. The
customer email is represented by a SHA-256 pseudonymous key; this is not
anonymization. Short-term state is held in the graph's in-memory checkpointer
and keyed by `thread_id`. Structured JSONL logs are written under
`data/core/logs/` and exclude ticket text and email.

Refunds, account changes, and other sensitive actions are not executed. For
verified customers, the escalation agent can create a local `pending_review`
record; this prototype does not connect to Zendesk, Intercom, or another
external support platform.

## Dependencies

The required Python packages and version floors are listed in
`requirements.txt`. Validation was run with Python 3.11.9, LangGraph 1.2.25, and ipykernel 7.2.0.
The declared minimums are LangGraph 0.5.4 and ipykernel 6.30.0.
