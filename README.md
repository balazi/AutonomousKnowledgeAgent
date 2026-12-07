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
Both notebooks include saved outputs from a successful clean-copy execution,
including database row counts, required tables, and an article retrieval.

The chat accepts a ticket message and optional customer email. Use `exit` to
quit. To process one ticket without entering chat:

```powershell
python 03_agentic_app.py --once "I can't log in to my account" --email alice.kingsley@wonderland.com
```

Optional ticket metadata can be supplied with `--channel`, `--urgency`,
`--complexity`, repeatable `--tag` flags, and `--received-at` for a
single-ticket run. Receipt times use ISO 8601; a missing timezone is interpreted
as UTC, and future or invalid times are rejected. Tickets received **at least
48 hours ago** are raised to high priority and routed for human review; this is
a demo policy, not a Cultpass service-level agreement. High/urgent priority
and high complexity also route to human review.

### Sample routing demonstrations

After setup, run the following from this directory:

```powershell
# Normal: knowledge agent, then a grounded subscription response.
python 03_agentic_app.py --once "What is included in my CultPass subscription?"

# Safety: supervisor routes directly to the escalation agent.
python 03_agentic_app.py --once "There is an unsafe situation at the venue."

# High priority: account lookup first, then human review.
python 03_agentic_app.py --once "I need help with my reservation" --email bob.stone@granite.com --urgency high

# High complexity: knowledge and account lookup, then human review.
python 03_agentic_app.py --once "What is included in my CultPass subscription?" --complexity high

# Older than 48 hours: the same subscription question is raised to high
# priority and routed to account lookup and human review.
$received = (Get-Date).ToUniversalTime().AddHours(-49).ToString("o")
python 03_agentic_app.py --once "What is included in my CultPass subscription?" --received-at $received

# Billing classification: knowledge lookup, then human review.
python 03_agentic_app.py --once "Please refund the duplicate payment."

# Ambiguous: multiple reservation articles are equally relevant.
python 03_agentic_app.py --once "I need help with my reservation"

# Low confidence: one matching term diluted by unrelated words.
$noise = (0..24 | ForEach-Object { "unrelatedword$_" }) -join " "
python 03_agentic_app.py --once "password $noise"

# Optional offline hybrid retrieval: lexical search plus local latent vectors.
python 03_agentic_app.py --once "What is included in my CultPass subscription?" --retrieval-mode hybrid
```

The response shows the outcome and handoff reason. To inspect actual supervisor
destinations, search `data/core/logs/udahub.jsonl` for `route.selected`; each
event includes a ticket ID, received date, and destination.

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
structured logs, grounded responses, and confidence/ambiguity boundaries.
Confidence is a lexical relevance heuristic, not a probability; the resolver
requires at least 0.12 and escalates when a second match has at least 90% of
the top uncapped score. All tests use temporary SQLite
databases and make no network calls.
The suite was also run in a separate Python process from a clean temporary copy
of this solution, not by an external reviewer. On 2026-12-07, it reported:

```text
Ran 27 tests in 6.371s
OK
```

In the same clean-copy check, both setup notebooks executed all code cells
without errors; their saved outputs report 15 knowledge articles and a
successful password-reset article retrieval.

### Inspect thread history and cross-session memory

After setup, run this PowerShell example. It uses the same graph and thread
for two turns, then a new graph and thread to demonstrate SQLite preference
recall:

```powershell
@'
from agentic.workflow import create_workflow

email = "bob.stone@granite.com"
graph = create_workflow()
config = {"configurable": {"thread_id": "memory-demo"}}
first = graph.invoke({
    "ticket_text": "I need a password reset. Please email me at alt@example.org; I prefer email rather than phone calls.",
    "customer_email": email, "thread_id": "memory-demo", "ticket_id": "turn-1",
}, config)
graph.invoke({
    "ticket_text": "How do I reset it?",
    "customer_email": email, "thread_id": "memory-demo", "ticket_id": "turn-2",
}, config)
snapshot = graph.get_state(config)
print("Messages:", snapshot.values["messages"])
print("Tools:", snapshot.values["tool_usage"])
print("Follow-up used previous topic:", snapshot.values["context_used"])
print("Checkpoint count:", len(list(graph.get_state_history(config))))

new_graph = create_workflow()
later = new_graph.invoke({
    "ticket_text": "How do I reset my password?",
    "customer_email": email, "thread_id": "later-session", "ticket_id": "turn-3",
}, {"configurable": {"thread_id": "later-session"}})
print("Recalled preferences:", later["customer_preferences"])
print("Personalized response:", later["response"])
'@ | python -
```

`messages` includes customer text, agent decisions, and final replies;
`tool_usage` records completed top-level operations with their outcome and
ticket ID. Both grow across turns in a thread and remain in memory for the
life of the default checkpointer. Explicit references such as "it" can reuse
the preceding resolved topic for classification and retrieval, provided the
account and customer match. New topics and safety rules take precedence; other
ambiguous follow-ups may still require human review. They may contain raw customer text;
protect checkpoints, especially if using a persistent checkpointer. Persistent
JSONL events (including routes and tool outcomes) are available at
`data/core/logs/udahub.jsonl`.

The optional `--retrieval-mode hybrid` fits local TF-IDF/SVD latent vectors to
the account's articles and uses cosine similarity to rerank lexical matches.
It does not retrieve articles with no lexical overlap, download a model, or
make API calls. The small corpus limits semantic quality; lexical retrieval
remains the default.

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
`requirements.txt`. Validation was run with Python 3.11.9, LangGraph 1.2.25,
ipykernel 7.2.0, and scikit-learn 1.8.0.
The declared minimums are LangGraph 0.5.4 and ipykernel 6.30.0.
