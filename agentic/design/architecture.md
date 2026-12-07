# UDA-Hub hierarchical multi-agent design

## Architecture pattern and flow

UDA-Hub uses a **Hierarchical Supervisor** pattern. The supervisor makes graph
routing decisions while specialist agents handle classification, knowledge,
account data, resolution, escalation, and memory. Each specialist is a
dedicated LangGraph node backed by small testable Python functions and
database tools.

```mermaid
flowchart TD
    S([START]) --> C[Classifier agent]
    C --> V[Supervisor]
    V -->|Safety concern| E[Escalation agent]
    V -->|High or urgent metadata| A[Account agent]
    V -->|Normal route| K[Knowledge agent]
    K --> A[Account agent]
    A --> R[Memory agent: recall]
    R --> X[Resolver agent]
    X --> V
    V -->|Low confidence, sensitive, blocked, or complex| E
    V -->|Grounded response| M[Memory agent: persist]
    E --> Q[Create pending review request if customer verified]
    Q --> M
    M --> F([END])
```

`agentic/workflow.py` builds this graph directly with LangGraph `StateGraph`;
it does not use a prebuilt ReAct or supervisor workflow. The `thread_id` in
LangGraph config scopes short-term state to one conversation.

## Agent responsibilities

| Agent | Responsibilities |
|---|---|
| **Supervisor** | Routes safety concerns directly for review, sends high/urgent tickets to account verification before review, and routes normal tickets through knowledge retrieval before deciding on resolution or escalation. |
| **Classifier** | Assigns issue category and priority using message text, tags, urgency, and complexity metadata. |
| **Knowledge** | Retrieves account-scoped articles and supplies relevance scores and evidence. |
| **Account** | Uses read-only tools to verify a customer and retrieve subscription and reservation details. |
| **Resolver** | Drafts a response from the best article, checks the confidence gate, and applies explicit recalled contact preferences. |
| **Escalation** | Prepares an internal handoff summary and may record a local `pending_review` support request for a verified customer. It never issues a refund or changes an account. |
| **Memory** | Recalls a customer's relevant prior interactions/preferences and persists redacted interactions after resolution or escalation. |

## Inputs and outputs

The workflow accepts `ticket_text`, optional `customer_email`, `account_id`,
`thread_id`, `ticket_id`, and `metadata`. Metadata supports `channel`,
`urgency` (`low`, `normal`, `medium`, `high`, `urgent`), `complexity`
(`low`, `normal`, `medium`, `high`, `complex`), `tags`, and ISO-8601
`received_at`. Tags contribute to classification and retrieval; high or urgent
priority and high complexity trigger human review. The output includes category,
priority, confidence, a source-grounded response or escalation message,
knowledge source, and (where appropriate) a pending support-request ID.

## Tools and support operations

Tools in `agentic/tools/` provide account-scoped knowledge search, customer
lookup, subscription status, reservation listing, memory search/persistence,
support-request creation, and structured logging. They open SQLite files
inside `solution/data`; no external paths or API keys are needed. Support
requests are local review records with `pending_review` status, not completed
refunds or changes and not tickets sent to Zendesk/Intercom.

## Knowledge retrieval (RAG)

`agentic/tools/knowledge.py` implements lexical retrieval over the `knowledge`
table in `data/core/udahub.db`. It lowercases/tokenizes text, removes common
stop words, normalizes support-domain synonyms, and weights query overlap by
article title (3x), tags (2x), and content (1x). Results are normalized by
query length and sorted by score with title as a stable tie-breaker. The
resolver cites the best article and returns its support instructions rather
than inventing policy. Empty or low-confidence results route to human review.
This transparent implementation requires no embedding model or network
service; a production system would benefit from hybrid/vector retrieval.

## Memory and privacy

- **Short-term:** LangGraph's in-memory checkpointer stores workflow state by
  `thread_id` for the process lifetime.
- **Long-term:** `conversation_memories` stores a category, redacted customer
  message, response, and any explicitly stated contact preference. A
  customer-specific SHA-256 email key scopes retrieval; it is pseudonymous,
  not anonymized. Raw email and unredacted ticket text are not persisted.
- **Personalization:** similar prior messages and the customer's most recent
  explicit preference can be used in a later response. Existing memory does
  not override current knowledge or policy.
- Local memory and support requests persist in SQLite. A production deployment
  should define consent, retention, access controls, and a stronger keyed
  pseudonymization strategy.

## Observability

Workflow events are appended as JSON Lines to
`data/core/logs/udahub.jsonl`. Events include thread/ticket identifiers,
classification, metadata, agent completion, selected routes, tool outcomes,
confidence, and final outcome. Logs omit ticket text and customer email and
can be searched with standard JSON/line tools. Runtime logs and databases are
ignored by version control.

## Database setup

Run `01_external_db_setup.ipynb`, then `02_core_db_setup.ipynb` from this
directory, or use `python setup_databases.py` to initialize both databases in
one command. Setup is idempotent and does not delete database files.
