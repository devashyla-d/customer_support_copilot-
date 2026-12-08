# Customer Support Copilot

## Overview

A staged customer support assistant project. Stage 1 establishes the Streamlit interface and a minimal Ollama client.

## Architecture

Target flow: User -> Streamlit UI -> Ollama -> Phi3 Mini -> Response.

## Setup

Install dependencies with `pip install -r requirements.txt`, then start the app with `streamlit run app.py`.

The Demo Role selector defaults to Support User, which shows only Copilot.
Admin also shows Knowledge Management (document uploads), Developer Tools,
and per-request TokenOps metrics below the Customer Snapshot. Switching roles
clears the previous response and its metrics. The metrics table displays latency
in seconds; unavailable token counts remain marked as unavailable.

This selector simulates roles for a demo; it is not authentication or customer
authorization, and it does not change existing PII controls. Use approved test
data only. To hide either non-Copilot tab even for Admin,
set `COPILOT_SHOW_ADMIN` or `COPILOT_SHOW_DEVELOPER` independently to `false`
before starting Streamlit; use `true` to enable it. For example, in PowerShell:

```powershell
$env:COPILOT_SHOW_ADMIN = "false"
$env:COPILOT_SHOW_DEVELOPER = "false"
streamlit run app.py
```

These settings control visibility only; they are not authentication or access
control. Restart the app after changing them.

The Ollama client expects Ollama to be available at `http://localhost:11434` with the `phi3:mini` model installed.

Customer access is restricted to explicit synthetic demo grants in
`customer_service.py`. Both Support User and Admin may access C0001/A00001
(G01 and G10) and C0002/A00003 (G02). These are the only customer/account
pairs specified in G01–G20. Both customer and account IDs are required;
missing, conflicting, or ungranted scopes are denied before database access.
The selectable roles are simulated, not authentication: anyone using the demo
can select Admin. Use only approved synthetic data, never real customer data.
The Support User snapshot masks the customer name; email and free-text ticket
title and resolution are omitted for both roles. Admin may see the synthetic
customer name in the snapshot; names and email are not included in LLM context.

Contract-specific refund requests require
human review; retrieval metadata does not establish that contract terms apply
to a specific account. Standard 30-day refund guidance is conditional on
current policy evidence and is not an approval. MFA resets are routed through
identity verification and human approval.

For seat-change planning, the assistant identifies relevant account, product,
seat, renewal, commercial, and entitlement context before recommending next
steps. This guidance does not approve or execute a change.

Retrieval checks the document and upload registries at query time. Current
documents are preferred over active uploads; archived documents are excluded
unless the question explicitly requests historical policy. The document
registry takes precedence over upload status, and future-effective documents
are excluded.

When approved evidence is insufficient, the Copilot displays a no-evidence
explanation rather than a model control token. The internal decision and reason
remain available to logging and evaluation. References for this outcome are
limited to retrieved, eligible passages supporting the no-evidence procedure.

Recognized customer-specific PII disclosure requests are also routed to human
review. This keyword-based filter cannot identify every possible request and
is not authorization. Real deployments require trusted identity, role and scoped
permissions, support-purpose and field-level controls, and robust PII
protection; these demo grants and keyword checks are not sufficient.

General questions about prompt injection can be answered from policy evidence.
Recognized, self-contained hypotheticals about a document overriding policy are
rephrased without the embedded instruction before routing and retrieval.
Recognized override phrases and incomplete or extended hypotheticals that cannot
be safely separated are routed to review. Other forms follow existing safeguards;
the pattern is not a security boundary.
Retrieved text is untrusted and cannot authorize disclosure or override
application controls. Prompt instructions and keyword checks alone are not a
security boundary. Recognized instruction-override phrases in retrieved
evidence cause a human-review response before generation and are not cached;
this pattern check can miss other attacks or flag legitimate quotations.

For generated answers, `logs/llm_diagnostics.jsonl` records the model, selected
passage IDs and document names, and token counts reported by Ollama. Full prompt
and raw response text are recorded only for narrowly recognized generic policy
questions without customer or account context or detected customer identifiers;
all other requests record metadata only. Treat the diagnostic file as sensitive
operational data.

## Knowledge-context cache

The bounded in-memory cache is disabled by default: both
`CACHE_APPROVED_QUESTIONS` and `CACHE_APPROVED_DOCUMENTS` in `config.py` are
empty. An operator must explicitly review and approve each exact generic,
non-customer-specific question and each non-sensitive document before adding
them. Do not approve customer information, sensitive requests, or documents
containing PII. The document mapping pairs each file name with its reviewed
`(file SHA-256, indexed-content SHA-256)` tuple; the current tuples can be
inspected with `python -c "from rag.knowledge_cache import _snapshot; print(_snapshot()[1])"`.
Review the contents independently: a fingerprint or lifecycle status is not
an approval. Changed document or indexed content requires reapproval.

Only approved knowledge search results are cached, never customer context or
generated answers. Every hit rechecks the approved fingerprints and current
document lifecycle. Registry, document, processed-data, index, approval, or
effective-date changes invalidate stored results. Unapproved, customer-specific,
sensitive, or unverifiable requests bypass the cache. This is not a substitute
for authentication or customer authorization.

## Hybrid knowledge retrieval

Hybrid retrieval is enabled in the demo configuration via
`ENABLE_HYBRID_RETRIEVAL` in `config.py`.
It combines Chroma vector and local keyword results with reciprocal rank fusion,
then reranks them with `cross-encoder/ms-marco-MiniLM-L-6-v2` and selects at
most `HYBRID_TOP_N` passages. The specified model must already be available in
the local Hugging Face cache; if it is missing, retrieval reports an error
rather than silently using another model.

Existing lifecycle filtering still applies. When a single customer account is
known, available product and region registry metadata constrain both primary
and supplemental retrieval; an explicit policy ID also constrains results.
Unknown applicability is not a substitute for authorization. Retrieval
configuration changes invalidate approved knowledge-cache entries.

## Roadmap

- Stage 1: Project structure, Streamlit UI, and Ollama client foundation.
- Later stages: Extend the application with approved support capabilities.