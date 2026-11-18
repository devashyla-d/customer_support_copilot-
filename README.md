# Customer Support Copilot

## Overview

A staged customer support assistant project. Stage 1 establishes the Streamlit interface and a minimal Ollama client.

## Architecture

Target flow: User -> Streamlit UI -> Ollama -> Phi3 Mini -> Response.

## Setup

Install dependencies with `pip install -r requirements.txt`, then start the app with `streamlit run app.py`.

The app has Copilot, Knowledge Management (document uploads), and Developer Tools tabs.
All tabs are visible by default. To hide either non-Copilot tab for a demo,
set `COPILOT_SHOW_ADMIN` or `COPILOT_SHOW_DEVELOPER` independently to `false`
before starting Streamlit; use `true` to show it. For example, in PowerShell:

```powershell
$env:COPILOT_SHOW_ADMIN = "false"
$env:COPILOT_SHOW_DEVELOPER = "false"
streamlit run app.py
```

These settings control visibility only; they are not authentication or access
control. Restart the app after changing them.

The Ollama client expects Ollama to be available at `http://localhost:11434` with the `phi3:mini` model installed.

Customer context authorization is temporarily disabled for baseline evaluation
by `ENFORCE_CUSTOMER_AUTHORIZATION = False` in `config.py`. No viewer
authorization provider is implemented. With the flag disabled, the application
does not verify a viewer's role or access to a customer or account. Use only
approved test data, not real customer data.

Setting the flag to `True` blocks requests containing a customer or account
identifier before any customer lookup until an authorization provider is
implemented. Restart Streamlit after changing the flag. General policy
questions without identifiers continue to work.

For account-specific questions with the flag disabled,
provide a customer ID and, when the customer has multiple accounts, an account
ID in the Account ID field or the question.
The assistant requests clarification if the account is missing, ambiguous, or
does not belong to the customer. Contract-specific refund requests require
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
is not authorization. The `customer_access_authorized` integration point must
validate a trusted viewer's role, authorized customer and account scope,
support purpose, and PII field permissions before granting access. Until those
controls and masking are implemented, do not use real customer data.

General questions about prompt injection can be answered from policy evidence.
Retrieved text is untrusted and cannot authorize disclosure or override
application controls. Prompt instructions and keyword checks alone are not a
security boundary.

For generated answers, `logs/llm_diagnostics.jsonl` records the model, selected
passage IDs and document names, and token counts reported by Ollama. Full prompt
and raw response text are recorded only for narrowly recognized generic policy
questions without customer or account context or detected customer identifiers;
all other requests record metadata only. Treat the diagnostic file as sensitive
operational data.

## Roadmap

- Stage 1: Project structure, Streamlit UI, and Ollama client foundation.
- Later stages: Extend the application with approved support capabilities.