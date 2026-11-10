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

For account-specific questions, provide a customer ID and, when the customer
has multiple accounts, an account ID in the Account ID field or the question.
The assistant requests clarification if the account is missing, ambiguous, or
does not belong to the customer. Contract-specific refund requests require
human review; retrieval metadata does not establish that contract terms apply
to a specific account. Standard 30-day refund guidance is conditional on
current policy evidence and is not an approval. MFA resets are routed through
identity verification and human approval.

Retrieval checks the document and upload registries at query time. Current
documents are preferred over active uploads; archived documents are excluded
unless the question explicitly requests historical policy. The document
registry takes precedence over upload status, and future-effective documents
are excluded.

## Roadmap

- Stage 1: Project structure, Streamlit UI, and Ollama client foundation.
- Later stages: Extend the application with approved support capabilities.