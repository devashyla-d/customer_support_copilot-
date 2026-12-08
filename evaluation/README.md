# Golden Question decision scoring

The Golden Question dataset uses `HUMAN_APPROVAL` for cases the application
internally labels `HUMAN_REVIEW`. Treat these labels as a semantic match for
decision accuracy; `HUMAN_APPROVAL` is not an application decision state.
All other labels must match exactly. Do not change the dataset, application
results, reason codes, answer assessment, or citation assessment to apply this
equivalence.

Use `evaluation.decision_scoring.decisions_match(expected, actual)` when scoring
each case. It accepts `HUMAN_APPROVAL` or `HUMAN_REVIEW` as the expected label
and requires an actual application state. Unknown labels raise `ValueError`.
Decision accuracy is the number of matching decisions divided by the number of
scored cases. This repository does not currently have an automated Golden
Question scoring runner; callers must use the comparison helper.

## Decision guidance

- **RESPOND:** evidence-supported policy information and conditional standard
  entitlement guidance, without approving an action.
- **CLARIFY:** missing customer or account information, multiple accounts,
  missing incident evidence, or ambiguous requests.
- **HUMAN_REVIEW** (dataset: **HUMAN_APPROVAL**): MFA resets, identity
  verification and approval workflows, contract-specific eligibility,
  commercial exceptions, and privacy requests requiring review.
- **ESCALATE:** security recovery, administrator ownership disputes or
  high-risk ownership changes, and suspended-account appeals.
- **NO_EVIDENCE:** unsupported questions with no approved supporting evidence.

These are scoring guidelines, not evidence that every possible phrasing is
automatically recognized. Check the actual reason, answer, and evidence as well
as the decision. Informational questions about a workflow can be answered from
approved policy without performing the workflow.

## Token and latency metrics

Each `answer_question` request writes a `request_summary` record to
`logs/token_metrics.jsonl`, including a request ID, routing mode, decisions,
retrieval status, per-stage token counts, and latencies. Wall-clock latencies are
in milliseconds; Ollama duration fields are in nanoseconds. Retrieval latency
is the sum of all searches for that request.

Skipped LLM stages report zero tokens. A call whose counts are unavailable
reports `null`, and the request total is `null` if either stage total is unknown.
This includes timeouts where the server may have consumed tokens.

When the UI writes an existing decision CSV row, a separate `decision_log_link`
record in the same JSONL file links its request ID to that row's timestamp and
decision without changing the CSV schema. Filter on `record_type` to select
request summaries. Developer direct Phi3 chat bypasses this request tracker.

Request summaries include `cache_status`: `MISS` when eligible primary
retrieval results are cached, `HIT` when they are reused, and `BYPASS` when
the cache is not used. Skipped retrieval also records `BYPASS`. On a hit,
`retrieval_executed` remains false unless another search runs, while retrieval
latency includes cache-validation time. Multiple searches may contribute to
that latency.

Local Phi-3 inference through the configured Ollama endpoint has no per-token
API fee. Hardware and electricity costs are not measured and are unavailable,
not zero.
