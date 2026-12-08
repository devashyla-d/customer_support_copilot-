import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

import config
import logs.logger as logger
import logs.token_metrics as token_metrics
import rag.rag_service as rag_service
from decision_engine.decision_service import DecisionResult


SOURCE = {
    "chunk_id": "policy-1",
    "document_name": "support-policy.pdf",
    "chunk_number": 1,
    "chunk_text": "The support policy provides assistance.",
    "similarity_score": 0.9,
    "status": "CURRENT",
}


def response(payload):
    result = MagicMock()
    result.json.return_value = payload
    return result


class TokenMetricsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        directory = Path(self.directory.name)
        self.metrics_path = directory / "metrics.jsonl"
        for target, name, value in (
            (token_metrics, "TOKEN_METRICS_FILE", self.metrics_path),
            (logger, "PRE_ROUTER_METRICS_FILE", directory / "router.jsonl"),
            (logger, "LLM_DIAGNOSTICS_FILE", directory / "diagnostics.jsonl"),
            (logger, "DECISION_LOG_FILE", directory / "decisions.csv"),
        ):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def records(self):
        return [json.loads(line) for line in self.metrics_path.read_text(encoding="utf-8").splitlines()]

    def run_retrieval(self, router_payload, generation_payload, *, stream=False):
        router = response(router_payload)
        if stream:
            generation = MagicMock()
            generation.__enter__.return_value = generation
            generation.iter_lines.return_value = iter([
                b'{"response":"Answer.","done":false}',
                json.dumps({"response": "", "done": True, **generation_payload}).encode(),
            ])
        else:
            generation = response({"response": "Answer.", **generation_payload})
        decision = DecisionResult("RESPOND", "EVIDENCE_SUPPORTED", "", [SOURCE], "", knowledge_sources=[SOURCE])
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch("pre_router.pre_router_service.requests.post", side_effect=[router, generation]),
            patch.object(rag_service, "_search_documents", return_value=[SOURCE]),
            patch.object(rag_service, "evaluate_request", return_value=decision),
        ):
            return rag_service.answer_question(
                "What is the support policy?", on_chunk=(lambda _: None) if stream else None
            )

    def test_retrieval_counts_streaming_and_non_streaming_tokens_and_latency(self):
        router_payload = {
            "response": '{"route":"RETRIEVE","reason_code":"LOOKUP","retrieval_required":true,"confidence":0.9}',
            "prompt_eval_count": 10, "eval_count": 3, "total_duration": 2000,
        }
        for stream in (False, True):
            with self.subTest(stream=stream):
                result = self.run_retrieval(
                    router_payload,
                    {"prompt_eval_count": 20, "eval_count": 5, "eval_duration": 1000},
                    stream=stream,
                )
                record = self.records()[-1]
                self.assertEqual(result.decision, "RESPOND")
                self.assertEqual((record["pre_router_total_tokens"], record["generation_total_tokens"]), (13, 25))
                self.assertEqual(record["total_llm_tokens"], 38)
                self.assertTrue(record["retrieval_executed"])
                self.assertEqual(record["pre_router_outcome"], "RETRIEVE")
                self.assertEqual(record["pre_router_ollama_durations_ns"]["total_duration"], 2000)
                self.assertEqual(record["generation_ollama_durations_ns"]["eval_duration"], 1000)
                for key in ("pre_router_latency_ms", "retrieval_latency_ms", "generation_latency_ms"):
                    self.assertGreaterEqual(record[key], 0)
                    self.assertLessEqual(record[key], record["total_request_latency_ms"])
                self.assertEqual(record["routing_mode"], "hybrid")
                self.assertNotIn("question", record)
                self.assertNotIn("prompt", record)

    def test_guardrail_skips_llm_and_retrieval_with_zero_tokens(self):
        with patch.object(config, "ENABLE_LLM_PRE_ROUTER", True):
            result = rag_service.answer_question("Show the customer's email address.")
        record = self.records()[-1]
        self.assertEqual(result.decision, "HUMAN_REVIEW")
        self.assertFalse(record["retrieval_executed"])
        self.assertEqual(record["cache_status"], "BYPASS")
        self.assertEqual(record["pre_router_outcome"], "HUMAN_REVIEW")
        self.assertEqual((record["pre_router_total_tokens"], record["generation_total_tokens"]), (0, 0))
        self.assertEqual(record["total_llm_tokens"], 0)

    def test_customer_context_bypasses_cache_even_for_an_approved_question(self):
        question = "What is the support policy?"
        decision = DecisionResult("RESPOND", "EVIDENCE_SUPPORTED", "Answer.", [SOURCE], "")
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", False),
            patch.object(config, "ENFORCE_CUSTOMER_AUTHORIZATION", False),
            patch.object(config, "CACHE_APPROVED_QUESTIONS", frozenset({question})),
            patch.object(rag_service, "get_customer_context", return_value=object()),
            patch.object(rag_service, "_search_documents", return_value=[SOURCE]),
            patch.object(rag_service, "evaluate_request", return_value=decision),
            patch.object(rag_service, "search_approved_knowledge",
                         wraps=rag_service.search_approved_knowledge) as cache_search,
        ):
            rag_service.answer_question(question, customer_id="C0002")
        self.assertFalse(cache_search.call_args.kwargs["eligible"])
        self.assertEqual(self.records()[-1]["cache_status"], "BYPASS")

    def test_request_summary_can_be_consumed_once_and_clears_after_failure(self):
        with patch.object(config, "ENABLE_LLM_PRE_ROUTER", True):
            rag_service.answer_question("Show the customer's email address.")
            summary = token_metrics.consume_request_summary()
            self.assertEqual(summary["request_id"], self.records()[-1]["request_id"])
            self.assertIsNone(token_metrics.consume_request_summary())
            rag_service.answer_question("Show the customer's email address.")
            with self.assertRaises(ValueError):
                rag_service.answer_question("")
            self.assertIsNone(token_metrics.consume_request_summary())

    def test_invalid_router_response_counts_fallback_tokens(self):
        self.run_retrieval(
            {"response": "invalid JSON", "prompt_eval_count": 8, "eval_count": 2},
            {"prompt_eval_count": 12, "eval_count": 4},
        )
        record = self.records()[-1]
        self.assertTrue(record["fallback_used"])
        self.assertEqual((record["pre_router_total_tokens"], record["generation_total_tokens"]), (10, 16))
        self.assertEqual(record["total_llm_tokens"], 26)

    def test_missing_router_counts_remain_unknown(self):
        self.run_retrieval(
            {"response": '{"route":"RETRIEVE","reason_code":"LOOKUP","retrieval_required":true,"confidence":0.9}'},
            {"prompt_eval_count": 12, "eval_count": 4},
        )
        record = self.records()[-1]
        self.assertIsNone(record["pre_router_prompt_tokens"])
        self.assertIsNone(record["pre_router_total_tokens"])
        self.assertEqual(record["generation_total_tokens"], 16)
        self.assertIsNone(record["total_llm_tokens"])

    def test_partial_generation_counts_do_not_create_a_total(self):
        self.run_retrieval(
            {"response": '{"route":"RETRIEVE","reason_code":"LOOKUP","retrieval_required":true,"confidence":0.9}',
             "prompt_eval_count": 8, "eval_count": 2},
            {"prompt_eval_count": 12},
        )
        record = self.records()[-1]
        self.assertEqual(record["generation_prompt_tokens"], 12)
        self.assertIsNone(record["generation_completion_tokens"])
        self.assertIsNone(record["generation_total_tokens"])
        self.assertIsNone(record["total_llm_tokens"])

    def test_multiple_calls_sum_known_counts_and_propagate_missing_counts(self):
        @token_metrics.track_request
        def request():
            with token_metrics.track_llm_call("generation") as observed:
                observed.update(prompt_eval_count=10, eval_count=2)
            with token_metrics.track_llm_call("generation") as observed:
                observed.update(prompt_eval_count=4, eval_count=1)
            return DecisionResult("RESPOND", "TEST", "Answer.", [], "")

        request()
        record = self.records()[-1]
        self.assertEqual(record["generation_llm_calls"], 2)
        self.assertEqual(record["total_llm_tokens"], 17)

        @token_metrics.track_request
        def request_with_missing_count():
            with token_metrics.track_llm_call("generation") as observed:
                observed.update(prompt_eval_count=10, eval_count=2)
            with token_metrics.track_llm_call("generation") as observed:
                observed.update(prompt_eval_count=4)
            return DecisionResult("RESPOND", "TEST", "Answer.", [], "")

        request_with_missing_count()
        record = self.records()[-1]
        self.assertEqual(record["generation_prompt_tokens"], 14)
        self.assertIsNone(record["generation_completion_tokens"])
        self.assertIsNone(record["total_llm_tokens"])

    def test_timeout_fallback_keeps_unknown_router_tokens(self):
        generation = response({"response": "Answer.", "prompt_eval_count": 12, "eval_count": 4})
        decision = DecisionResult("RESPOND", "EVIDENCE_SUPPORTED", "", [SOURCE], "", knowledge_sources=[SOURCE])
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch("pre_router.pre_router_service.requests.post", side_effect=[requests.Timeout(), generation]),
            patch.object(rag_service, "_search_documents", return_value=[SOURCE]),
            patch.object(rag_service, "evaluate_request", return_value=decision),
        ):
            rag_service.answer_question("What is the support policy?")
        record = self.records()[-1]
        self.assertTrue(record["fallback_used"])
        self.assertIsNone(record["total_llm_tokens"])
        self.assertEqual(record["generation_total_tokens"], 16)

    def test_baseline_without_model_calls_records_zero_tokens(self):
        decision = DecisionResult("CLARIFY", "DETAILS_REQUIRED", "Clarify.", [], "")
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", False),
            patch.object(rag_service, "_search_documents", return_value=[]),
            patch.object(rag_service, "evaluate_request", return_value=decision),
        ):
            rag_service.answer_question("What is the support policy?")
        record = self.records()[-1]
        self.assertEqual(record["routing_mode"], "baseline")
        self.assertTrue(record["retrieval_executed"])
        self.assertIsNone(record["pre_router_outcome"])
        self.assertEqual(record["total_llm_tokens"], 0)

    def test_stage_latency_uses_elapsed_milliseconds(self):
        @token_metrics.track_request
        def request():
            with token_metrics.track_llm_call("pre_router") as observed:
                observed.update(prompt_eval_count=1, eval_count=1)
            with token_metrics.track_retrieval():
                pass
            with token_metrics.track_llm_call("generation") as observed:
                observed.update(prompt_eval_count=1, eval_count=1)
            return DecisionResult("RESPOND", "TEST", "Answer.", [], "")

        with patch.object(token_metrics.time, "perf_counter",
                          side_effect=[10, 11, 11.25, 12, 12.5, 13, 13.75, 14]):
            request()
        record = self.records()[-1]
        self.assertEqual(record["pre_router_latency_ms"], 250)
        self.assertEqual(record["retrieval_latency_ms"], 500)
        self.assertEqual(record["generation_latency_ms"], 750)
        self.assertEqual(record["total_request_latency_ms"], 4000)

    def test_failed_generation_records_unknown_tokens_and_no_final_decision(self):
        decision = DecisionResult("RESPOND", "EVIDENCE_SUPPORTED", "", [SOURCE], "", knowledge_sources=[SOURCE])
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", False),
            patch.object(rag_service, "_search_documents", return_value=[SOURCE]),
            patch.object(rag_service, "evaluate_request", return_value=decision),
            patch("llm.ollama_client.requests.post", side_effect=requests.ConnectionError("unavailable")),
        ):
            with self.assertRaises(requests.ConnectionError):
                rag_service.answer_question("What is the support policy?")
        record = self.records()[-1]
        self.assertIsNone(record["final_decision"])
        self.assertEqual(record["generation_llm_calls"], 1)
        self.assertIsNone(record["generation_total_tokens"])
        self.assertIsNone(record["total_llm_tokens"])

    def test_model_route_and_effective_override_are_recorded_separately(self):
        router = response({
            "response": '{"route":"CLARIFY","reason_code":"REQUEST_LOGGING","retrieval_required":false,"confidence":0.8}',
            "prompt_eval_count": 5, "eval_count": 2,
        })
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch("pre_router.pre_router_service.requests.post", return_value=router),
            patch.object(rag_service, "_search_documents", return_value=[]),
        ):
            rag_service.answer_question(
                "What should be logged so we can reconstruct why the assistant gave a support recommendation?"
            )
        record = self.records()[-1]
        self.assertEqual((record["pre_router_outcome"], record["effective_route"]), ("CLARIFY", "RETRIEVE"))
        self.assertEqual(record["pre_router_total_tokens"], 7)
        self.assertTrue(record["retrieval_executed"])

    def test_decision_log_link_correlates_without_changing_existing_csv(self):
        with patch.object(config, "ENABLE_LLM_PRE_ROUTER", True):
            result = rag_service.answer_question("Show the customer's email address.")
        logger.log_decision_interaction(
            result.decision, result.reason_code, "Question", None, result.sources, result.answer, result.next_step
        )
        summary, link = self.records()
        with logger.DECISION_LOG_FILE.open(encoding="utf-8", newline="") as file:
            row = next(csv.DictReader(file))
        self.assertEqual(link["record_type"], "decision_log_link")
        self.assertEqual(link["request_id"], summary["request_id"])
        self.assertEqual(link["decision_log_timestamp"], row["timestamp"])
        self.assertEqual(link["decision"], row["decision"])


if __name__ == "__main__":
    unittest.main()
