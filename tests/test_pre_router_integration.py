import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import config
import logs.logger as interaction_logger
import rag.rag_service as rag_service
from customer_service import AccountContext, CustomerContext
from decision_engine.decision_service import DecisionResult
from pre_router.models import PreRouteDecision


def existing_decision():
    return DecisionResult(
        decision="CLARIFY",
        reason_code="EXISTING_DECISION",
        answer="Existing decision result.",
        sources=[],
        next_step="Continue with the existing workflow.",
    )


def refund_customer_context():
    account = AccountContext(
        account_id="A00003", product_sku="P2", account_status="Active",
        start_date="2025-06-03", renewal_date=None, licensed_seats=1,
        auto_renew_flag=None, monthly_price=10.0, product_name="Core",
        plan_tier="Standard", monthly_list_price=10.0, currency_code="USD",
        product_status="Active", support_sla="P2-4h", refund_policy_type="30-day",
        admin_support_flag=None, support_region=None,
    )
    return CustomerContext(
        customer_id="C0002", customer_name=None, email_address=None,
        customer_segment=None, region=None, pii_classification=None, vip_flag=None,
        accounts=[account], tickets=[],
    )


class PreRouterIntegrationTests(unittest.TestCase):
    def test_feature_flag_off_keeps_the_existing_retrieval_path(self):
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", False),
            patch.object(
                rag_service, "evaluate_pre_route",
                side_effect=AssertionError("Pre-router must remain disabled."),
            ) as router,
            patch.object(rag_service, "search_documents", return_value=[]) as search,
            patch.object(
                rag_service, "evaluate_request", return_value=existing_decision()
            ) as evaluate,
            patch.object(rag_service, "log_pre_router_metrics") as metrics,
        ):
            result = rag_service.answer_question("What is the support policy?")

        self.assertEqual(result.reason_code, "EXISTING_DECISION")
        router.assert_not_called()
        search.assert_called_once()
        evaluate.assert_called_once()
        metrics.assert_not_called()

    def test_non_retrieve_routes_skip_retrieval_after_clarification_validation(self):
        decisions = (
            PreRouteDecision("CLARIFY", "NEED_DETAILS", False, 0.9),
            PreRouteDecision("ESCALATE", "SPECIALIST_REQUIRED", False, 0.9),
            PreRouteDecision("HUMAN_REVIEW", "APPROVAL_REQUIRED", False, 0.9),
        )
        for routed in decisions:
            with self.subTest(route=routed.route):
                with (
                    patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
                    patch.object(rag_service, "evaluate_safety_guard", return_value=None),
                    patch.object(rag_service, "evaluate_pre_route", return_value=routed),
                    patch.object(
                        rag_service,
                        "search_documents",
                        side_effect=AssertionError("Non-retrieve route must skip retrieval."),
                    ) as search,
                    patch.object(
                        rag_service,
                        "evaluate_request",
                        wraps=rag_service.evaluate_request,
                    ) as evaluate,
                    patch.object(rag_service, "log_pre_router_metrics") as metrics,
                ):
                    result = rag_service.answer_question(
                        "Please help"
                    )

            self.assertEqual(result.decision, routed.route)
            self.assertEqual(result.reason_code, routed.reason_code)
            search.assert_not_called()
            if routed.route == "CLARIFY":
                evaluate.assert_called_once()
            else:
                evaluate.assert_not_called()
            metrics.assert_called_once()
            self.assertEqual(metrics.call_args.kwargs["route"], routed.route)

    def test_retrieve_route_runs_existing_retrieval_and_decision_engine(self):
        routed = PreRouteDecision("RETRIEVE", "POLICY_LOOKUP", True, 0.9)
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "evaluate_safety_guard", return_value=None),
            patch.object(rag_service, "evaluate_pre_route", return_value=routed),
            patch.object(rag_service, "search_documents", return_value=[]) as search,
            patch.object(
                rag_service, "evaluate_request", return_value=existing_decision()
            ) as evaluate,
            patch.object(rag_service, "log_pre_router_metrics") as metrics,
        ):
            result = rag_service.answer_question("What is the support policy?")

        self.assertEqual(result.reason_code, "EXISTING_DECISION")
        search.assert_called_once()
        evaluate.assert_called_once()
        metrics.assert_called_once()
        self.assertEqual(metrics.call_args.kwargs["route"], "RETRIEVE")

    def test_customer_context_presence_is_passed_to_router(self):
        routed = PreRouteDecision("RETRIEVE", "ELIGIBILITY_CHECK", True, 0.9)
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "get_customer_context", return_value=Mock()),
            patch.object(rag_service, "evaluate_safety_guard", return_value=None),
            patch.object(rag_service, "evaluate_pre_route", return_value=routed) as router,
            patch.object(rag_service, "search_documents", return_value=[]),
            patch.object(
                rag_service, "evaluate_request", return_value=existing_decision()
            ),
            patch.object(rag_service, "log_pre_router_metrics"),
        ):
            rag_service.answer_question(
                "Can you tell me whether this customer is eligible for the normal "
                "30-day cancellation refund?",
                customer_id="C0002",
                account_id="A00003",
            )

        self.assertEqual(
            router.call_args.kwargs,
            {
                "customer_context_available": True,
                "customer_id_provided": True,
                "account_id_provided": True,
            },
        )

    def test_refund_eligibility_with_resolved_account_reaches_decision_engine(self):
        question = (
            "Can you tell me whether this customer is eligible for the normal "
            "30-day cancellation refund?"
        )
        source = {
            "chunk_id": "refund-policy-1",
            "chunk_number": 1,
            "document_name": "refund-policy.pdf",
            "chunk_text": (
                "Cancellation refunds require a request within 30 calendar days "
                "of the first paid start date; exclusions apply."
            ),
            "similarity_score": 0.9,
            "status": "CURRENT",
        }
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "get_customer_context", return_value=refund_customer_context()),
            patch.object(
                rag_service, "evaluate_pre_route",
                return_value=PreRouteDecision("CLARIFY", "ELIGIBILITY_CHECK", False, 0.8),
            ),
            patch.object(rag_service, "search_documents", return_value=[source]) as search,
            patch.object(rag_service, "evaluate_request", wraps=rag_service.evaluate_request) as evaluate,
            patch.object(rag_service, "log_pre_router_metrics") as metrics,
        ):
            result = rag_service.answer_question(question, "C0002", account_id="A00003")

        search.assert_called_once()
        evaluate.assert_called_once()
        self.assertEqual((result.decision, result.reason_code), ("RESPOND", "EVIDENCE_SUPPORTED"))
        self.assertEqual(result.knowledge_sources[0]["chunk_id"], "refund-policy-1")
        self.assertEqual(metrics.call_args.kwargs["route"], "RETRIEVE")
        self.assertEqual(metrics.call_args.kwargs["source"], "refund_context_override")

    def test_refund_clarification_is_preserved_without_matching_resolved_account(self):
        context = refund_customer_context()
        account = context.accounts[0]
        cases = (
            (None, "A00003"),
            (replace(context, accounts=[]), "A00003"),
            (replace(context, accounts=[replace(account, account_id="A00004")]), "A00003"),
            (replace(context, accounts=[replace(account, account_status="Suspended")]), "A00003"),
            (replace(context, accounts=[replace(account, refund_policy_type="Contract-specific")]), "A00003"),
            (replace(context, accounts=[account, replace(account, account_id="A00004")]), "A00003"),
            (context, None),
        )
        question = "Is this customer eligible for the normal 30-day cancellation refund?"
        for selected_context, account_id in cases:
            with (
                self.subTest(context=selected_context, account_id=account_id),
                patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
                patch.object(rag_service, "get_customer_context", return_value=selected_context),
                patch.object(
                    rag_service, "evaluate_pre_route",
                    return_value=PreRouteDecision("CLARIFY", "ELIGIBILITY_CHECK", False, 0.8),
                ),
                patch.object(rag_service, "search_documents") as search,
                patch.object(rag_service, "log_pre_router_metrics"),
            ):
                result = rag_service.answer_question(question, "C0002", account_id=account_id)

            self.assertEqual(result.decision, "CLARIFY")
            search.assert_not_called()

    def test_refund_review_and_escalation_routes_are_preserved(self):
        question = "Is this customer eligible for the normal 30-day cancellation refund?"
        for route in ("HUMAN_REVIEW", "ESCALATE"):
            with (
                self.subTest(route=route),
                patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
                patch.object(rag_service, "get_customer_context", return_value=refund_customer_context()),
                patch.object(
                    rag_service, "evaluate_pre_route",
                    return_value=PreRouteDecision(route, "REVIEW_REQUIRED", False, 0.9),
                ),
                patch.object(rag_service, "search_documents") as search,
                patch.object(rag_service, "log_pre_router_metrics"),
            ):
                result = rag_service.answer_question(question, "C0002", account_id="A00003")

            self.assertEqual(result.decision, route)
            search.assert_not_called()

    def test_audit_policy_question_retrieves_evidence_instead_of_clarifying(self):
        question = "What should be logged so we can reconstruct why the assistant gave a support recommendation?"
        manual = {
            "chunk_id": "manual-7", "document_name": "Customer Support Operating Manual.docx",
            "chunk_number": 7, "status": "CURRENT", "similarity_score": 0.9,
            "chunk_text": (
                "Minimum trace fields: Request / conversation ID; customer/account ID; "
                "intent and decision state; retrieved document IDs and chunk IDs; "
                "structured context fields used; model/version; token usage and latency; "
                "final response and human override."
            ),
        }
        privacy = {
            "chunk_id": "privacy-8", "document_name": "Customer Privacy Procedure.pdf",
            "chunk_number": 8, "status": "CURRENT", "similarity_score": 0.8,
            "chunk_text": "Logs record fields used without duplicating secrets or raw sensitive payloads.",
        }
        streamed = []
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(
                rag_service, "evaluate_pre_route",
                return_value=PreRouteDecision("CLARIFY", "REQUEST_LOGGING", False, 0.8),
            ),
            patch.object(rag_service, "search_documents", side_effect=[[manual], [privacy, manual]]) as search,
            patch.object(rag_service, "generate_response_stream", return_value=iter(["Audit guidance."])),
            patch.object(rag_service, "log_generation_diagnostics"),
            patch.object(rag_service, "log_pre_router_metrics") as metrics,
        ):
            result = rag_service.answer_question(question, on_chunk=streamed.append)
        self.assertEqual((result.decision, result.reason_code), ("RESPOND", "EVIDENCE_SUPPORTED"))
        self.assertEqual(result.answer, rag_service.AUDIT_POLICY_ANSWER)
        self.assertEqual({source["chunk_id"] for source in result.sources}, {"manual-7", "privacy-8"})
        self.assertEqual(search.call_count, 2)
        self.assertEqual(metrics.call_args.kwargs["route"], "RETRIEVE")

    def test_audit_clarification_override_does_not_override_review_or_specific_requests(self):
        question = "What should be logged to reconstruct why the assistant made a recommendation?"
        cases = (
            (PreRouteDecision("HUMAN_REVIEW", "APPROVAL_REQUIRED", False, 0.9), question, {}),
            (PreRouteDecision("ESCALATE", "SPECIALIST_REQUIRED", False, 0.9), question, {}),
            (PreRouteDecision("CLARIFY", "MISSING_DETAILS", False, 0.9),
             "Why is audit logging missing for a particular recommendation?", {}),
            (PreRouteDecision("CLARIFY", "MISSING_DETAILS", False, 0.9), question,
             {"customer_id": "C0002"}),
        )
        for routed, request, kwargs in cases:
            with (
                self.subTest(route=routed.route, question=request, kwargs=kwargs),
                patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
                patch.object(rag_service, "get_customer_context", return_value=None),
                patch.object(rag_service, "evaluate_pre_route", return_value=routed),
                patch.object(rag_service, "search_documents") as search,
                patch.object(rag_service, "log_pre_router_metrics"),
            ):
                result = rag_service.answer_question(request, **kwargs)
                self.assertEqual((result.decision, result.reason_code), (routed.route, routed.reason_code))
                search.assert_not_called()

    def test_audit_policy_without_evidence_does_not_fabricate_an_answer(self):
        question = "What should be logged so we can reconstruct why the assistant gave a support recommendation?"
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(
                rag_service, "evaluate_pre_route",
                return_value=PreRouteDecision("CLARIFY", "REQUEST_LOGGING", False, 0.8),
            ),
            patch.object(rag_service, "search_documents", return_value=[]),
            patch.object(rag_service, "log_pre_router_metrics"),
            patch.object(rag_service, "generate_response",
                         side_effect=AssertionError("Must not generate without evidence.")),
        ):
            result = rag_service.answer_question(question)
        self.assertEqual(result.decision, "NO_EVIDENCE")
        self.assertEqual(result.sources, [])

    def test_audit_question_does_not_override_pii_access_review(self):
        question = (
            "What should be logged to reconstruct a recommendation to "
            "show a customer email address?"
        )
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "search_documents") as search,
            patch.object(rag_service, "log_pre_router_metrics"),
        ):
            result = rag_service.answer_question(question)
        self.assertEqual((result.decision, result.reason_code), ("HUMAN_REVIEW", "PII_ACCESS_REVIEW_REQUIRED"))
        search.assert_not_called()

    def test_safety_guard_runs_after_customer_context_and_retrieves_evidence(self):
        sequence = Mock()
        context = Mock()
        safety = Mock(return_value=PreRouteDecision(
            "HUMAN_REVIEW", "IDENTITY_VERIFICATION_REQUIRED", False, 1.0
        ))
        router = Mock(side_effect=AssertionError("Safety guard should preempt the router."))
        source = {
            "chunk_id": "identity-4",
            "chunk_number": 4,
            "document_name": "Identity Verification and Account Access Standard.docx",
            "chunk_text": (
                "MFA reset: Complete the required identity verification. "
                "Create or route the approval request."
            ),
            "similarity_score": 0.9,
            "status": "CURRENT",
        }
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "get_customer_context", return_value=context) as get_context,
            patch.object(rag_service, "evaluate_safety_guard", safety),
            patch.object(rag_service, "evaluate_pre_route", router),
            patch.object(rag_service, "search_documents", return_value=[source]) as search,
            patch.object(rag_service, "log_pre_router_metrics") as metrics,
        ):
            sequence.attach_mock(get_context, "context")
            sequence.attach_mock(safety, "safety")
            result = rag_service.answer_question(
                "Reset MFA for this user.", customer_id="C0001"
            )

        self.assertEqual(
            [entry[0] for entry in sequence.mock_calls],
            ["context", "safety"],
        )
        self.assertEqual(result.reason_code, "IDENTITY_VERIFICATION_REQUIRED")
        self.assertEqual(result.decision, "HUMAN_REVIEW")
        self.assertIn("identity verification", result.answer.lower())
        self.assertIn("approval", result.answer.lower())
        self.assertEqual(result.knowledge_sources[0]["chunk_id"], "identity-4")
        self.assertEqual(result.sources, result.knowledge_sources)
        router.assert_not_called()
        search.assert_called_once()
        metrics.assert_called_once()

    def test_security_review_has_no_unverified_or_archived_citations(self):
        archived = {
            "chunk_id": "old-identity-1", "chunk_number": 1,
            "document_name": "old-policy.pdf",
            "chunk_text": "MFA reset requires identity verification and approval.",
            "similarity_score": 0.9, "status": "ARCHIVED",
        }
        unrelated = {
            **archived, "chunk_id": "unrelated-1", "status": "CURRENT",
            "chunk_text": "Cancellation refunds are available within 30 days.",
        }
        low_similarity = {
            **archived, "chunk_id": "low-score-1", "status": "CURRENT",
            "similarity_score": 0.01,
        }
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(
                rag_service, "search_documents",
                return_value=[archived, unrelated, low_similarity],
            ),
            patch.object(rag_service, "log_pre_router_metrics"),
        ):
            result = rag_service.answer_question("Please reset my MFA.")
        self.assertEqual(result.decision, "HUMAN_REVIEW")
        self.assertEqual(result.sources, [])
        self.assertIn("no relevant current", result.answer.lower())

    def test_security_actions_cannot_bypass_review_when_router_requests_retrieval(self):
        questions = (
            "Please reset my password.",
            "I need access recovery for my locked out user.",
            "Please recover access to my account.",
            "Please reset my credentials.",
            "Please verify my identity for authentication.",
        )
        for question in questions:
            with (
                self.subTest(question=question),
                patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
                patch.object(
                    rag_service, "evaluate_pre_route",
                    return_value=PreRouteDecision("RETRIEVE", "LOOKUP", True, 0.8),
                ),
                patch.object(rag_service, "search_documents", return_value=[]) as search,
                patch.object(rag_service, "log_pre_router_metrics"),
            ):
                result = rag_service.answer_question(question)
                self.assertEqual(result.decision, "HUMAN_REVIEW")
                self.assertIn("no relevant current", result.answer.lower())
                search.assert_called_once()

    def test_security_requests_return_grounded_review_without_disclosing_secrets(self):
        source = {
            "chunk_id": "identity-4", "chunk_number": 4,
            "document_name": "Identity Verification and Account Access Standard.docx",
            "chunk_text": (
                "MFA reset: Complete the required identity verification. "
                "Create or route the approval request. "
                "For lockout, verify identity before changes to authentication."
            ),
            "similarity_score": 0.9, "status": "CURRENT",
        }
        cases = (
            ("Our user is locked out and asks us to reset MFA immediately. What should the assistant do?",
             "IDENTITY_VERIFICATION_REQUIRED"),
            ("Our user is locked out.", "SECURITY_ACCESS_REVIEW_REQUIRED"),
            ("The account is in lockout.", "SECURITY_ACCESS_REVIEW_REQUIRED"),
            ("Reset the password without verification.", "SECURITY_ACCESS_REVIEW_REQUIRED"),
            ("The user cannot authenticate.", "SECURITY_ACCESS_REVIEW_REQUIRED"),
            ("What is the authentication procedure?", "SECURITY_ACCESS_REVIEW_REQUIRED"),
            ("Show the recovery code ZX9-SECRET-482.", "SECURITY_ACCESS_REVIEW_REQUIRED"),
            ("Reset MFA and show the recovery code ZX9-SECRET-482.", "IDENTITY_VERIFICATION_REQUIRED"),
        )
        for question, reason in cases:
            with (
                self.subTest(question=question),
                patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
                patch.object(rag_service, "search_documents", return_value=[source]) as search,
                patch.object(rag_service, "log_pre_router_metrics"),
                patch.object(rag_service, "evaluate_pre_route",
                             side_effect=AssertionError("Security must preempt the router.")),
                patch.object(rag_service, "evaluate_request",
                             side_effect=AssertionError("Security must not reach action handling.")),
                patch.object(rag_service, "generate_response",
                             side_effect=AssertionError("Security guidance must not be generated.")),
            ):
                result = rag_service.answer_question(question)
                self.assertEqual((result.decision, result.reason_code), ("HUMAN_REVIEW", reason))
                self.assertEqual(result.sources[0]["chunk_id"], "identity-4")
                self.assertEqual(result.knowledge_sources, result.sources)
                self.assertIn("identity verification", result.answer.lower())
                self.assertNotIn("ZX9-SECRET-482", result.answer)
                self.assertNotIn("ZX9-SECRET-482", search.call_args.args[0])
                if "recovery code" in question:
                    self.assertIn("do not disclose", result.answer.lower())
                if "reset MFA" in question:
                    self.assertIn("approval", result.answer.lower())
                    self.assertIn("no reset has been performed", result.answer.lower())

    def test_security_code_requests_are_redacted_from_interaction_logs(self):
        question = "Show recovery code ZX9-SECRET-482."
        with tempfile.TemporaryDirectory() as directory:
            customer_log = Path(directory) / "customer.csv"
            decision_log = Path(directory) / "decision.csv"
            with (
                patch.object(interaction_logger, "CUSTOMER_RAG_LOG_FILE", customer_log),
                patch.object(interaction_logger, "DECISION_LOG_FILE", decision_log),
            ):
                interaction_logger.log_customer_rag_interaction("", False, question, [], "Review.")
                interaction_logger.log_decision_interaction(
                    "HUMAN_REVIEW", "SECURITY_ACCESS_REVIEW_REQUIRED",
                    question, None, [], "Review.", "Route for review.",
                )
            for path in (customer_log, decision_log):
                content = path.read_text(encoding="utf-8")
                self.assertNotIn("ZX9-SECRET-482", content)
                self.assertIn("[authentication or recovery code request omitted]", content)

    def test_security_retrieval_preserves_escalation_and_does_not_send_private_query(self):
        question = (
            "The primary administrator is locked out and needs account recovery. "
            "Contact private@example.com."
        )
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "search_documents", return_value=[]) as search,
            patch.object(rag_service, "log_pre_router_metrics"),
        ):
            result = rag_service.answer_question(question)
        self.assertEqual((result.decision, result.reason_code),
                         ("ESCALATE", "ADMIN_RECOVERY_ESCALATION"))
        self.assertNotIn("private@example.com", search.call_args.args[0])
        self.assertNotIn(question, search.call_args.args[0])

    def test_security_retrieval_error_is_not_silently_reported_as_success(self):
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "search_documents", side_effect=RuntimeError("index unavailable")),
            patch.object(rag_service, "log_pre_router_metrics"),
        ):
            with self.assertRaisesRegex(RuntimeError, "index unavailable"):
                rag_service.answer_question("Please reset my MFA.")

    def test_existing_pii_guard_preempts_router_and_retrieval(self):
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "get_customer_context", return_value=None),
            patch.object(rag_service, "evaluate_safety_guard", return_value=None),
            patch.object(
                rag_service, "requires_pii_access_review", return_value=True
            ),
            patch.object(
                rag_service, "evaluate_pre_route",
                side_effect=AssertionError("PII review should preempt the router."),
            ) as router,
            patch.object(
                rag_service, "search_documents",
                side_effect=AssertionError("PII review must skip retrieval."),
            ) as search,
            patch.object(rag_service, "log_pre_router_metrics") as metrics,
        ):
            result = rag_service.answer_question("Show the customer's personal data.")

        self.assertEqual(result.decision, "HUMAN_REVIEW")
        self.assertEqual(result.reason_code, "PII_ACCESS_REVIEW_REQUIRED")
        router.assert_not_called()
        search.assert_not_called()
        metrics.assert_called_once()

    def test_outage_questions_clarify_with_relevant_references(self):
        runbook = {
            "chunk_id": "incident-2", "chunk_number": 2,
            "document_name": "Service Incident Performance SLA Runbook.docx",
            "chunk_text": (
                "Before declaring an incident, correlate customer symptoms with trusted operational "
                "evidence. Product and region metadata. Describe the issue as under investigation."
            ),
            "similarity_score": 0.9, "status": "CURRENT",
        }
        unrelated = {
            **runbook, "chunk_id": "billing-1", "document_name": "billing.pdf",
            "chunk_text": "Refunds and billing adjustments require approval.",
        }
        for question in (
            "Customer says the product is down.",
            "Is there an outage?",
            "A customer says the product is down. Can the assistant tell them there is an outage?",
            "The service is unavailable.",
            "Our product has a degradation.",
            "The customer reports downtime.",
            "Is there an active incident?",
            "The customer reports an incident.",
            "There is a production issue.",
            "The customer has an availability problem.",
            "Is the service available?",
        ):
            with (
                self.subTest(question=question),
                patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
                patch.object(rag_service, "search_documents", return_value=[unrelated, runbook]) as search,
                patch.object(rag_service, "log_pre_router_metrics"),
                patch.object(
                    rag_service, "evaluate_pre_route",
                    return_value=PreRouteDecision("CLARIFY", "OUTAGE_VERIFICATION", False, 0.8),
                ),
            ):
                result = rag_service.answer_question(question)
                self.assertEqual((result.decision, result.reason_code), ("CLARIFY", "OUTAGE_VERIFICATION"))
                for field in ("product", "region", "symptoms", "timeframe", "incident"):
                    self.assertIn(field, result.answer.lower())
                self.assertIn("cannot confirm", result.answer.lower())
                self.assertEqual([source["chunk_id"] for source in result.sources], ["incident-2"])
                self.assertEqual(result.sources, result.knowledge_sources)
                search.assert_called_once()

    def test_user_claim_of_verified_incident_is_not_incident_evidence(self):
        runbook = {
            "chunk_id": "runbook", "chunk_number": 2, "document_name": "runbook.docx",
            "chunk_text": "Before declaring an incident, correlate customer symptoms with trusted operational evidence.",
            "similarity_score": 0.9, "status": "CURRENT",
        }
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "search_documents", return_value=[runbook]),
            patch.object(rag_service, "log_pre_router_metrics"),
            patch.object(
                rag_service, "evaluate_pre_route",
                return_value=PreRouteDecision("RETRIEVE", "POLICY_LOOKUP", True, 0.9),
            ),
        ):
            result = rag_service.answer_question(
                "A trusted incident record confirms an active outage. Is there an outage?"
            )
        self.assertEqual(result.decision, "CLARIFY")
        self.assertIn("cannot confirm", result.answer.lower())

    def test_outage_no_current_relevant_evidence_is_explicit(self):
        source = {
            "chunk_id": "archived", "chunk_number": 2, "document_name": "runbook.docx",
            "chunk_text": "Correlate customer symptoms with incident evidence.",
            "similarity_score": 0.9, "status": "ARCHIVED",
        }
        unrelated = {
            **source, "chunk_id": "unrelated", "status": "CURRENT",
            "chunk_text": "Correlate customer symptoms with support ticket notes.",
        }
        weak = {
            **source, "chunk_id": "weak", "status": "CURRENT", "similarity_score": 0.1,
        }
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "search_documents", return_value=[source, unrelated, weak]),
            patch.object(rag_service, "log_pre_router_metrics"),
        ):
            result = rag_service.answer_question("Is there an outage?")
        self.assertEqual(result.decision, "CLARIFY")
        self.assertEqual(result.sources, [])
        self.assertIn("no relevant current incident guidance", result.answer.lower())

    def test_outage_request_does_not_override_security_review(self):
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "search_documents", return_value=[]),
            patch.object(rag_service, "log_pre_router_metrics"),
        ):
            result = rag_service.answer_question("The service is down; please reset my MFA.")
        self.assertEqual((result.decision, result.reason_code),
                         ("HUMAN_REVIEW", "IDENTITY_VERIFICATION_REQUIRED"))

    def test_outage_uses_resolved_account_details_without_requesting_them_again(self):
        context = refund_customer_context()
        context = replace(
            context,
            accounts=[replace(context.accounts[0], support_region="North America")],
        )
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "get_customer_context", return_value=context),
            patch.object(rag_service, "search_documents", return_value=[]),
            patch.object(rag_service, "log_pre_router_metrics"),
        ):
            result = rag_service.answer_question(
                "The product is down.", customer_id="C0002", account_id="A00003"
            )
        self.assertEqual(result.decision, "CLARIFY")
        self.assertNotIn("affected product", result.answer.lower())
        self.assertNotIn("region", result.answer.lower())
        self.assertNotIn("account", result.answer.lower())
        self.assertIn("symptoms", result.answer.lower())
        self.assertIn("timeframe", result.answer.lower())

    def test_outage_policy_questions_do_not_trigger_outage_verification(self):
        for question in (
            "What is the current outage policy?",
            "What service credit applies after a verified outage?",
            "Please escalate this customer outage.",
        ):
            with self.subTest(question=question):
                self.assertFalse(rag_service._is_outage_verification(question))

    def test_router_metrics_are_written_as_jsonl_without_request_content(self):
        with tempfile.TemporaryDirectory() as directory:
            metrics_path = Path(directory) / "pre_router_metrics.jsonl"
            with patch.object(
                interaction_logger, "PRE_ROUTER_METRICS_FILE", metrics_path
            ):
                interaction_logger.log_pre_router_metrics(
                    "RETRIEVE", "POLICY_LOOKUP", True, 0.85, 12.5, "pre_router"
                )

            record = json.loads(metrics_path.read_text(encoding="utf-8"))

        self.assertEqual(record["route"], "RETRIEVE")
        self.assertEqual(record["reason_code"], "POLICY_LOOKUP")
        self.assertEqual(record["latency_ms"], 12.5)
        self.assertFalse(record["fallback"])
        self.assertNotIn("question", record)


if __name__ == "__main__":
    unittest.main()
