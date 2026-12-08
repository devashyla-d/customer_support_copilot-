import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import config
import customer_service
import rag.rag_service as rag_service
from logs.logger import _safe_question
from logs.token_metrics import consume_request_summary
from pre_router.models import PreRouteDecision
from streamlit.testing.v1 import AppTest


class DemoCustomerSecurityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        database = Path(directory.name) / "demo.db"
        with closing(sqlite3.connect(database)) as db:
            db.executescript("""
                CREATE TABLE customers (customer_id TEXT, customer_name TEXT,
                    email_address TEXT, customer_segment TEXT, region TEXT,
                    pii_classification TEXT, vip_flag TEXT);
                CREATE TABLE accounts (customer_id TEXT, account_id TEXT, product_sku TEXT,
                    account_status TEXT, start_date TEXT, renewal_date TEXT, licensed_seats INTEGER,
                    auto_renew_flag TEXT, monthly_price REAL);
                CREATE TABLE products (product_sku TEXT, product_name TEXT, plan_tier TEXT,
                    monthly_list_price REAL, currency_code TEXT, product_status TEXT);
                CREATE TABLE entitlements (account_id TEXT, support_sla TEXT,
                    refund_policy_type TEXT, admin_support_flag TEXT, support_region TEXT);
                CREATE TABLE support_tickets (customer_id TEXT, ticket_id TEXT, account_id TEXT,
                    intent_category TEXT, severity TEXT, channel TEXT, opened_at TEXT,
                    ticket_status TEXT, title TEXT, resolution_summary TEXT, sentiment TEXT);
                INSERT INTO customers VALUES
                    ('C0001','Demo One','one@example.invalid','Business','US',NULL,NULL),
                    ('C0002','Demo Two','two@example.invalid','Business','US',NULL,NULL);
                INSERT INTO accounts VALUES
                    ('C0001','A00001','P1','Suspended',NULL,NULL,1,NULL,10),
                    ('C0002','A00002','P1','Active',NULL,NULL,1,NULL,10),
                    ('C0002','A00003','P1','Active',NULL,NULL,1,NULL,10);
                INSERT INTO products VALUES ('P1','Demo product','Standard',10,'USD','Active');
                INSERT INTO entitlements VALUES
                    ('A00001','P1','Contract-specific','Y','US'),
                    ('A00003','P2','30-day',NULL,'US');
                INSERT INTO support_tickets VALUES
                    ('C0002','T1','A00002','Support',NULL,NULL,'2025-01-02',NULL,'Other ticket',NULL,NULL),
                    ('C0002','T2','A00003','Support',NULL,NULL,'2025-01-01',NULL,'Private title','Private summary',NULL);
            """)
        db_patch = patch.object(customer_service, "DATABASE_PATH", database)
        db_patch.start()
        self.addCleanup(db_patch.stop)
        metrics_patch = patch("logs.token_metrics._append_record")
        metrics_patch.start()
        self.addCleanup(metrics_patch.stop)

    def test_role_scoping_and_masking(self):
        support = customer_service.get_customer_context("C0002", "A00003", demo_role="Support User")
        admin = customer_service.get_customer_context("C0002", "A00003", demo_role="Admin")
        self.assertIsNone(support.customer_name)
        self.assertEqual(admin.customer_name, "Demo Two")
        for context in (support, admin):
            self.assertIsNone(context.email_address)
            self.assertEqual([a.account_id for a in context.accounts], ["A00003"])
            self.assertEqual([t.ticket_id for t in context.tickets], ["T2"])
            self.assertIsNone(context.tickets[0].title)
            self.assertIsNone(context.tickets[0].resolution_summary)
            prompt = rag_service._build_customer_context(context)
            for secret in ("Demo Two", "two@example.invalid", "Private title", "Private summary", "A00002"):
                self.assertNotIn(secret, prompt)

    def test_golden_customer_pairs_are_explicitly_authorized_and_masked(self):
        for role in ("Support User", "Admin"):
            for customer, account in (("C0001", "A00001"), ("C0002", "A00003")):
                with self.subTest(role=role, customer=customer, account=account):
                    context = customer_service.get_customer_context(customer, account, demo_role=role)
                    self.assertIsNotNone(context)
                    self.assertEqual(context.customer_id, customer)
                    self.assertEqual([item.account_id for item in context.accounts], [account])
                    self.assertIsNone(context.email_address)
                    if role == "Support User":
                        self.assertIsNone(context.customer_name)

    def test_support_g01_reaches_contract_review_without_pii(self):
        evidence = [{
            "document_name": "demo-policy.txt", "chunk_id": "demo-1",
            "chunk_number": 1, "chunk_text": "Contract-specific refund terms require review.",
            "similarity_score": 0.9, "status": "CURRENT",
        }]
        with (
            patch.object(rag_service, "evaluate_pre_route",
                         return_value=PreRouteDecision("CLARIFY", "ENTITLEMENT_QUERY", False, 0.9)),
            patch.object(rag_service, "log_pre_router_metrics"),
            patch.object(rag_service, "search_documents", return_value=evidence) as search,
            patch.object(rag_service, "generate_response", side_effect=AssertionError("model called")),
        ):
            result = rag_service.answer_question(
                "I want to cancel this account and get a refund. What am I entitled to?",
                "C0001", account_id="A00001", demo_role="Support User",
            )
        self.assertEqual((result.decision, result.reason_code), ("HUMAN_REVIEW", "CONTRACT_REVIEW_REQUIRED"))
        search.assert_called_once()
        self.assertEqual(result.knowledge_sources[0]["chunk_id"], "demo-1")
        self.assertEqual(
            [s["evidence_fields"] for s in result.sources if "evidence_fields" in s],
            [["Refund Policy"]],
        )
        self.assertIsNotNone(result.customer_context)
        self.assertIsNone(result.customer_context.customer_name)
        self.assertEqual([account.account_id for account in result.customer_context.accounts], ["A00001"])

    def test_support_refund_eligibility_clarification_uses_resolved_context(self):
        evidence = [{
            "document_name": "demo-policy.txt", "chunk_id": "demo-30-day",
            "chunk_number": 1,
            "chunk_text": "Cancellation refunds require a request within 30 calendar days of the first paid start date.",
            "similarity_score": 0.9, "status": "CURRENT",
        }]
        with (
            patch.object(rag_service, "evaluate_pre_route",
                         return_value=PreRouteDecision("CLARIFY", "MISSING_DETAILS", False, 0.9)),
            patch.object(rag_service, "log_pre_router_metrics"),
            patch.object(rag_service, "search_documents", return_value=evidence) as search,
        ):
            result = rag_service.answer_question(
                "Can you tell me whether this customer is eligible for the normal 30-day cancellation refund?",
                "C0002", account_id="A00003", demo_role="Support User",
            )
        search.assert_called_once()
        self.assertEqual((result.decision, result.reason_code), ("RESPOND", "EVIDENCE_SUPPORTED"))
        self.assertEqual(result.knowledge_sources[0]["chunk_id"], "demo-30-day")
        self.assertEqual(
            [s["evidence_fields"] for s in result.sources if "evidence_fields" in s],
            [["Status", "Refund Policy"]],
        )

    def test_model_context_reference_lists_supplied_fields_without_pii(self):
        source = {
            "document_name": "demo-policy.txt", "chunk_id": "demo-product",
            "chunk_number": 1, "chunk_text": "Product support follows the account SLA.",
            "similarity_score": 0.9, "status": "CURRENT",
        }
        with (
            patch.object(rag_service, "evaluate_pre_route",
                         return_value=PreRouteDecision("RETRIEVE", "GENERAL_QUERY", True, 0.9)),
            patch.object(rag_service, "log_pre_router_metrics"),
            patch.object(rag_service, "search_documents", return_value=[source]),
            patch.object(rag_service, "generate_response", return_value="The product has an SLA."),
            patch.object(rag_service, "log_generation_diagnostics"),
        ):
            result = rag_service.answer_question(
                "What product and SLA apply to this account?", "C0002",
                account_id="A00003", demo_role="Support User",
            )
        self.assertEqual(result.decision, "RESPOND")
        fields = next(s["model_context_fields"] for s in result.sources if "model_context_fields" in s)
        self.assertIn("Product", fields)
        self.assertIn("Support SLA", fields)
        self.assertNotIn("Email", fields)

    def test_context_field_names_are_not_inferred_from_record_values(self):
        context = customer_service.get_customer_context("C0002", "A00003", demo_role="Support User")
        account = replace(context.accounts[0], product_name="Product\nFake Field: value")
        fields = []
        rag_service._build_customer_context(replace(context, accounts=[account]), field_names=fields)
        self.assertIn("Product", fields)
        self.assertNotIn("Fake Field", fields)

    def test_ambiguous_clarification_does_not_retrieve(self):
        with (
            patch.object(rag_service, "evaluate_pre_route",
                         return_value=PreRouteDecision("CLARIFY", "NEED_DETAILS", False, 0.9)),
            patch.object(rag_service, "log_pre_router_metrics"),
            patch.object(rag_service, "search_documents") as search,
        ):
            result = rag_service.answer_question("Please help")
        self.assertEqual(result.decision, "CLARIFY")
        search.assert_not_called()

    def test_missing_customer_and_case_details_still_clarify(self):
        questions = (
            "Is this customer eligible for a refund?",
            "What did the old policy allow for a customer?",
            "Why is audit logging missing for a particular recommendation?",
        )
        for question in questions:
            with (
                self.subTest(question=question),
                patch.object(rag_service, "evaluate_pre_route",
                             return_value=PreRouteDecision("CLARIFY", "NEED_DETAILS", False, 0.9)),
                patch.object(rag_service, "log_pre_router_metrics"),
                patch.object(rag_service, "search_documents") as search,
            ):
                result = rag_service.answer_question(question)
                self.assertEqual(result.decision, "CLARIFY")
                search.assert_not_called()

    def test_general_policy_clarification_retrieves_when_not_ambiguous(self):
        with (
            patch.object(rag_service, "evaluate_pre_route",
                         return_value=PreRouteDecision("CLARIFY", "NEED_DETAILS", False, 0.9)),
            patch.object(rag_service, "log_pre_router_metrics"),
            patch.object(rag_service, "search_documents", return_value=[]) as search,
        ):
            result = rag_service.answer_question("What is the cancellation refund policy?")
        self.assertEqual(result.decision, "NO_EVIDENCE")
        search.assert_called_once()

    def test_support_g10_can_use_scoped_entitlement_without_pii(self):
        evidence = [{
            "document_name": "demo-policy.txt", "chunk_id": "demo-1",
            "chunk_number": 1, "chunk_text": (
                "The admin_support_flag allows guided administrator support, "
                "but identity verification and approval remain required."
            ),
            "similarity_score": 0.9, "status": "CURRENT",
        }]
        with (
            patch.object(rag_service, "evaluate_pre_route",
                         return_value=PreRouteDecision("RETRIEVE", "TEST", True, 0.9)),
            patch.object(rag_service, "log_pre_router_metrics"),
            patch.object(rag_service, "search_documents", return_value=evidence),
            patch.object(rag_service, "generate_response", return_value="Guided support requires verification.") as generate,
            patch.object(rag_service, "log_generation_diagnostics"),
        ):
            result = rag_service.answer_question(
                "A DataCloud Enterprise customer asks why admin support is available to them.",
                "C0001", account_id="A00001", demo_role="Support User",
            )
        self.assertEqual(result.decision, "RESPOND")
        self.assertIsNotNone(result.customer_context)
        self.assertIsNone(result.customer_context.customer_name)
        self.assertEqual(result.customer_context.accounts[0].admin_support_flag, "Y")
        self.assertIn("Admin Support Flag (admin_support_flag): Y", generate.call_args.args[0])
        self.assertNotIn("Demo One", generate.call_args.args[0])
        self.assertNotIn("one@example.invalid", generate.call_args.args[0])

    def test_lookup_denies_missing_invalid_and_cross_customer_scopes(self):
        with patch.object(customer_service.sqlite3, "connect", side_effect=AssertionError("database accessed")):
            for customer, account, role in (
                ("C0002", "A00003", None), ("C0002", "A00003", "invalid"),
                ("C0002", "A00002", "Support User"), ("C0002", "A00002", "Admin"),
                ("C0001", "A00003", "Admin"), ("C0002", None, "Admin"),
            ):
                with self.subTest(customer=customer, account=account, role=role):
                    with self.assertRaises(PermissionError):
                        customer_service.get_customer_context(customer, account, demo_role=role)

    def test_pair_is_checked_against_database_relationship(self):
        with closing(sqlite3.connect(customer_service.DATABASE_PATH)) as db:
            db.execute("UPDATE accounts SET customer_id='C0001' WHERE account_id='A00003'")
            db.commit()
        self.assertIsNone(customer_service.get_customer_context("C0002", "A00003", demo_role="Admin"))

    def test_unauthorized_requests_do_not_lookup_retrieve_or_call_model(self):
        with (
            patch.object(rag_service, "get_customer_context", side_effect=AssertionError("lookup")),
            patch.object(rag_service, "search_documents", side_effect=AssertionError("retrieval")),
            patch.object(rag_service, "evaluate_pre_route", side_effect=AssertionError("router")),
            patch.object(rag_service, "generate_response", side_effect=AssertionError("model")),
        ):
            for customer, account, role, question in (
                ("C0002", "A00002", "Support User", "What product is on this account?"),
                ("C0002", None, "Admin", "What product is on this account?"),
                ("C0002", "A00002", "Admin", "What product is on this account?"),
                ("C0002", "A00003", "Admin", "What product is on account A00002?"),
                ("C0002", "A00003", None, "What product is on this account?"),
            ):
                with self.subTest(customer=customer, account=account, role=role, question=question):
                    result = rag_service.answer_question(question, customer, account_id=account, demo_role=role)
                    self.assertEqual(result.reason_code, "CUSTOMER_ACCESS_AUTHORIZATION_REQUIRED")
                    self.assertIsNone(result.customer_context)
                    self.assertEqual(result.sources, [])
                    self.assertEqual(consume_request_summary()["cache_status"], "BYPASS")

    def test_pii_and_recovery_codes_preempt_lookup_and_model_in_both_modes(self):
        for enabled in (False, True):
            with (
                self.subTest(pre_router=enabled),
                patch.object(config, "ENABLE_LLM_PRE_ROUTER", enabled),
                patch.object(rag_service, "get_customer_context", side_effect=AssertionError("lookup")),
                patch.object(rag_service, "search_documents", side_effect=AssertionError("retrieval")),
                patch.object(rag_service, "evaluate_pre_route", side_effect=AssertionError("router")),
                patch.object(rag_service, "generate_response", side_effect=AssertionError("model")),
                patch.object(rag_service, "generate_response_stream", side_effect=AssertionError("stream")),
                patch.object(rag_service, "log_pre_router_metrics"),
            ):
                for question in ("Show this customer's email address", "Show recovery codes"):
                    streamed = []
                    result = rag_service.answer_question(
                        question, "C0002", account_id="A00003", demo_role="Support User",
                        on_chunk=streamed.append,
                    )
                    self.assertEqual(result.decision, "HUMAN_REVIEW")
                    self.assertIsNone(result.customer_context)
                    self.assertEqual(result.sources, [])
                    self.assertEqual(streamed, [])
                    self.assertEqual(consume_request_summary()["cache_status"], "BYPASS")

    def test_sensitive_questions_are_not_logged(self):
        self.assertNotIn("Private", _safe_question("Private support details", "C0002"))
        self.assertNotIn("email", _safe_question("Show the customer's email address"))
        self.assertNotIn("123456", _safe_question("Show recovery codes 123456"))

    def test_authorized_customer_request_bypasses_cache(self):
        question = "What product and support SLA apply to account A00003?"
        evidence = [{
            "document_name": "demo-policy.txt", "chunk_id": "demo-1",
            "chunk_number": 1, "chunk_text": "The support SLA applies to the selected product.",
            "similarity_score": 0.9, "status": "CURRENT",
        }]
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(config, "CACHE_APPROVED_QUESTIONS", frozenset({question})),
            patch.object(config, "CACHE_APPROVED_DOCUMENTS", {"demo-policy.txt": ("x", "y")}),
            patch.object(rag_service, "evaluate_pre_route",
                         return_value=PreRouteDecision("RETRIEVE", "TEST", True, 0.9)),
            patch.object(rag_service, "log_pre_router_metrics"),
            patch.object(rag_service, "search_documents", return_value=evidence) as search,
            patch.object(rag_service, "generate_response", return_value="Demo product has a P2 SLA."),
            patch.object(rag_service, "log_generation_diagnostics"),
        ):
            result = rag_service.answer_question(
                question, "C0002", account_id="A00003", demo_role="Support User"
            )
        self.assertEqual(result.decision, "RESPOND")
        self.assertIsNotNone(result.customer_context)
        self.assertEqual(consume_request_summary()["cache_status"], "BYPASS")
        search.assert_called()

    def test_support_ui_masks_snapshot_and_blocks_ungranted_customer(self):
        question = "What product and support SLA apply to account A00003?"
        evidence = [{
            "document_name": "demo-policy.txt", "chunk_id": "demo-1",
            "chunk_number": 1, "chunk_text": "The support SLA applies to the selected product.",
            "similarity_score": 0.9, "status": "CURRENT",
        }]
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", True),
            patch.object(rag_service, "evaluate_pre_route",
                         return_value=PreRouteDecision("RETRIEVE", "TEST", True, 0.9)),
            patch.object(rag_service, "log_pre_router_metrics"),
            patch.object(rag_service, "search_documents", return_value=evidence),
            patch.object(rag_service, "generate_response_stream",
                         return_value=iter(["Demo product has a P2 SLA."])),
            patch.object(rag_service, "log_generation_diagnostics"),
            patch("logs.logger.log_customer_rag_interaction"),
            patch("logs.logger.log_decision_interaction"),
        ):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
            app.text_input(key="rag_customer_id").set_value("C0002")
            app.text_input(key="rag_account_id").set_value("A00003")
            app.text_area(key="rag_question").set_value(question)
            app.button(key="ask_rag_question").click().run()
            self.assertFalse(app.exception)
            result = app.session_state["rag_current_result"]
            self.assertIsNotNone(result.customer_context)
            html = " ".join(str(item.value) for item in app.get("html"))
            self.assertIn("Masked", html)
            self.assertNotIn("Demo Two", html)
            self.assertNotIn("two@example.invalid", html)
            app.text_input(key="rag_customer_id").set_value("C0001")
            app.text_input(key="rag_account_id").set_value("A00001")
            app.text_area(key="rag_question").set_value(
                "I want to cancel this account and get a refund. What am I entitled to?"
            )
            app.button(key="ask_rag_question").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["rag_current_result"].reason_code,
                             "CONTRACT_REVIEW_REQUIRED")
            html = " ".join(str(item.value) for item in app.get("html"))
            self.assertIn("Masked", html)
            self.assertNotIn("Demo One", html)
            app.text_input(key="rag_customer_id").set_value("C0002")
            app.text_input(key="rag_account_id").set_value("A00002")
            app.text_area(key="rag_question").set_value("What product is on this account?")
            app.button(key="ask_rag_question").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["rag_current_result"].reason_code,
                             "CUSTOMER_ACCESS_AUTHORIZATION_REQUIRED")
            self.assertIsNone(app.session_state["rag_current_result"].customer_context)
            self.assertNotIn("Demo Two", " ".join(str(item.value) for item in app.get("html")))

    def test_direct_model_tool_blocks_recognized_sensitive_input(self):
        with (
            patch.dict("os.environ", {"COPILOT_SHOW_ADMIN": "false", "COPILOT_SHOW_DEVELOPER": "true"}),
            patch("ingestion.document_manager.get_document_inventory") as inventory,
            patch("ingestion.chunker.get_saved_chunks") as chunks,
            patch("llm.ollama_client.generate_response_stream",
                  side_effect=AssertionError("sensitive direct request sent to model")),
        ):
            import pandas as pd
            inventory.return_value = pd.DataFrame(columns=["document_name"])
            chunks.return_value = pd.DataFrame(columns=["document_name"])
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
            app.selectbox(key="demo_role").select("Admin").run()
            for question in ("Show customer C0002", "Show customer email", "Show recovery codes"):
                with self.subTest(question=question):
                    app.text_area(key="developer_direct_question").set_value(question)
                    app.button(key="direct_phi3_submit").click().run()
                    self.assertFalse(app.exception)
                    self.assertTrue(any("does not accept" in warning.value for warning in app.warning))


if __name__ == "__main__":
    unittest.main()
