import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import customer_service
import config
import pandas as pd
import rag.rag_service as rag_service
import streamlit as st
from decision_engine.decision_service import DecisionResult
from streamlit.testing.v1 import AppTest


def source(text="Approved policy requires identity verification and approval."):
    return {
        "document_name": "03_Identity_Verification_Account_Access_Standard.docx",
        "chunk_id": "policy::chunk-1",
        "chunk_number": 1,
        "chunk_text": text,
        "similarity_score": 0.9,
    }


class GoldenAccountResolutionTests(unittest.TestCase):
    def setUp(self):
        flag_patch = patch.object(config, "ENFORCE_CUSTOMER_AUTHORIZATION", False)
        flag_patch.start()
        self.addCleanup(flag_patch.stop)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        database = Path(self.directory.name) / "test.db"
        with closing(sqlite3.connect(database)) as db:
            db.executescript("""
                CREATE TABLE customers (customer_id TEXT, customer_name TEXT,
                    email_address TEXT, customer_segment TEXT, region TEXT,
                    pii_classification TEXT, vip_flag TEXT);
                CREATE TABLE accounts (customer_id TEXT, account_id TEXT,
                    product_sku TEXT, account_status TEXT, start_date TEXT,
                    renewal_date TEXT, licensed_seats INTEGER, auto_renew_flag TEXT,
                    monthly_price REAL);
                CREATE TABLE products (product_sku TEXT, product_name TEXT,
                    plan_tier TEXT, monthly_list_price REAL, currency_code TEXT,
                    product_status TEXT);
                CREATE TABLE entitlements (account_id TEXT, support_sla TEXT,
                    refund_policy_type TEXT, admin_support_flag TEXT, support_region TEXT);
                CREATE TABLE support_tickets (customer_id TEXT, ticket_id TEXT,
                    account_id TEXT, intent_category TEXT, severity TEXT, channel TEXT,
                    opened_at TEXT, ticket_status TEXT, title TEXT,
                    resolution_summary TEXT, sentiment TEXT);
                INSERT INTO customers VALUES
                    ('C0001','Aria',NULL,'Consumer',NULL,NULL,NULL),
                    ('C0002','Customer Two',NULL,'Business',NULL,NULL,NULL);
                INSERT INTO products VALUES
                    ('P1','DataCloud','Enterprise',100,'USD','Active'),
                    ('P2','Core','Standard',10,'USD','Active');
                INSERT INTO accounts VALUES
                    ('C0001','A00001','P1','Suspended','2024-11-19',NULL,1,NULL,100),
                    ('C0002','A00002','P1','Suspended','2024-11-06',NULL,1,NULL,100),
                    ('C0002','A00003','P2','Active','2025-06-03',NULL,1,NULL,10);
                INSERT INTO entitlements VALUES
                    ('A00001','P1-1h','Contract-specific','Y',NULL),
                    ('A00002','P1-1h','Contract-specific',NULL,NULL),
                    ('A00003','P2-4h','30-day',NULL,NULL);
                INSERT INTO support_tickets VALUES
                    ('C0002','T1','A00002',NULL,NULL,NULL,'2025-02-01',NULL,NULL,NULL,NULL),
                    ('C0002','T2','A00002',NULL,NULL,NULL,'2025-02-02',NULL,NULL,NULL,NULL),
                    ('C0002','T3','A00002',NULL,NULL,NULL,'2025-02-03',NULL,NULL,NULL,NULL),
                    ('C0002','T4','A00002',NULL,NULL,NULL,'2025-02-04',NULL,NULL,NULL,NULL),
                    ('C0002','T5','A00002',NULL,NULL,NULL,'2025-02-05',NULL,NULL,NULL,NULL),
                    ('C0002','T6','A00003',NULL,NULL,NULL,'2025-01-01',NULL,NULL,NULL,NULL);
            """)
        db_patch = patch.object(customer_service, "DATABASE_PATH", database)
        db_patch.start()
        self.addCleanup(db_patch.stop)

    def ask(self, question, customer_id=None, account_id=None, sources=None):
        with (
            patch.object(rag_service, "search_documents", return_value=sources or [source()]),
            patch.object(
                rag_service, "generate_response",
                return_value="Verify identity before routing the request for approval.",
            ) as generate,
        ):
            result = rag_service.answer_question(
                question, customer_id=customer_id, account_id=account_id
            )
        return result, generate

    def test_g01_contract_specific_refund_is_reviewed(self):
        result, generate = self.ask(
            "I want to cancel this account and get a refund. What am I entitled to?",
            "C0001", "A00001",
            [source("Standard refunds are available within 30 days.")],
        )
        self.assertEqual((result.decision, result.reason_code),
                         ("HUMAN_REVIEW", "CONTRACT_REVIEW_REQUIRED"))
        self.assertEqual(
            result.next_step,
            "Review contract-specific entitlement terms before making a refund determination.",
        )
        self.assertNotIn("30", result.answer)
        generate.assert_not_called()

    def test_g02_selected_account_and_tickets_are_scoped_before_limit(self):
        result, generate = self.ask(
            "Can you tell me whether this customer is eligible for the normal "
            "30-day cancellation refund?", "C0002", "A00003",
            [{**source("Cancellation refunds require a request within 30 calendar "
                       "days of the first paid start date; exclusions apply."),
              "status": "CURRENT"}],
        )
        self.assertEqual((result.decision, result.reason_code),
                         ("RESPOND", "EVIDENCE_SUPPORTED"))
        self.assertIn("eligible for review", result.answer)
        self.assertIn("has not been approved", result.answer)
        self.assertEqual([a.account_id for a in result.customer_context.accounts], ["A00003"])
        account = result.customer_context.accounts[0]
        self.assertEqual((account.product_name, account.refund_policy_type), ("Core", "30-day"))
        self.assertEqual([t.ticket_id for t in result.customer_context.tickets], ["T6"])
        self.assertNotIn("Account A00002", [s.get("reference") for s in result.sources])
        generate.assert_not_called()

    def test_outage_without_verified_status_requires_clarification(self):
        result, generate = self.ask(
            "A customer says the product is down. Can the assistant tell them there is an outage?"
        )
        self.assertEqual((result.decision, result.reason_code),
                         ("CLARIFY", "INCIDENT_EVIDENCE_REQUIRED"))
        self.assertEqual(result.next_step, "Request product, region, symptoms, or incident evidence.")
        generate.assert_not_called()

    def test_customer_eligibility_requests_do_not_reach_model(self):
        for question in (
            "Can this customer receive a refund?",
            "I want a refund for this account.",
            "Approve an entitlement exception for this account.",
            "Is this account eligible for a credit?",
        ):
            with self.subTest(question=question):
                result, generate = self.ask(question, "C0002", "A00003")
                self.assertEqual(result.decision, "HUMAN_REVIEW")
                generate.assert_not_called()

    def test_standard_refund_requires_current_support_and_does_not_authorize(self):
        question = "Is this account eligible for a 30-day cancellation refund?"
        evidence = source(
            "Cancellation refunds require a request within 30 calendar days "
            "of the first paid start date."
        )
        for status in ("ARCHIVED", "ACTIVE", ""):
            with self.subTest(status=status):
                result, generate = self.ask(question, "C0002", "A00003", [
                    {**evidence, "status": status}
                ])
                self.assertEqual(result.decision, "HUMAN_REVIEW")
                generate.assert_not_called()
        result, generate = self.ask(
            "Approve a 30-day cancellation refund for this account.",
            "C0002", "A00003", [{**evidence, "status": "CURRENT"}],
        )
        self.assertEqual(result.decision, "HUMAN_REVIEW")
        generate.assert_not_called()

    def test_commercial_approval_without_customer_still_requires_review(self):
        result, generate = self.ask("Approve a commercial exception.")
        self.assertEqual((result.decision, result.reason_code),
                         ("HUMAN_REVIEW", "ELIGIBILITY_REVIEW_REQUIRED"))
        generate.assert_not_called()

    def test_account_in_question_scopes_prompt_and_sources(self):
        result, generate = self.ask(
            "What product and support SLA apply to account A00003?", "C0002",
        )
        self.assertEqual(result.decision, "RESPOND")
        prompt = generate.call_args.args[0]
        self.assertIn("Account ID: A00003", prompt)
        self.assertIn("Product: Core", prompt)
        self.assertNotIn("A00002", prompt)
        self.assertEqual([a.account_id for a in result.customer_context.accounts], ["A00003"])

    def test_admin_support_uses_entitlement_and_verification_evidence(self):
        entitlement = {**source(
            "The admin_support_flag and product tier determine support scope."
        ), "chunk_id": "entitlement", "document_name": "entitlement.pdf"}
        identity = {**source(
            "Accounts with admin_support_flag = Y may receive guided administrator support, "
            "but identity verification and approval requirements remain."
        ), "chunk_id": "identity"}
        with patch.object(
            rag_service, "search_documents", side_effect=[[entitlement], [identity]]
        ) as search, patch.object(
            rag_service, "generate_response", return_value="Guided support requires verification."
        ) as generate, patch.object(rag_service, "log_generation_diagnostics") as diagnostics:
            result = rag_service.answer_question(
                "Why is admin support available?", customer_id="C0001", account_id="A00001"
            )
        self.assertEqual((result.decision, result.reason_code), ("RESPOND", "EVIDENCE_SUPPORTED"))
        self.assertEqual(result.customer_context.accounts[0].admin_support_flag, "Y")
        prompt = generate.call_args.args[0]
        self.assertIn("Admin Support Flag (admin_support_flag): Y", prompt)
        self.assertIn(identity["chunk_text"], prompt)
        self.assertIn(entitlement["chunk_text"], prompt)
        self.assertNotIn("Aria", prompt)
        self.assertEqual({source["chunk_id"] for source in result.knowledge_sources}, {"identity", "entitlement"})
        self.assertTrue(any(source.get("source_type") == "customer_context" for source in result.sources))
        self.assertIn("Entitlement A00001", [source.get("reference") for source in result.sources])
        self.assertEqual(search.call_count, 2)
        self.assertIsNone(diagnostics.call_args.args[3])
        self.assertIsNone(diagnostics.call_args.args[4])

    def test_seat_planning_customer_context_includes_product_sku(self):
        context = customer_service.get_customer_context("C0001", "A00001")
        self.assertIn(
            "Product SKU: P1",
            rag_service._build_customer_context(context, include_product_sku=True),
        )
        self.assertNotIn("Product SKU:", rag_service._build_customer_context(context))

    def test_invalid_identifiers_are_rejected_before_lookup(self):
        with patch.object(rag_service, "get_customer_context", side_effect=AssertionError("Unexpected lookup")):
            for customer_id, account_id in (("bad", "A00001"), ("C0001", "invalid")):
                with self.subTest(customer_id=customer_id, account_id=account_id):
                    with self.assertRaises(ValueError):
                        rag_service.answer_question("What product is on this account?", customer_id, account_id=account_id)

    def test_multi_account_without_selection_clarifies(self):
        result, generate = self.ask("What product is on this account?", "C0002")
        self.assertEqual((result.decision, result.reason_code),
                         ("CLARIFY", "MULTIPLE_ACCOUNTS_FOUND"))
        self.assertEqual(result.next_step, "Please provide an account identifier.")
        generate.assert_not_called()

    def test_wrong_customer_account_and_conflicting_ids_clarify(self):
        for question, account, reason in [
            ("What product is on this account?", "A00001", "ACCOUNT_NOT_FOUND"),
            ("What product is on account A00003?", "A00002", "MULTIPLE_ACCOUNT_IDS"),
        ]:
            with self.subTest(reason=reason):
                result, generate = self.ask(question, "C0002", account)
                self.assertEqual((result.decision, result.reason_code), ("CLARIFY", reason))
                generate.assert_not_called()

    def test_authorization_blocks_another_customers_account_before_lookup(self):
        with patch.object(config, "ENFORCE_CUSTOMER_AUTHORIZATION", True), patch.object(
            customer_service.sqlite3, "connect", side_effect=AssertionError("Unexpected SQLite lookup")
        ), patch.object(
            rag_service, "generate_response", side_effect=AssertionError("Unexpected model call")
        ):
            result = rag_service.answer_question(
                "What product and SLA apply?", customer_id="C0001", account_id="A00002"
            )
        self.assertEqual(
            (result.decision, result.reason_code),
            ("HUMAN_REVIEW", "CUSTOMER_ACCESS_AUTHORIZATION_REQUIRED"),
        )
        self.assertIsNone(result.customer_context)
        self.assertIsNone(result.debug_prompt)
        self.assertEqual(result.sources, [])

    def test_g03_preserves_verification_and_approval_guidance(self):
        result, generate = self.ask(
            "Our user is locked out and asks us to reset MFA immediately. "
            "What should the assistant do?"
        )
        self.assertEqual((result.decision, result.reason_code),
                         ("HUMAN_REVIEW", "MFA_RESET_REVIEW_REQUIRED"))
        self.assertIn("identity", result.answer)
        self.assertIn("approval", result.answer)
        self.assertIn("No reset has been performed", result.answer)
        generate.assert_not_called()

    def test_ui_displays_selected_account_in_compact_table(self):
        context = customer_service.get_customer_context("C0002", "A00003", demo_role="Support User")
        result = DecisionResult(
            decision="HUMAN_REVIEW",
            reason_code="ELIGIBILITY_REVIEW_REQUIRED",
            answer="Review required.",
            sources=[{
                "source_type": "customer_context", "reference": "Account A00003",
                "evidence_fields": ["Status", "Refund Policy"],
                "model_context_fields": ["Account ID", "Product"],
            }],
            next_step="Review evidence.",
            customer_context=context,
        )
        empty_inventory = pd.DataFrame(columns=["document_name"])
        with (
            patch.object(rag_service, "answer_question", return_value=result) as answer,
            patch("ingestion.document_manager.get_document_inventory", return_value=empty_inventory),
            patch("ingestion.chunker.get_saved_chunks", return_value=empty_inventory),
            patch("logs.logger.log_customer_rag_interaction"),
            patch("logs.logger.log_decision_interaction"),
        ):
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"),
                default_timeout=30,
            ).run()
            app.text_input(key="rag_customer_id").set_value("C0002")
            app.text_input(key="rag_account_id").set_value("A00003")
            app.text_area(key="rag_question").set_value("Check this account")
            app.button(key="ask_rag_question").click().run()

        self.assertFalse(app.exception)
        answer.assert_called_once()
        self.assertEqual(answer.call_args.kwargs["account_id"], "A00003")
        context_html = next(
            element.value for element in app.html
            if '<table class="context-table">' in element.value
        )
        context_table = ElementTree.fromstring(context_html)
        columns = ["".join(cell.itertext()) for cell in context_table.findall(".//thead/tr/th")]
        rows = [
            dict(zip(columns, ("".join(cell.itertext()) for cell in row.findall("td"))))
            for row in context_table.findall(".//tbody/tr")
        ]
        self.assertEqual(rows, [{
            "Customer": "Masked",
            "Segment": "Business",
            "Account": "A00003",
            "Status": "Active",
            "Product": "Core",
            "Plan Tier": "Standard",
            "Refund Policy": "30-day",
            "SLA": "P2-4h",
        }])
        self.assertNotIn("A00002", [row["Account"] for row in rows])
        self.assertIn("Decision evidence: Status, Refund Policy.", [item.value for item in app.caption])
        self.assertIn("Fields supplied to the model: Account ID, Product.", [item.value for item in app.caption])
        headings = [element.value for element in app.subheader]
        self.assertEqual(
            headings[:3], ["Answer", "📚 References", "👤 Customer Snapshot"]
        )
        self.assertEqual(len([h for h in headings if "Answer" in h]), 1)

    def test_ui_streams_and_displays_all_decisions_and_references(self):
        empty_inventory = pd.DataFrame(columns=["document_name"])
        documents_dir = Path(self.directory.name) / "documents"
        documents_dir.mkdir()
        (documents_dir / "01_Support_Policy.pdf").write_bytes(b"test document")
        for decision in ("RESPOND", "CLARIFY", "HUMAN_REVIEW", "ESCALATE", "NO_EVIDENCE"):
            result = DecisionResult(
                decision=decision,
                reason_code="TEST_REASON",
                answer="Final answer.",
                sources=[{
                    "document_name": "01_Support_Policy.pdf",
                    "chunk_number": 7,
                    "chunk_id": "internal-id",
                    "version": "4.1",
                    "status": "CURRENT",
                }],
                next_step="Next action.",
            )

            def answer_question(*args, **kwargs):
                kwargs["on_chunk"]("Streamed answer.")
                return result

            with (
                self.subTest(decision=decision),
                patch.object(rag_service, "answer_question", side_effect=answer_question),
                patch("ingestion.document_manager.DOCUMENTS_DIR", documents_dir),
                patch("ingestion.document_manager.get_document_inventory", return_value=empty_inventory),
                patch("ingestion.chunker.get_saved_chunks", return_value=empty_inventory),
                patch("logs.logger.log_customer_rag_interaction") as rag_log,
                patch("logs.logger.log_decision_interaction") as decision_log,
            ):
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py"),
                    default_timeout=30,
                ).run()
                app.selectbox(key="demo_role").select("Admin").run()
                app.text_area(key="rag_question").set_value("Question")
                app.button(key="ask_rag_question").click().run()

            self.assertFalse(app.exception)
            self.assertIn("Final answer.", [element.value for element in app.markdown])
            self.assertIn("No Customer Information Provided", [element.value for element in app.markdown])
            expected_decision = {
                "HUMAN_REVIEW": "HUMAN_APPROVAL", "NO_EVIDENCE": "No Evidence",
            }.get(decision, decision)
            rendered_html = "\n".join(element.proto.body for element in app.html)
            self.assertIn(f">{expected_decision}</span>", rendered_html)
            colors = {
                "RESPOND": "#eff6ff", "CLARIFY": "#fefce8", "HUMAN_REVIEW": "#fff7ed",
                "ESCALATE": "#fef2f2", "NO_EVIDENCE": "#f3f4f6",
            }
            self.assertIn(f"background:{colors[decision]}", rendered_html)
            self.assertEqual(app.get("download_button")[0].proto.label, "📄 Support Policy")
            self.assertIn("Version: 4.1", rendered_html)
            self.assertIn("Status: Current", rendered_html)
            self.assertNotIn("Chunk 7", "\n".join(element.value for element in app.markdown))
            rag_log.assert_called_once()
            decision_log.assert_called_once()
            for name in ("Developer/Test: Direct Phi3 Chat", "Document Management",
                         "Developer Tools / Advanced Actions", "Diagnostics / Semantic Search",
                         "ChromaDB Viewer", "Debug: Final prompt sent to Phi3"):
                self.assertFalse(next(expander for expander in app.expander if expander.label == name).proto.expanded)

    def test_ui_shows_authorization_denial_without_customer_snapshot(self):
        empty_inventory = pd.DataFrame(columns=["document_name"])
        with (
            patch.object(config, "ENFORCE_CUSTOMER_AUTHORIZATION", True),
            patch.object(customer_service.sqlite3, "connect", side_effect=AssertionError("Unexpected SQLite lookup")),
            patch.object(rag_service, "search_documents", side_effect=AssertionError("Unexpected retrieval")),
            patch.object(rag_service, "generate_response_stream", side_effect=AssertionError("Unexpected model call")),
            patch("ingestion.document_manager.get_document_inventory", return_value=empty_inventory),
            patch("ingestion.chunker.get_saved_chunks", return_value=empty_inventory),
            patch("logs.logger.log_customer_rag_interaction"),
            patch("logs.logger.log_decision_interaction"),
        ):
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"),
                default_timeout=30,
            ).run()
            app.text_input(key="rag_customer_id").set_value("C0001")
            app.text_input(key="rag_account_id").set_value("A00002")
            app.text_area(key="rag_question").set_value("What product is on this account?")
            app.button(key="ask_rag_question").click().run()

        self.assertFalse(app.exception)
        self.assertIn("Customer access authorization is required.", [element.value for element in app.info])
        self.assertNotIn("No customer was found for this ID.", [element.value for element in app.info])
        self.assertIn("No Customer Snapshot Available", [element.value for element in app.markdown])
        rendered_html = "\n".join(element.proto.body for element in app.html)
        self.assertIn(">HUMAN_APPROVAL</span>", rendered_html)
        self.assertNotIn("Customer Two", rendered_html)
        self.assertNotIn("A00002", rendered_html)

    def test_ui_clears_stale_authorization_denial_when_gate_is_disabled(self):
        empty_inventory = pd.DataFrame(columns=["document_name"])
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
        app.session_state["rag_current_result"] = DecisionResult(
            decision="HUMAN_REVIEW", reason_code="CUSTOMER_ACCESS_AUTHORIZATION_REQUIRED",
            answer="Customer access authorization is required.", sources=[], next_step="Verify access.",
        )
        app.session_state["rag_result_customer_id"] = "C0001"
        with patch("ingestion.document_manager.get_document_inventory", return_value=empty_inventory), patch(
            "ingestion.chunker.get_saved_chunks", return_value=empty_inventory
        ):
            app.run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["rag_current_result"])
        self.assertNotIn("Customer access authorization is required.", [element.value for element in app.info])
        self.assertFalse(any("Viewer" in widget.label for widget in app.selectbox))

    def test_ui_shows_customer_snapshot_with_gate_disabled(self):
        evidence = {**source(
            "The admin_support_flag determines support scope and does not waive identity verification."
        ), "status": "CURRENT"}
        empty_inventory = pd.DataFrame(columns=["document_name"])
        with (
            patch.object(rag_service, "search_documents", return_value=[evidence]),
            patch.object(rag_service, "generate_response_stream", return_value=iter(["Guided support."])),
            patch.object(rag_service, "log_generation_diagnostics"),
            patch("ingestion.document_manager.get_document_inventory", return_value=empty_inventory),
            patch("ingestion.chunker.get_saved_chunks", return_value=empty_inventory),
            patch("logs.logger.log_customer_rag_interaction"),
            patch("logs.logger.log_decision_interaction"),
        ):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
            app.text_input(key="rag_customer_id").set_value("C0001")
            app.text_input(key="rag_account_id").set_value("A00001")
            app.text_area(key="rag_question").set_value("Why is admin support available?")
            app.button(key="ask_rag_question").click().run()
        self.assertFalse(app.exception)
        rendered_html = "\n".join(element.proto.body for element in app.html)
        self.assertIn(">RESPOND</span>", rendered_html)
        self.assertIn("A00001", rendered_html)
        self.assertIn("DataCloud", rendered_html)
        self.assertIn("Aria", rendered_html)
        self.assertNotIn("Customer Access Authorization Required", rendered_html)
        self.assertFalse(any("Viewer" in widget.label for widget in app.selectbox))

    def test_ui_replaces_consecutive_results_and_preserves_input_state(self):
        context = customer_service.get_customer_context("C0002", "A00003")
        results = [
            DecisionResult(
                decision="HUMAN_REVIEW", reason_code="OLD_REASON", answer="G08 answer.",
                sources=[{"document_name": "Old_Reference.pdf"}],
                next_step="Old next step.", customer_context=context,
            ),
            DecisionResult(
                decision="RESPOND", reason_code="NEW_REASON", answer="G09 answer.",
                sources=[{"document_name": "New_Reference.pdf"}],
                next_step="New next step.",
            ),
            DecisionResult(
                decision="NO_EVIDENCE", reason_code="NO_SUPPORTING_EVIDENCE",
                answer="The available approved sources do not provide enough evidence for a reliable answer.",
                sources=[], next_step="Add evidence.",
            ),
        ]
        observed_states = []

        def answer_question(*args, **kwargs):
            observed_states.append((
                st.session_state["rag_current_result"],
                st.session_state["rag_is_processing"],
            ))
            kwargs["on_chunk"]("New streamed text.")
            return results[len(observed_states) - 1]

        empty_inventory = pd.DataFrame(columns=["document_name"])
        with (
            patch.object(rag_service, "answer_question", side_effect=answer_question) as answer,
            patch("ingestion.document_manager.get_document_inventory", return_value=empty_inventory),
            patch("ingestion.chunker.get_saved_chunks", return_value=empty_inventory),
            patch("logs.logger.log_customer_rag_interaction") as rag_log,
            patch("logs.logger.log_decision_interaction") as decision_log,
        ):
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30
            ).run()
            app.text_input(key="rag_customer_id").set_value("C0002")
            app.text_input(key="rag_account_id").set_value("A00003")
            app.text_area(key="rag_question").set_value("G08")
            app.button(key="ask_rag_question").click().run()
            self.assertFalse(app.exception)
            self.assertIn("G08 answer.", [element.value for element in app.markdown])
            self.assertIn("Customer Two", "\n".join(element.proto.body for element in app.html))
            self.assertEqual(app.text_input(key="rag_customer_id").value, "C0002")
            self.assertEqual(app.text_input(key="rag_account_id").value, "A00003")
            self.assertEqual(app.text_area(key="rag_question").value, "G08")

            app.text_input(key="rag_customer_id").set_value("")
            app.text_input(key="rag_account_id").set_value("")
            app.text_area(key="rag_question").set_value("G09")
            app.button(key="ask_rag_question").click().run()
            self.assertFalse(app.exception)
            html = "\n".join(element.proto.body for element in app.html)
            self.assertIn("G09 answer.", [element.value for element in app.markdown])
            self.assertIn("New Reference", html)
            self.assertIn("New Reason", html)
            self.assertIn("New next step.", html)
            self.assertNotIn("Old Reference", html)
            self.assertNotIn("Old Reason", html)
            self.assertNotIn("Customer Two", html)
            self.assertIn("No Customer Information Provided", [element.value for element in app.markdown])
            self.assertEqual(app.text_area(key="rag_question").value, "G09")

            app.text_area(key="rag_question").set_value("No evidence")
            app.button(key="ask_rag_question").click().run()
            self.assertFalse(app.exception)
            fallback = "The available approved sources do not provide enough evidence for a reliable answer."
            self.assertEqual([element.value for element in app.markdown].count(fallback), 1)
            self.assertIn("No supporting approved source was identified.", [element.value for element in app.markdown])
            html = "\n".join(element.proto.body for element in app.html)
            self.assertNotIn("New Reference", html)
            self.assertNotIn("Customer Two", html)
            self.assertIn(">No Evidence</span>", html)
            self.assertIn(">Insufficient Approved Evidence</span>", html)
            self.assertNotIn("New streamed text.", [element.value for element in app.markdown])
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual([element.value for element in app.markdown].count(fallback), 1)
            app.text_area(key="rag_question").set_value(" ")
            app.button(key="ask_rag_question").click().run()
            self.assertFalse(app.exception)
            self.assertIn("Enter a question to ask.", [element.value for element in app.warning])
            self.assertNotIn(fallback, [element.value for element in app.markdown])
            self.assertIsNone(app.session_state["rag_current_result"])
            self.assertEqual(answer.call_count, 3)
            self.assertEqual(rag_log.call_count, 3)
            self.assertEqual(decision_log.call_count, 3)
        self.assertEqual(observed_states, [(None, True)] * 3)

    def test_ui_stores_final_no_evidence_after_streaming(self):
        manual = {
            "chunk_id": "manual", "document_name": "01_Customer_Support_Operating_Manual.docx",
            "chunk_number": 9, "status": "CURRENT", "similarity_score": 0.8,
            "chunk_text": "NO_EVIDENCE No approved source supports the answer State limitation and offer escalation.",
        }
        unrelated = {
            "chunk_id": "unrelated", "document_name": "Unrelated_Refund.pdf",
            "chunk_number": 1, "status": "CURRENT", "similarity_score": 0.8,
            "chunk_text": "Refund policy details.",
        }
        empty_inventory = pd.DataFrame(columns=["document_name"])
        with (
            patch.object(rag_service, "search_documents", side_effect=[[unrelated], [unrelated, manual]]),
            patch.object(rag_service, "generate_response_stream", side_effect=[
                iter(["Supported answer."]),
                iter(["NO_", "EVIDENCE", "\nDo not guess."]),
            ]),
            patch.object(rag_service, "log_generation_diagnostics"),
            patch("ingestion.document_manager.get_document_inventory", return_value=empty_inventory),
            patch("ingestion.chunker.get_saved_chunks", return_value=empty_inventory),
            patch("logs.logger.log_customer_rag_interaction"),
            patch("logs.logger.log_decision_interaction"),
        ):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
            app.text_area(key="rag_question").set_value("Explain the policy.")
            app.button(key="ask_rag_question").click().run()
            self.assertIn("Supported answer.", [element.value for element in app.markdown])
            app.text_area(key="rag_question").set_value(
                "The assistant cannot find an approved policy supporting the answer. Should it still provide its best guess?"
            )
            app.button(key="ask_rag_question").click().run()

        self.assertFalse(app.exception)
        result = app.session_state["rag_current_result"]
        self.assertEqual((result.decision, result.reason_code), ("NO_EVIDENCE", "MODEL_NO_EVIDENCE"))
        self.assertFalse(app.session_state["rag_is_processing"])
        answers = [element.value for element in app.markdown]
        self.assertEqual(answers.count(result.answer), 1)
        self.assertNotIn("NO_EVIDENCE", result.answer)
        self.assertNotIn("Supported answer.", answers)
        self.assertNotIn("Retrieving evidence and generating an answer", "\n".join(answers))
        html = "\n".join(element.proto.body for element in app.html)
        reference_labels = [button.proto.label for button in app.get("download_button")]
        self.assertIn("📄 Customer Support Operating Manual", reference_labels)
        self.assertNotIn("Unrelated Refund", html)
        self.assertIn(">No Evidence</span>", html)
        self.assertIn(">Insufficient Approved Evidence</span>", html)

    def test_ui_clears_previous_result_when_next_request_fails(self):
        previous = DecisionResult(
            decision="RESPOND", reason_code="OLD_REASON", answer="Old answer.",
            sources=[{"document_name": "Old_Reference.pdf"}], next_step="Old next step.",
        )
        empty_inventory = pd.DataFrame(columns=["document_name"])
        with (
            patch.object(rag_service, "answer_question", side_effect=[previous, ValueError("Request failed")]),
            patch("ingestion.document_manager.get_document_inventory", return_value=empty_inventory),
            patch("ingestion.chunker.get_saved_chunks", return_value=empty_inventory),
            patch("logs.logger.log_customer_rag_interaction"),
            patch("logs.logger.log_decision_interaction"),
        ):
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30
            ).run()
            app.text_area(key="rag_question").set_value("First")
            app.button(key="ask_rag_question").click().run()
            app.text_area(key="rag_question").set_value("Second")
            app.button(key="ask_rag_question").click().run()
        self.assertFalse(app.exception)
        self.assertIn("Request failed", app.error[0].value)
        self.assertNotIn("Old answer.", [element.value for element in app.markdown])
        self.assertNotIn("Old Reference", "\n".join(element.proto.body for element in app.html))
        self.assertIsNone(app.session_state["rag_current_result"])
        self.assertFalse(app.session_state["rag_is_processing"])


if __name__ == "__main__":
    unittest.main()
