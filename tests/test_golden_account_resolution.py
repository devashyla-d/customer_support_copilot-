import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import customer_service
import pandas as pd
import rag.rag_service as rag_service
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
                    ('A00001','P1-1h','Contract-specific',NULL,NULL),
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
        context = customer_service.get_customer_context("C0002", "A00003")
        result = DecisionResult(
            decision="HUMAN_REVIEW",
            reason_code="ELIGIBILITY_REVIEW_REQUIRED",
            answer="Review required.",
            sources=[],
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
        context_table = next(
            table.value for table in app.dataframe
            if "Account" in table.value.columns
        )
        self.assertEqual(context_table.iloc[0].to_dict(), {
            "Customer": "Customer Two",
            "Segment": "Business",
            "Account": "A00003",
            "Status": "Active",
            "Product": "Core",
            "Plan Tier": "Standard",
            "Refund Policy": "30-day",
            "SLA": "P2-4h",
        })
        self.assertNotIn("A00002", context_table["Account"].tolist())
        headings = [element.value for element in app.subheader]
        self.assertEqual(
            headings[:4], ["💬 Answer", "Decision Summary", "📚 References", "Customer Context"]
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
                app.text_area(key="rag_question").set_value("Question")
                app.button(key="ask_rag_question").click().run()

            self.assertFalse(app.exception)
            self.assertIn("Final answer.", [element.value for element in app.markdown])
            self.assertIn("Not Provided", [element.value for element in app.markdown])
            colors = {
                "RESPOND": "blue", "CLARIFY": "yellow", "HUMAN_REVIEW": "orange",
                "ESCALATE": "red", "NO_EVIDENCE": "gray",
            }
            self.assertIn(
                f":{colors[decision]}-badge[{decision}]",
                [element.value for element in app.markdown],
            )
            self.assertEqual(app.get("download_button")[0].proto.label, "📄 Support Policy.pdf")
            self.assertNotIn("Chunk 7", "\n".join(element.value for element in app.markdown))
            rag_log.assert_called_once()
            decision_log.assert_called_once()
            for name in ("Developer/Test: Direct Phi3 Chat", "Document Management",
                         "Developer Tools / Advanced Actions", "Diagnostics / Semantic Search",
                         "ChromaDB Viewer", "Debug: Final prompt sent to Phi3"):
                self.assertFalse(next(expander for expander in app.expander if expander.label == name).proto.expanded)


if __name__ == "__main__":
    unittest.main()
