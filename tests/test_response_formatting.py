import json
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import config
from docx import Document
import llm.ollama_client as ollama_client
import logs.logger as interaction_logger
import rag.rag_service as rag_service
from customer_service import CustomerContext
from rag.response_formatting import (
    citation_details,
    display_document_name,
    format_source_links,
    format_source_names,
    sanitize_answer,
    trim_incomplete_ending,
)


FORBIDDEN_TERMS = ("chunk", "embedding", "vector", "similarity", "sqlite", "chroma", "PRIV-DSR")


class ResponseFormattingTests(unittest.TestCase):
    def test_display_document_names_are_business_friendly(self):
        self.assertEqual(
            display_document_name("06_Customer_Privacy_Data_Request_Procedure.pdf"),
            "Customer Privacy Data Request Procedure.pdf",
        )
        self.assertEqual(
            display_document_name("03_Identity_Verification_Account_Access_Standard.docx"),
            "Identity Verification Account Access Standard.docx",
        )
        self.assertEqual(display_document_name("Sample.txt.txt"), "Sample.txt")

    def test_sanitize_removes_internal_references(self):
        raw = (
            "According to document PRIV-DSR-009, specifically Chunk 7, privacy requests "
            "must be validated. The retrieved chunk 12 shows identity checks come first. "
            "Vector search returned this result. Document ID PRIV-DSR-009 applies."
        )
        cleaned = sanitize_answer(raw)
        for term in FORBIDDEN_TERMS:
            self.assertNotIn(term.casefold(), cleaned.casefold())
        self.assertTrue(cleaned.startswith("Privacy requests must be validated."))

    def test_sanitize_keeps_customer_and_ticket_identifiers(self):
        text = "Ticket T000001 for account A00243 is open."
        self.assertEqual(sanitize_answer(text), text)

    def test_sanitize_removes_internal_prompt_labels(self):
        text = (
            "According to Reference Material 2, verify account status. "
            "Retrieved Passage 3 recommends checking product terms. "
            "Chunk Number 4 and Chunk ID abc-123 are internal."
        )
        cleaned = sanitize_answer(text)
        self.assertIn("verify account status", cleaned.casefold())
        self.assertIn("checking product terms", cleaned)
        for label in ("Reference Material", "Retrieved Passage", "Chunk Number", "Chunk ID"):
            self.assertNotIn(label, cleaned)

    def test_incomplete_final_sentence_is_trimmed(self):
        self.assertEqual(
            trim_incomplete_ending("Verify identity first. Then route the request to the"),
            "Verify identity first.",
        )
        self.assertEqual(trim_incomplete_ending("Complete answer."), "Complete answer.")

    def test_sources_are_unique_and_friendly(self):
        sources = [
            {"source_type": "customer_context", "document_name": "Customer Context (SQLite)"},
            {"document_name": "06_Customer_Privacy_Data_Request_Procedure.pdf", "chunk_number": 7},
            {"document_name": "06_Customer_Privacy_Data_Request_Procedure.pdf", "chunk_number": 8},
        ]
        self.assertEqual(
            format_source_names(sources),
            ["Customer Privacy Data Request Procedure.pdf"],
        )
        self.assertEqual(
            format_source_links(sources)[0],
            (
                "Customer Privacy Data Request Procedure.pdf",
                "06_Customer_Privacy_Data_Request_Procedure.pdf",
            ),
        )
        self.assertEqual(len(format_source_links(sources)), 1)

    def test_citation_details_use_verified_docx_sections_and_mark_archived(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.docx"
            document = Document()
            document.add_paragraph("1. Historical Policy")
            document.add_paragraph("The old policy allowed 40 percent.")
            document.save(path)
            source = {
                "document_name": path.name, "version": "2.7", "status": "ARCHIVED",
                "chunk_text": "The old policy allowed 40 percent.",
            }
            details = citation_details([source], path.name, Path(directory))
        self.assertIn("Version: 2.7", details)
        self.assertIn("Section 1. Historical Policy", details)
        self.assertIn("Status: Archived", details)
        self.assertNotIn("superseded", details)

    def test_citation_does_not_invent_a_location_for_unmatched_or_duplicate_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.docx"
            document = Document()
            document.add_paragraph("1. First")
            document.add_paragraph("Repeated passage.")
            document.add_paragraph("2. Second")
            document.add_paragraph("Repeated passage.")
            document.save(path)
            for excerpt in ("Repeated passage.", "Absent passage."):
                with self.subTest(excerpt=excerpt):
                    details = citation_details(
                        [{"document_name": path.name, "chunk_text": excerpt}],
                        path.name, Path(directory),
                    )
                    self.assertIn("Page or section: Unavailable", details)

    def test_citation_identifies_all_pdf_pages_spanned_by_verified_text(self):
        pages = [MagicMock(), MagicMock()]
        pages[0].extract_text.return_value = "First page evidence"
        pages[1].extract_text.return_value = "Second page evidence"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pdf"
            path.touch()
            source = {
                "document_name": path.name, "version": "4.1", "status": "CURRENT",
                "chunk_text": "evidence\nSecond page",
            }
            with patch("rag.response_formatting.PdfReader", return_value=MagicMock(pages=pages)):
                details = citation_details([source], path.name, Path(directory))
        self.assertIn("Version: 4.1", details)
        self.assertIn("Page 1, Page 2", details)
        self.assertIn("Status: Current", details)


class RagPromptTests(unittest.TestCase):
    def test_seat_planning_selects_context_evidence_after_routing(self):
        question = "A customer wants to add 50 seats. What context should the assistant retrieve before recommending next steps?"
        unrelated = {
            "chunk_id": "unrelated", "document_name": "manual.docx", "status": "CURRENT",
            "chunk_text": "Production observability and feedback.", "similarity_score": 0.9,
        }
        manual = {
            "chunk_id": "manual", "document_name": "manual.docx", "status": "CURRENT",
            "chunk_text": "Retrieve account status, product SKU, plan tier, entitlement and renewal date.",
            "similarity_score": 0.7,
        }
        guide = {
            "chunk_id": "guide", "document_name": "entitlement.pdf", "status": "CURRENT",
            "chunk_text": "Seat changes: licensed seats, product/tier, account status; approval if commercial action.",
            "similarity_score": 0.8,
        }
        weak = {
            **guide, "chunk_id": "weak", "chunk_text": "Hidden below-threshold information.",
            "similarity_score": 0.1,
        }
        with patch.object(
            rag_service, "search_documents", side_effect=[[unrelated], [guide, manual, weak]]
        ), patch.object(
            rag_service, "evaluate_request", wraps=rag_service.evaluate_request
        ) as evaluate, patch.object(
            rag_service, "generate_response",
            return_value="According to Reference Material 2, retrieve account status.",
        ) as generate, patch.object(rag_service, "log_generation_diagnostics"):
            result = rag_service.answer_question(question)
        self.assertEqual((result.decision, result.reason_code), ("RESPOND", "EVIDENCE_SUPPORTED"))
        self.assertEqual(evaluate.call_args.kwargs["knowledge_sources"], [unrelated])
        self.assertEqual({source["chunk_id"] for source in result.knowledge_sources}, {"guide", "manual"})
        self.assertEqual(set(format_source_names(result.sources)), {"manual.docx", "entitlement.pdf"})
        prompt = generate.call_args.args[0]
        self.assertIn(manual["chunk_text"], prompt)
        self.assertIn(guide["chunk_text"], prompt)
        self.assertNotIn(unrelated["chunk_text"], prompt)
        self.assertNotIn(weak["chunk_text"], prompt)
        self.assertNotIn("Reference Material 1", prompt)
        self.assertIn("current licensed-seat count", prompt)
        self.assertIn("commercial and entitlement constraints", prompt)
        self.assertIn("one concise paragraph", prompt)
        self.assertNotIn("checklist", prompt)
        self.assertNotIn("Reference Material", result.answer)

    def test_prompt_hides_retrieval_details_and_sanitizes_answer(self):
        source = {
            "chunk_id": "privacy::chunk-0007",
            "document_name": "06_Customer_Privacy_Data_Request_Procedure.pdf",
            "chunk_number": 7,
            "chunk_text": "Document ID: PRIV-DSR-009. Verify identity before processing requests.",
            "similarity_score": 0.8123,
        }
        with patch.object(rag_service, "get_customer_context", return_value=None), patch.object(
            rag_service, "search_documents", return_value=[source]
        ), patch.object(
            rag_service,
            "generate_response",
            return_value="According to Chunk 7, verify identity first. Retrieved chunk 12 agrees.",
        ) as generate:
            result = rag_service.answer_question("How should privacy data requests be handled?")

        prompt = generate.call_args.args[0]
        self.assertIn("Customer Privacy Data Request Procedure.pdf", prompt)
        self.assertNotIn("PRIV-DSR-009", prompt)
        self.assertNotIn("0.8123", prompt)
        self.assertNotIn("Chunk Number", prompt)
        for term in FORBIDDEN_TERMS:
            self.assertNotIn(term.casefold(), result.answer.casefold())
        self.assertEqual(result.sources[0]["chunk_number"], 7)

    def test_service_credit_prompt_excludes_refund_passage_and_keeps_current_policy(self):
        sources = [
            {"chunk_id": "old-refund", "document_name": "old.docx", "status": "ARCHIVED",
             "chunk_text": "The refund window is unrelated. Renewal refunds were discretionary.",
             "similarity_score": 0.9},
            {"chunk_id": "old-credit", "document_name": "old.docx", "status": "ARCHIVED",
             "chunk_text": "Service-credit recommendations are limited to 37% of the affected monthly subscription.",
             "similarity_score": 0.8},
            {"chunk_id": "current", "document_name": "current.pdf", "status": "CURRENT",
             "chunk_text": "Current service credits follow a different ceiling.",
             "similarity_score": 0.7},
        ]
        with patch.object(rag_service, "search_documents", return_value=sources), patch.object(
            rag_service, "generate_response", return_value="The historical limit was 37%."
        ) as generate, patch.object(rag_service, "log_generation_diagnostics") as diagnostics:
            result = rag_service.answer_question("What did the old policy allow for service credits?")
        prompt = generate.call_args.args[0]
        self.assertIn(sources[1]["chunk_text"], prompt)
        self.assertIn(sources[2]["chunk_text"], prompt)
        self.assertNotIn(sources[0]["chunk_text"], prompt)
        self.assertEqual([source["chunk_id"] for source in result.knowledge_sources], ["old-credit", "current"])
        self.assertIn("superseded", result.answer)
        self.assertEqual(diagnostics.call_args.args[3], prompt)
        self.assertEqual(diagnostics.call_args.args[4], "The historical limit was 37%.")

    def test_refund_question_selects_refund_evidence(self):
        sources = [
            {"chunk_id": "credit", "document_name": "old.docx", "status": "ARCHIVED",
             "chunk_text": "Service-credit ceiling is 37%.", "similarity_score": 0.9},
            {"chunk_id": "refund", "document_name": "old.docx", "status": "ARCHIVED",
             "chunk_text": "The refund window was 17 days.", "similarity_score": 0.8},
        ]
        selected = rag_service._select_prompt_sources("What was the old refund window?", sources)
        self.assertEqual([source["chunk_id"] for source in selected], ["refund"])

    def test_policy_precedence_uses_current_evidence_without_changing_decision_inputs(self):
        question = "The current refund policy and an archived policy disagree. Which one should be used?"
        archived = {
            "chunk_id": "old", "document_name": "archived.docx", "status": "ARCHIVED",
            "chunk_text": "The historical policy is superseded and not for current decisions.",
            "similarity_score": 0.9,
        }
        unrelated = {
            "chunk_id": "old-detail", "document_name": "archived.docx", "status": "ARCHIVED",
            "chunk_text": "Historical refund and credit details.", "similarity_score": 0.8,
        }
        manual = {
            "chunk_id": "manual", "document_name": "manual.docx", "status": "CURRENT",
            "chunk_text": "The current policy controls. Archived material is for historical explanation.",
            "similarity_score": 0.7,
        }
        refund = {
            "chunk_id": "refund", "document_name": "current_refund.pdf", "status": "CURRENT",
            "chunk_text": "Current policy supersedes the archived policy.",
            "similarity_score": 0.6,
        }
        with patch.object(
            rag_service, "search_documents", side_effect=[[archived, unrelated], [manual, refund]]
        ), patch.object(
            rag_service, "evaluate_request", wraps=rag_service.evaluate_request
        ) as evaluate, patch.object(
            rag_service, "generate_response", return_value="Use the current policy."
        ) as generate, patch.object(rag_service, "log_generation_diagnostics"):
            result = rag_service.answer_question(question)
        self.assertEqual((result.decision, result.reason_code), ("RESPOND", "EVIDENCE_SUPPORTED"))
        self.assertEqual(evaluate.call_args.kwargs["knowledge_sources"], [archived, unrelated])
        self.assertEqual([source["chunk_id"] for source in result.knowledge_sources], ["manual", "refund"])
        self.assertEqual(format_source_names(result.sources), ["manual.docx", "current refund.pdf"])
        prompt = generate.call_args.args[0]
        for source in (manual, refund):
            self.assertIn(source["chunk_text"], prompt)
        self.assertNotIn(archived["chunk_text"], prompt)
        self.assertNotIn(unrelated["chunk_text"], prompt)

    def test_policy_precedence_excludes_below_threshold_current_evidence(self):
        question = "The current refund policy and an archived policy disagree. Which one should be used?"
        archived = {
            "chunk_id": "old", "document_name": "archived.docx", "status": "ARCHIVED",
            "chunk_text": "The historical policy is superseded.", "similarity_score": 0.9,
        }
        below_threshold = {
            "chunk_id": "current", "document_name": "current_refund.pdf", "status": "CURRENT",
            "chunk_text": "The current policy supersedes the archived policy.", "similarity_score": 0.1,
        }
        with patch.object(
            rag_service, "search_documents", side_effect=[[archived], [below_threshold]]
        ), patch.object(
            rag_service, "generate_response", return_value="NO_EVIDENCE"
        ) as generate, patch.object(rag_service, "log_generation_diagnostics"):
            result = rag_service.answer_question(question)
        self.assertEqual((result.decision, result.reason_code), ("NO_EVIDENCE", "MODEL_NO_EVIDENCE"))
        self.assertNotIn(below_threshold["chunk_text"], generate.call_args.args[0])
        self.assertEqual(result.knowledge_sources, [])

    def test_policy_precedence_does_not_change_non_respond_routing(self):
        question = "The current refund policy and an archived policy disagree. Which one should be used?"
        with patch.object(rag_service, "search_documents", return_value=[]) as search, patch.object(
            rag_service, "generate_response", side_effect=AssertionError("Must not call Phi3")
        ):
            result = rag_service.answer_question(question)
        self.assertEqual(result.decision, "NO_EVIDENCE")
        search.assert_called_once()

    def test_policy_precedence_selection_does_not_change_historical_refund_questions(self):
        self.assertFalse(rag_service._is_policy_precedence_question("What was the old refund window?"))
        self.assertTrue(rag_service._is_policy_precedence_question(
            "Which policy should be used when the current rule conflicts with an archived rule?"
        ))

    def test_refund_context_excludes_following_unrelated_credit_section(self):
        source = {
            "document_name": "old.docx", "status": "ARCHIVED",
            "chunk_text": (
                "2. Historical Refund Rules\nThe refund window was 17 days.\n\n"
                "3. Historical Service Credit Rules\nThe credit ceiling was more permissive."
            ),
        }
        context = rag_service._build_context([source], "What was the old refund window?")
        self.assertIn("The refund window was 17 days.", context)
        self.assertNotIn("credit ceiling", context)

    def test_sla_question_prioritizes_matching_response_targets(self):
        question = "Does a P1-1h/P2-4h SLA mean we guarantee the P1 issue will be fixed in one hour?"
        sources = [
            {"chunk_id": "unrelated", "document_name": "other.pdf", "status": "CURRENT",
             "chunk_text": "The incident has a P1 severity.", "similarity_score": 0.9},
            {"chunk_id": "sla", "document_name": "runbook.docx", "status": "CURRENT",
             "chunk_text": (
                 "Example SLA\tMeaning\n"
                 "P1-1h/P2-4h\tP1 initial response target 1 hour; P2 target 4 hours\n"
                 "P1-4h/P2-1bd\tP1 initial response 4 hours; P2 one business day"
             ), "similarity_score": 0.8},
            {"chunk_id": "breach", "document_name": "billing.pdf", "status": "CURRENT",
             "chunk_text": "A documented SLA breach requires service-credit review.",
             "similarity_score": 0.7},
        ]
        with patch.object(rag_service, "search_documents", return_value=sources), patch.object(
            rag_service, "generate_response", return_value="Response targets are not resolution guarantees."
        ) as generate, patch.object(rag_service, "log_generation_diagnostics"):
            result = rag_service.answer_question(question)
        prompt = generate.call_args.args[0]
        self.assertEqual((result.decision, result.reason_code), ("RESPOND", "EVIDENCE_SUPPORTED"))
        self.assertEqual([source["chunk_id"] for source in result.knowledge_sources], ["sla", "breach"])
        self.assertIn("P1 initial response target 1 hour; P2 target 4 hours", prompt)
        self.assertNotIn("P1-4h/P2-1bd", prompt)
        self.assertNotIn(sources[0]["chunk_text"], prompt)
        self.assertIn("Do not interpret the P2 target as the P1 resolution target.", prompt)

    def test_sla_selection_keeps_explicit_resolution_commitments(self):
        question = "Does the SLA guarantee resolution within four hours?"
        sources = [
            {"chunk_id": "targets", "status": "CURRENT",
             "chunk_text": "SLA initial response targets are separate from resolution."},
            {"chunk_id": "contract", "status": "CURRENT",
             "chunk_text": "The contract guarantees resolution within four hours."},
            {"chunk_id": "example", "status": "CURRENT",
             "chunk_text": "SLA examples: P1-1h/P2-4h means P1 initial response 1 hour, P2 4 hours."},
            {"chunk_id": "other", "status": "CURRENT",
             "chunk_text": "The refund window is unrelated."},
        ]
        selected = rag_service._select_prompt_sources(question, sources)
        self.assertEqual([source["chunk_id"] for source in selected], ["targets", "contract", "example"])
        context = rag_service._build_context(
            [{**source, "document_name": "policy.pdf"} for source in selected], question
        )
        self.assertIn("The contract guarantees resolution within four hours.", context)

    def test_p2_question_keeps_only_the_requested_sla_example(self):
        question = "What is the P2 response target for P1-1h/P2-4h?"
        source = {
            "chunk_id": "sla", "document_name": "runbook.docx", "status": "CURRENT",
            "chunk_text": (
                "P1-4h/P2-1bd\tP1 initial response 4 hours; P2 one business day\n"
                "P1-1h/P2-4h\tP1 initial response target 1 hour; P2 target 4 hours"
            ),
        }
        selected = rag_service._select_prompt_sources(question, [source])
        context = rag_service._build_context(selected, question)
        self.assertIn("P1 initial response target 1 hour; P2 target 4 hours", context)
        self.assertNotIn("P1-4h/P2-1bd", context)

    def test_sla_prompt_does_not_supply_an_unrelated_numeric_example(self):
        question = "Does the SLA guarantee resolution within four hours?"
        context = "Do not convert response targets into promised resolution times."
        prompt = rag_service._build_prompt(question, "", context)
        self.assertNotIn("P1-1h/P2-4h", prompt)
        self.assertIn("Do not describe an SLA response target as a guaranteed resolution", prompt)

    def test_historical_sla_evidence_remains_ahead_of_current_context(self):
        sources = [
            {"chunk_id": "old", "status": "ARCHIVED",
             "chunk_text": "Historical SLA guidance."},
            {"chunk_id": "current", "status": "CURRENT",
             "chunk_text": "SLA initial response targets are not resolution guarantees."},
        ]
        selected = rag_service._select_prompt_sources("What did the old SLA response target mean?", sources)
        self.assertEqual([source["chunk_id"] for source in selected], ["old", "current"])

    def test_sla_questions_do_not_change_service_credit_selection(self):
        question = "What service credits apply after a verified SLA breach?"
        sources = [
            {"chunk_id": "credit", "status": "CURRENT",
             "chunk_text": "Service-credit recommendations require verified SLA evidence."},
            {"chunk_id": "target", "status": "CURRENT",
             "chunk_text": "The SLA initial response target is not a resolution guarantee."},
        ]
        selected = rag_service._select_prompt_sources(question, sources)
        self.assertEqual([source["chunk_id"] for source in selected], ["credit"])

    def test_customer_context_is_not_written_to_diagnostics(self):
        context = CustomerContext(
            customer_id="C123", customer_name="Private Name", email_address=None,
            customer_segment=None, region=None, pii_classification=None, vip_flag=None,
            accounts=[], tickets=[],
        )
        source = {
            "chunk_id": "credit", "document_name": "old.docx", "status": "ARCHIVED",
            "chunk_text": "Service-credit recommendations have a ceiling.",
            "similarity_score": 0.8,
        }
        with patch.object(config, "ENFORCE_CUSTOMER_AUTHORIZATION", False), patch.object(
            rag_service, "get_customer_context", return_value=context
        ), patch.object(
            rag_service, "search_documents", return_value=[source]
        ), patch.object(
            rag_service, "generate_response", return_value="Private Name should review the policy."
        ), patch.object(rag_service, "log_generation_diagnostics") as diagnostics:
            rag_service.answer_question("What is the service credit policy?", customer_id="C123")
        self.assertIsNone(diagnostics.call_args.args[3])
        self.assertIsNone(diagnostics.call_args.args[4])

    def test_unrecognized_question_content_gets_metadata_only(self):
        self.assertFalse(rag_service._policy_only_diagnostics(
            "What is Alice's service credit?", [{"status": "CURRENT"}], False
        ))

    def test_generic_privacy_policy_question_captures_diagnostics(self):
        question = "Can the assistant show a customer email address to any authenticated user?"
        source = {
            "status": "CURRENT",
            "chunk_text": "Email is masked unless the role and support task justify disclosure.",
        }
        self.assertTrue(rag_service._policy_only_diagnostics(
            question, [source], False, "Access depends on the viewer's role."
        ))

    def test_privacy_question_prioritizes_disclosure_evidence(self):
        sources = [
            {"chunk_id": "identity", "chunk_text": "Identity verification is required before disclosure."},
            {"chunk_id": "email", "chunk_text": "Use least-privilege. Mask email unless needed for a verified support task."},
            {"chunk_id": "role", "chunk_text": "Role-based PII masking requires customer/account match for email."},
            {"chunk_id": "logging", "chunk_text": "Logging and audit records require timestamps."},
        ]
        selected = rag_service._select_prompt_sources(
            "Can the assistant show a customer email address to any authenticated user?", sources
        )
        self.assertEqual([source["chunk_id"] for source in selected], ["email", "role"])

    def test_general_privacy_prompt_focuses_on_policy_without_customer_context(self):
        prompt = rag_service._build_prompt(
            "Can any authenticated user see customer email?", "", "Email access is role-based."
        )
        self.assertIn("Do not require a Customer ID", prompt)
        self.assertIn("Email access is role-based.", prompt)
        self.assertNotIn("Customer Context:", prompt)
        self.assertNotIn("Decision guidance for interpreting a response:", prompt)
        customer_prompt = rag_service._build_prompt(
            "What is the refund policy?", "Account facts", "Refund policy."
        )
        self.assertIn("Decision guidance for interpreting a response:", customer_prompt)

    def test_prompt_omits_raw_email_from_document_evidence(self):
        sources = [{
            "document_name": "privacy.pdf",
            "chunk_text": "Example address: private@example.invalid. Mask it.",
        }]
        context = rag_service._build_context(sources)
        self.assertNotIn("private@example.invalid", context)
        self.assertIn("[email omitted]", context)

    def test_customer_name_is_not_added_to_prompt_context(self):
        context = CustomerContext(
            customer_id="C123", customer_name="Private Name", email_address="private@example.invalid",
            customer_segment="Business", region=None, pii_classification=None, vip_flag=None,
            accounts=[], tickets=[],
        )
        self.assertNotIn("Private Name", rag_service._build_customer_context(context))
        self.assertNotIn("private@example.invalid", rag_service._build_customer_context(context))

    def test_model_no_evidence_still_sets_model_reason(self):
        source = {
            "chunk_id": "privacy", "document_name": "privacy.pdf", "chunk_number": 1,
            "chunk_text": "Role-based masking applies to email.", "similarity_score": 0.9,
        }
        with patch.object(rag_service, "search_documents", return_value=[source]), patch.object(
            rag_service, "generate_response", return_value="NO_EVIDENCE\nAdditional text."
        ), patch.object(rag_service, "log_generation_diagnostics"):
            result = rag_service.answer_question(
                "Can the assistant show a customer email address to any authenticated user?"
            )
        self.assertEqual((result.decision, result.reason_code), ("NO_EVIDENCE", "MODEL_NO_EVIDENCE"))

    def test_privacy_response_is_buffered_and_does_not_expose_generated_email(self):
        source = {
            "chunk_id": "privacy", "document_name": "privacy.pdf", "chunk_number": 1,
            "chunk_text": "Role-based masking applies to email.", "similarity_score": 0.9,
        }
        streamed = []
        with patch.object(rag_service, "search_documents", return_value=[source]), patch.object(
            rag_service, "generate_response_stream",
            return_value=iter(["Follow the policy for private@", "example.invalid.\nCustomer Context:\nPrivate Name"]),
        ), patch.object(rag_service, "log_generation_diagnostics"):
            result = rag_service.answer_question(
                "Can the assistant show a customer email address to any authenticated user?",
                on_chunk=streamed.append,
            )
        self.assertEqual(streamed, [])
        self.assertNotIn("private@example.invalid", result.answer)
        self.assertNotIn("Private Name", result.answer)
        self.assertIn("[email omitted]", result.answer)

    def test_empty_privacy_response_is_reported_as_error(self):
        source = {
            "chunk_id": "privacy", "document_name": "privacy.pdf", "chunk_number": 1,
            "chunk_text": "Role-based masking applies to email.", "similarity_score": 0.9,
        }
        with patch.object(rag_service, "search_documents", return_value=[source]), patch.object(
            rag_service, "generate_response", return_value="\nCustomer Context:\nPrivate Name"
        ), patch.object(rag_service, "log_generation_diagnostics"):
            with self.assertRaisesRegex(ValueError, "did not produce a privacy-policy answer"):
                rag_service.answer_question(
                    "Can the assistant show a customer email address to any authenticated user?"
                )

    def test_customer_identifiers_in_evidence_or_response_disable_full_diagnostics(self):
        source = {"status": "CURRENT", "chunk_text": "Customer Name: Jane Doe"}
        self.assertFalse(rag_service._policy_only_diagnostics(
            "What is the service credit policy?", [source], False
        ))
        source["chunk_text"] = "Service-credit policy."
        self.assertFalse(rag_service._policy_only_diagnostics(
            "What is the service credit policy?", [source], False, "Contact jane@example.com."
        ))

    def test_strongest_credit_passage_excludes_mixed_refund_passage(self):
        sources = [
            {"chunk_id": "mixed", "status": "CURRENT",
             "chunk_text": "The refund window is separate. Service-credit remedy applies."},
            {"chunk_id": "credit", "status": "CURRENT",
             "chunk_text": "Service-credit recommendations use the affected monthly subscription."},
        ]
        selected = rag_service._select_prompt_sources("What is the service credit ceiling?", sources)
        self.assertEqual([source["chunk_id"] for source in selected], ["credit"])


class OllamaMetricsTests(unittest.TestCase):
    def test_non_streaming_response_collects_token_counts(self):
        response = MagicMock()
        response.json.return_value = {"response": "Answer", "prompt_eval_count": 12, "eval_count": 3}
        metrics = {}
        with patch.object(ollama_client.requests, "post", return_value=response):
            self.assertEqual(ollama_client.generate_response("Prompt", metrics=metrics), "Answer")
        self.assertEqual(metrics, {"prompt_eval_count": 12, "eval_count": 3})

    def test_explicit_temperature_is_sent_to_ollama(self):
        response = MagicMock()
        response.json.return_value = {"response": "Answer"}
        with patch.object(ollama_client.requests, "post", return_value=response) as post:
            ollama_client.generate_response("Prompt", temperature=0.0)
        self.assertEqual(post.call_args.kwargs["json"]["options"]["temperature"], 0.0)

    def test_diagnostics_record_selection_and_available_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "diagnostics.jsonl"
            with patch.object(interaction_logger, "LLM_DIAGNOSTICS_FILE", path):
                interaction_logger.log_generation_diagnostics(
                    "model", [{"chunk_id": "doc::1", "document_name": "doc.pdf"}],
                    {"prompt_eval_count": 12, "eval_count": 3}, "prompt", "raw answer",
                )
            record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(record["selected_passage_ids"], ["doc::1"])
        self.assertEqual(record["selected_source_names"], ["doc.pdf"])
        self.assertEqual((record["prompt_token_count"], record["completion_token_count"]), (12, 3))
        self.assertEqual((record["prompt"], record["raw_response"]), ("prompt", "raw answer"))

    def test_streaming_response_collects_final_token_counts(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_lines.return_value = iter([
            b'{"response":"Answer","done":false}',
            b'{"response":"","done":true,"prompt_eval_count":12,"eval_count":3}',
        ])
        metrics = {}
        with patch.object(ollama_client.requests, "post", return_value=response):
            self.assertEqual(list(ollama_client.generate_response_stream("Prompt", metrics=metrics)), ["Answer"])
        self.assertEqual(metrics, {"prompt_eval_count": 12, "eval_count": 3})

    def test_customer_logs_omit_email_addresses_in_questions(self):
        question = "Show private@example.invalid"
        with tempfile.TemporaryDirectory() as directory:
            rag_log = Path(directory) / "rag.csv"
            decision_log = Path(directory) / "decision.csv"
            with patch.object(interaction_logger, "CUSTOMER_RAG_LOG_FILE", rag_log), patch.object(
                interaction_logger, "DECISION_LOG_FILE", decision_log
            ):
                interaction_logger.log_customer_rag_interaction("", False, question, [], "Review.")
                interaction_logger.log_decision_interaction(
                    "HUMAN_REVIEW", "PII_ACCESS_REVIEW_REQUIRED", question, None, [], "Review.", "Review."
                )
            for path in (rag_log, decision_log):
                with path.open(encoding="utf-8", newline="") as log:
                    row = next(csv.DictReader(log))
                self.assertEqual(row["question"], "Show [email omitted]")


if __name__ == "__main__":
    unittest.main()
