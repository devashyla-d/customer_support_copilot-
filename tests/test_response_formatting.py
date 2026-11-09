import unittest
from unittest.mock import patch

import rag.rag_service as rag_service
from rag.response_formatting import (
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
            ["Customer Account Records", "Customer Privacy Data Request Procedure.pdf"],
        )
        self.assertEqual(
            format_source_links(sources)[1],
            (
                "Customer Privacy Data Request Procedure.pdf",
                "06_Customer_Privacy_Data_Request_Procedure.pdf",
            ),
        )


class RagPromptTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
