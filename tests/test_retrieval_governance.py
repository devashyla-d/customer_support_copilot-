import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chromadb

import vectordb.chroma_service as chroma
import vectordb.hybrid_search as hybrid_search
import rag.rag_service as rag_service
from pre_router.models import PreRouteDecision


class RetrievalGovernanceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.documents = root / "documents.csv"
        self.uploads = root / "uploads.csv"
        self.documents.write_text(
            "document_id,file_name,status,version,effective_date,supersedes_document_id\n"
            "current,current.pdf,CURRENT,4.1,2020-01-01,old\n"
            "old,old.docx,ARCHIVED,2.7,,\n"
            "future,future.pdf,CURRENT,5.0,2999-01-01,\n",
            encoding="utf-8",
        )
        self.uploads.write_text(
            "document_name,status\nold.docx,Active\nupload.txt,Active\nARCHIVED_legacy.txt,Active\n",
            encoding="utf-8",
        )
        self.client = chromadb.EphemeralClient()
        self.collection = self.client.create_collection(
            "retrieval_test", metadata={"hnsw:space": "cosine"}
        )
        self.addCleanup(self.client.delete_collection, "retrieval_test")
        self.collection.add(
            ids=["old", "current", "active", "future", "unregistered", "legacy"],
            embeddings=[[1.0, 0.0], [0.8, 0.2], [0.9, 0.1], [1.0, 0.0], [1.0, 0.0], [0.4, 0.6]],
            documents=["old policy 40%", "current policy 25%", "upload",
                       "future policy", "unknown policy", "legacy policy"],
            metadatas=[
                {"document_name": name, "chunk_number": 1}
                for name in ("old.docx", "current.pdf", "upload.txt",
                             "future.pdf", "unregistered.pdf", "ARCHIVED_legacy.txt")
            ],
        )
        for attribute, value in (
            ("DOCUMENT_REGISTRY_PATH", self.documents),
            ("UPLOAD_REGISTRY_PATH", self.uploads),
            ("initialize_collection", lambda: self.collection),
            ("generate_embedding", lambda text: [1.0, 0.0]),
        ):
            p = patch.object(chroma, attribute, value)
            p.start()
            self.addCleanup(p.stop)
        for attribute, value in (
            ("generate_embedding", lambda text: [1.0, 0.0]),
            ("_get_reranker", lambda: SimpleNamespace(
                predict=lambda pairs, show_progress_bar: [1.0] * len(pairs)
            )),
        ):
            p = patch.object(hybrid_search, attribute, value)
            p.start()
            self.addCleanup(p.stop)

    def test_current_query_filters_before_top_k_and_prioritizes_current(self):
        results = chroma.search_documents("What is the current policy?", top_k=2)
        self.assertEqual([r["document_name"] for r in results], ["current.pdf", "upload.txt"])
        self.assertEqual(results[0]["status"], "CURRENT")
        self.assertEqual(results[0]["version"], "4.1")
        self.assertEqual(results[1]["status"], "ACTIVE")

    def test_old_policy_may_retrieve_archived(self):
        results = chroma.search_documents("What did the old policy allow?", top_k=2)
        self.assertEqual(results[0]["document_name"], "old.docx")
        self.assertEqual(results[0]["status"], "ARCHIVED")
        self.assertEqual(results[1]["document_name"], "current.pdf")

    def test_current_query_reflects_registry_changes_without_reindexing(self):
        self.documents.write_text(
            self.documents.read_text(encoding="utf-8").replace("current.pdf,CURRENT", "current.pdf,ARCHIVED"),
            encoding="utf-8",
        )
        results = chroma.search_documents("What is the current policy?", top_k=5)
        self.assertEqual([r["document_name"] for r in results], ["upload.txt"])

    def test_superseded_current_status_and_inactive_upload_are_excluded(self):
        self.documents.write_text(
            self.documents.read_text(encoding="utf-8").replace(
                "old,old.docx,ARCHIVED", "old,old.docx,CURRENT"
            ),
            encoding="utf-8",
        )
        self.uploads.write_text(
            self.uploads.read_text(encoding="utf-8").replace("upload.txt,Active", "upload.txt,Inactive"),
            encoding="utf-8",
        )
        results = chroma.search_documents("What is the current policy?", top_k=5)
        self.assertEqual([r["document_name"] for r in results], ["current.pdf"])

    def test_historical_marker_requires_policy_context(self):
        results = chroma.search_documents("Is this customer old enough?", top_k=5)
        self.assertNotIn("old.docx", [r["document_name"] for r in results])

    def test_old_refund_window_retrieves_archived_policy(self):
        results = chroma.search_documents("What was the old refund window?", top_k=2)
        self.assertEqual([r["document_name"] for r in results], ["old.docx", "current.pdf"])

    def test_missing_registry_fails_explicitly(self):
        self.documents.unlink()
        with self.assertRaises(FileNotFoundError):
            chroma.search_documents("What is the policy?")

    def test_historical_answer_is_marked_superseded(self):
        with patch.object(rag_service, "generate_response", return_value="The old policy allowed 40%."):
            result = rag_service.answer_question("What did the old policy allow?")
        self.assertEqual(result.decision, "RESPOND")
        self.assertIn("superseded", result.answer)
        self.assertIn("must not be used for current decisions", result.answer)

    def test_historical_clarification_uses_archived_retrieval(self):
        with (
            patch.object(rag_service, "evaluate_pre_route",
                         return_value=PreRouteDecision("CLARIFY", "MISSING_POLICY", False, 0.9)),
            patch.object(rag_service, "generate_response", return_value="The old policy allowed 40%."),
        ):
            result = rag_service.answer_question("What did the old policy allow?")
        self.assertEqual(result.decision, "RESPOND")
        self.assertEqual(result.knowledge_sources[0]["status"], "ARCHIVED")
        self.assertIn("superseded", result.answer)
        self.assertIn("must not be used for current decisions", result.answer)


if __name__ == "__main__":
    unittest.main()
