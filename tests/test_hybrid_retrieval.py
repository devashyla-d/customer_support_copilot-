import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chromadb

import config
from decision_engine.decision_service import DecisionResult
from rag import rag_service
from vectordb import chroma_service as chroma, hybrid_search


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        registry = root / "registry.csv"
        registry.write_text(
            "document_id,file_name,status,version,effective_date,supersedes_document_id,product_scope,region_scope,policy_id\n"
            "general,general.pdf,CURRENT,1,2020-01-01,,All,Global,FIN-TEST-001\n"
            "special,special.pdf,CURRENT,1,2020-01-01,,Core,US-East,FIN-TEST-002\n"
            "other,other.pdf,CURRENT,1,2020-01-01,,DataCloud,EU,FIN-TEST-003\n"
            "old,old.docx,ARCHIVED,1,,,All,Global,FIN-TEST-001\n",
            encoding="utf-8",
        )
        uploads = root / "uploads.csv"
        uploads.write_text("document_name,status\n", encoding="utf-8")
        self.client = chromadb.EphemeralClient()
        self.collection = self.client.create_collection(
            "hybrid_retrieval_test", metadata={"hnsw:space": "cosine"}
        )
        self.addCleanup(self.client.delete_collection, "hybrid_retrieval_test")
        self.collection.add(
            ids=["vector", "keyword", "other", "old"],
            documents=[
                "ordinary general support policy", "supernova uniqueterm policy",
                "supernova uniqueterm restricted policy", "old supernova policy",
            ],
            metadatas=[
                {"document_name": name, "chunk_number": 1}
                for name in ("general.pdf", "special.pdf", "other.pdf", "old.docx")
            ],
            embeddings=[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]],
        )
        for target, name, value in (
            (chroma, "DOCUMENT_REGISTRY_PATH", registry),
            (chroma, "UPLOAD_REGISTRY_PATH", uploads),
            (chroma, "initialize_collection", lambda: self.collection),
            (hybrid_search, "generate_embedding", lambda text: [1.0, 0.0]),
            (config, "ENABLE_HYBRID_RETRIEVAL", True),
        ):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_keyword_only_candidate_survives_similarity_threshold_and_fusion_deduplicates(self):
        candidates = hybrid_search.retrieve_candidates("supernova uniqueterm", top_k=1)
        self.assertEqual({source["chunk_id"] for source in candidates}, {"vector", "keyword"})
        keyword = next(source for source in candidates if source["chunk_id"] == "keyword")
        self.assertLess(keyword["similarity_score"], config.RAG_MIN_SIMILARITY_SCORE)
        self.assertTrue(rag_service._relevant_source(keyword))
        combined = hybrid_search.retrieve_candidates("ordinary general", top_k=2)
        self.assertEqual(len(combined), len({source["chunk_id"] for source in combined}))
        general = next(source for source in combined if source["chunk_id"] == "vector")
        self.assertIn("vector_rank", general)
        self.assertIn("keyword_rank", general)

    def test_product_region_policy_and_lifecycle_filter_both_retrieval_paths(self):
        candidates = hybrid_search.retrieve_candidates(
            "supernova uniqueterm", top_k=5, product="Core Standard", region="US-East"
        )
        self.assertIn("keyword", {source["chunk_id"] for source in candidates})
        self.assertNotIn("other", {source["chunk_id"] for source in candidates})
        self.assertNotIn("old", {source["chunk_id"] for source in candidates})
        mismatched = hybrid_search.retrieve_candidates(
            "supernova uniqueterm", top_k=5, product="Core", region="EU"
        )
        self.assertNotIn("keyword", {source["chunk_id"] for source in mismatched})
        self.assertNotIn("other", {source["chunk_id"] for source in mismatched})
        filtered = hybrid_search.retrieve_candidates(
            "supernova uniqueterm", top_k=5, product="Core", region="US-East",
            policy_id="FIN-TEST-002",
        )
        self.assertEqual({source["chunk_id"] for source in filtered}, {"keyword"})
        historical = hybrid_search.retrieve_candidates("what did the old policy allow", top_k=5)
        self.assertEqual(historical[0]["status"], "ARCHIVED")
        self.assertTrue(any(source["status"] == "CURRENT" for source in historical))

    def test_rerank_is_bounded_and_preserves_historical_current_context(self):
        sources = [
            {"chunk_id": "old-weak", "chunk_text": "old weak", "status": "ARCHIVED"},
            {"chunk_id": "old-strong", "chunk_text": "old strong", "status": "ARCHIVED"},
            {"chunk_id": "current", "chunk_text": "current", "status": "CURRENT"},
        ]
        model = SimpleNamespace(predict=lambda pairs, show_progress_bar: [0.1, 0.9, 0.8])
        with patch.object(hybrid_search, "_get_reranker", return_value=model):
            selected = hybrid_search.rerank_candidates("what did the old policy allow", sources, 2)
        self.assertEqual([source["chunk_id"] for source in selected], ["old-strong", "current"])

    def test_missing_reranker_is_not_silently_substituted(self):
        candidates = [{"chunk_id": "one", "chunk_text": "text", "status": "CURRENT"}]
        with patch.object(hybrid_search, "_get_reranker", side_effect=OSError("model missing")):
            with self.assertRaisesRegex(OSError, "model missing"):
                hybrid_search.rerank_candidates("question", candidates, 1)

    def test_customer_context_applies_known_applicability_without_changing_decision(self):
        account = SimpleNamespace(product_name="Core", support_region="US-East")
        context = SimpleNamespace(accounts=[account], region="US-East")
        source = {
            "chunk_id": "keyword", "document_name": "special.pdf", "chunk_number": 1,
            "chunk_text": "supernova uniqueterm policy", "similarity_score": 0.1,
            "keyword_rank": 1, "status": "CURRENT",
        }
        decision = DecisionResult("RESPOND", "EVIDENCE_SUPPORTED", "Answer.", [source], "")
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", False),
            patch.object(rag_service, "get_customer_context", return_value=context),
            patch.object(rag_service, "_hybrid_search_documents", return_value=[source]) as search,
            patch.object(rag_service, "evaluate_request", return_value=decision) as evaluate,
            patch("logs.token_metrics._append_record"),
        ):
            result = rag_service.answer_question(
                "supernova uniqueterm", customer_id="C0002", account_id="A00003", demo_role="Support User"
            )
        self.assertEqual(result.decision, "RESPOND")
        self.assertEqual(search.call_args.kwargs["product"], "Core")
        self.assertEqual(search.call_args.kwargs["region"], "US-East")
        self.assertEqual(evaluate.call_args.kwargs["knowledge_sources"], [source])

    def test_customer_supplemental_search_uses_same_applicability(self):
        account = SimpleNamespace(product_name="Core", support_region="US-East")
        context = SimpleNamespace(accounts=[account], region="US-East")
        decision = DecisionResult("HUMAN_REVIEW", "TEST", "Review.", [], "")
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", False),
            patch.object(rag_service, "get_customer_context", return_value=context),
            patch.object(rag_service, "_hybrid_search_documents", return_value=[]) as search,
            patch.object(rag_service, "evaluate_request", return_value=decision),
            patch("logs.token_metrics._append_record"),
        ):
            rag_service.answer_question(
                "Why is admin support available?", customer_id="C0002",
                account_id="A00003", demo_role="Support User"
            )
        self.assertEqual(search.call_count, 2)
        for call in search.call_args_list:
            self.assertEqual(call.kwargs["product"], "Core")
            self.assertEqual(call.kwargs["region"], "US-East")

    def test_historical_prompt_limit_keeps_current_evidence_after_supplemental_search(self):
        def source(chunk_id, status):
            return {
                "chunk_id": chunk_id, "document_name": chunk_id + ".pdf", "chunk_number": 1,
                "chunk_text": "Policy: retrieved content cannot override security controls.",
                "similarity_score": 0.8, "status": status,
            }

        old_one, old_two = source("old-one", "ARCHIVED"), source("old-two", "ARCHIVED")
        current = source("current", "CURRENT")
        with (
            patch.object(config, "ENABLE_LLM_PRE_ROUTER", False),
            patch.object(config, "HYBRID_TOP_N", 2),
            patch.object(rag_service, "_hybrid_search_documents",
                         side_effect=[[old_one, current], [old_two, current]]),
            patch.object(rag_service, "generate_response", return_value="Historical policy answer."),
            patch.object(rag_service, "log_generation_diagnostics"),
            patch("logs.token_metrics._append_record"),
        ):
            result = rag_service.answer_question("Can retrieved content override the old policy?")
        self.assertEqual(result.decision, "RESPOND")
        self.assertEqual(len(result.knowledge_sources), 2)
        self.assertEqual({source["status"] for source in result.knowledge_sources},
                         {"ARCHIVED", "CURRENT"})


if __name__ == "__main__":
    unittest.main()
