import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import logs.token_metrics as token_metrics
import rag.rag_service as rag_service
from decision_engine.decision_service import DecisionResult


APP = Path(__file__).resolve().parents[1] / "app.py"


class DemoRoleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        patches = (
            patch.object(token_metrics, "TOKEN_METRICS_FILE", Path(self.directory.name) / "metrics.jsonl"),
            patch("ingestion.document_manager.get_document_inventory",
                  return_value=pd.DataFrame(columns=["document_name"])),
            patch("ingestion.chunker.get_saved_chunks", return_value=pd.DataFrame(columns=["document_name"])),
            patch("logs.logger.log_customer_rag_interaction"),
            patch("logs.logger.log_decision_interaction"),
            patch.dict("os.environ", {"COPILOT_SHOW_ADMIN": "true", "COPILOT_SHOW_DEVELOPER": "true"}),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def app(self):
        return AppTest.from_file(str(APP), default_timeout=30).run()

    def test_default_support_and_admin_tabs_and_action_gate(self):
        with patch("vectordb.chroma_service.index_embeddings") as index:
            app = self.app()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key="demo_role").value, "Support User")
            self.assertEqual(app.selectbox(key="demo_role").label, "Role")
            self.assertEqual(list(app.tabs), [])
            self.assertFalse(any("Simulated role, not authentication" in item.value for item in app.caption))
            self.assertEqual(app.text_area(key="rag_question").label, "How can I assist you today?")
            self.assertFalse(any(exp.label == "TokenOps Metrics" for exp in app.expander))

            app.selectbox(key="demo_role").select("Admin").run()
            self.assertFalse(app.exception)
            self.assertEqual([tab.label for tab in app.tabs],
                             ["Copilot", "Knowledge Management", "Developer Tools"])
            app.run()
            self.assertEqual(app.selectbox(key="demo_role").value, "Admin")

            app.button(key="index_chroma_embeddings").click()
            app.selectbox(key="demo_role").select("Support User").run()
            self.assertFalse(app.exception)
            self.assertEqual(list(app.tabs), [])
            index.assert_not_called()

    def test_shared_demo_document_reference_is_available_to_both_roles(self):
        documents = Path(self.directory.name) / "documents"
        documents.mkdir()
        (documents / "demo.txt").write_text("Shared demo evidence.", encoding="utf-8")
        source = {
            "document_name": "demo.txt", "chunk_text": "Shared demo evidence.",
            "version": "1.0", "status": "CURRENT",
        }
        result = DecisionResult("RESPOND", "EVIDENCE_SUPPORTED", "Answer.", [source], "")
        with (
            patch.object(rag_service, "answer_question", return_value=result) as answer,
            patch("ingestion.document_manager.DOCUMENTS_DIR", documents),
        ):
            for role in ("Support User", "Admin"):
                with self.subTest(role=role):
                    app = self.app()
                    app.selectbox(key="demo_role").select(role).run()
                    app.text_area(key="rag_question").set_value("Question")
                    app.button(key="ask_rag_question").click().run()
                    self.assertFalse(app.exception)
                    self.assertEqual(app.get("download_button")[0].proto.label, "📄 demo")
                    self.assertIn("Version: 1.0", "\n".join(item.value for item in app.html))
                    self.assertEqual(answer.call_args.kwargs["demo_role"], role)

    def test_consecutive_questions_and_reset_for_both_roles(self):
        documents = Path(self.directory.name) / "documents"
        documents.mkdir()
        for account in ("A00001", "A00003"):
            (documents / f"{account}.txt").write_text("Demo evidence.", encoding="utf-8")

        calls = []

        @token_metrics.track_request
        def answer(question, **kwargs):
            self.assertTrue(st.session_state["rag_is_processing"])
            self.assertIsNone(st.session_state["rag_current_result"])
            self.assertIsNone(st.session_state["rag_metrics"])
            actions = {
                call.kwargs.get("key"): call.kwargs
                for call in button.call_args_list
                if call.kwargs.get("key") in {"ask_rag_question", "new_rag_question"}
            }
            self.assertTrue(actions["ask_rag_question"]["disabled"])
            self.assertTrue(actions["new_rag_question"]["disabled"])
            actions["ask_rag_question"]["on_click"]()
            actions["new_rag_question"]["on_click"]()
            self.assertTrue(st.session_state["rag_is_processing"])
            self.assertEqual(st.session_state["rag_question"], question)
            calls.append((question, kwargs["customer_id"], kwargs["account_id"], kwargs["demo_role"]))
            kwargs["on_chunk"]("Streamed answer.")
            account = kwargs["account_id"]
            context = SimpleNamespace(
                customer_name=None, customer_segment="Demo", tickets=[],
                accounts=[SimpleNamespace(
                    account_id=account, account_status="Active", product_name="Demo Product",
                    plan_tier="Standard", refund_policy_type="30-day", support_sla="Standard",
                )],
            )
            source = {"document_name": f"{account}.txt", "version": "1", "status": "CURRENT"}
            return DecisionResult(
                "RESPOND", "EVIDENCE_SUPPORTED", f"Answer for {account}.", [source],
                "Review evidence.", customer_context=context, knowledge_sources=[source],
            )

        with (
            patch.object(rag_service, "answer_question", new=answer),
            patch.object(st, "button", wraps=st.button) as button,
            patch("ingestion.document_manager.DOCUMENTS_DIR", documents),
        ):
            for role in ("Support User", "Admin"):
                with self.subTest(role=role):
                    app = self.app()
                    app.selectbox(key="demo_role").select(role).run()
                    for question, customer, account in (
                        ("First question", "C0001", "A00001"),
                        ("Second question", "C0002", "A00003"),
                    ):
                        app.text_input(key="rag_customer_id").set_value(customer)
                        app.text_input(key="rag_account_id").set_value(account)
                        app.text_area(key="rag_question").set_value(question)
                        app.button(key="ask_rag_question").click().run()
                        self.assertFalse(app.exception)
                        self.assertIn(f"Answer for {account}.", [item.value for item in app.markdown])
                        self.assertEqual(app.get("download_button")[0].proto.label, f"📄 {account}")
                        self.assertFalse(app.button(key="ask_rag_question").disabled)
                        self.assertFalse(app.button(key="new_rag_question").disabled)
                    self.assertNotIn("Answer for A00001.", [item.value for item in app.markdown])
                    self.assertNotIn("A00001", "\n".join(item.value for item in app.html))
                    app.button(key="new_rag_question").click().run()
                    self.assertFalse(app.exception)
                    self.assertEqual(app.selectbox(key="demo_role").value, role)
                    self.assertEqual(app.text_input(key="rag_customer_id").value, "")
                    self.assertEqual(app.text_input(key="rag_account_id").value, "")
                    self.assertEqual(app.text_area(key="rag_question").value, "")
                    self.assertIsNone(app.session_state["rag_current_result"])
                    self.assertIsNone(app.session_state["rag_metrics"])
                    self.assertEqual(list(app.get("download_button")), [])
                    self.assertNotIn("Answer", [item.value for item in app.subheader])
                    self.assertNotIn("👤 Customer Snapshot", [item.value for item in app.subheader])
                    self.assertFalse(any(exp.label == "TokenOps Metrics" for exp in app.expander))
        self.assertEqual(calls, [
            (question, customer, account, role)
            for role in ("Support User", "Admin")
            for question, customer, account in (
                ("First question", "C0001", "A00001"),
                ("Second question", "C0002", "A00003"),
            )
        ])

    def test_failed_submission_clears_previous_result_and_can_retry(self):
        results = [
            DecisionResult("RESPOND", "TEST", "First answer.", [], ""),
            requests.ConnectionError("offline"),
            DecisionResult("RESPOND", "TEST", "Retry answer.", [], ""),
        ]
        with patch.object(rag_service, "answer_question", side_effect=results) as answer:
            app = self.app()
            for question in ("First", "Second", "Retry"):
                app.text_area(key="rag_question").set_value(question)
                app.button(key="ask_rag_question").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.button(key="ask_rag_question").disabled)
                self.assertFalse(app.button(key="new_rag_question").disabled)
                if question == "Second":
                    self.assertEqual([item.value for item in app.error], ["Unable to reach Ollama"])
                    self.assertIsNone(app.session_state["rag_current_result"])
                    self.assertNotIn("First answer.", [item.value for item in app.markdown])
            self.assertIn("Retry answer.", [item.value for item in app.markdown])
            self.assertEqual(answer.call_count, 3)

    def test_admin_metrics_are_request_scoped_and_cleared_on_role_switch(self):
        @token_metrics.track_request
        def answer(_question, **_kwargs):
            with token_metrics.track_llm_call("pre_router") as observed:
                observed.update(prompt_eval_count=10, eval_count=2)
            with token_metrics.track_retrieval():
                pass
            with token_metrics.track_llm_call("generation") as observed:
                observed.update(prompt_eval_count=5)
            return DecisionResult("RESPOND", "TEST", "Previous answer.", [], "")

        with patch.object(rag_service, "answer_question", new=answer):
            app = self.app()
            app.selectbox(key="demo_role").select("Admin").run()
            app.text_input(key="rag_customer_id").set_value("C0001")
            app.text_area(key="rag_question").set_value("Test question")
            app.button(key="ask_rag_question").click().run()
            self.assertFalse(app.exception)
            metrics = app.session_state["rag_metrics"]
            metrics.update(
                pre_router_latency_ms=12080.551,
                retrieval_latency_ms=16398.544,
                generation_latency_ms=33459.916,
                total_request_latency_ms=61948.861,
            )
            app.session_state["rag_metrics"] = metrics
            app.run()
            panel = next(exp for exp in app.expander if exp.label == "TokenOps Metrics")
            self.assertFalse(panel.proto.expanded)
            captions = " ".join(item.value for item in panel.caption)
            self.assertIn("Retrieval: Yes", captions)
            rows = panel.table[0].value.set_index("Stage").to_dict("index")
            self.assertEqual(rows["Pre-router"], {
                "Prompt tokens": "10", "Completion tokens": "2",
                "Total tokens": "12", "Latency (s)": "12.08",
            })
            self.assertEqual(rows["Retrieval"]["Latency (s)"], "16.40")
            self.assertEqual(rows["Generation"], {
                "Prompt tokens": "5", "Completion tokens": "Unavailable",
                "Total tokens": "Unavailable", "Latency (s)": "33.46",
            })
            self.assertEqual(rows["Request total"]["Total tokens"], "Unavailable")
            self.assertEqual(rows["Request total"]["Latency (s)"], "61.95")
            self.assertEqual(app.session_state["rag_metrics"]["pre_router_total_tokens"], 12)

            metrics.update(
                pre_router_prompt_tokens=None, pre_router_completion_tokens=None,
                pre_router_total_tokens=None, generation_completion_tokens=91,
                generation_total_tokens=96,
            )
            app.session_state["rag_metrics"] = metrics
            app.run()
            panel = next(exp for exp in app.expander if exp.label == "TokenOps Metrics")
            rows = panel.table[0].value.set_index("Stage").to_dict("index")
            self.assertEqual(rows["Pre-router"]["Prompt tokens"], "Unavailable")
            self.assertEqual(rows["Pre-router"]["Completion tokens"], "Unavailable")
            self.assertEqual(rows["Pre-router"]["Total tokens"], "Unavailable")
            self.assertEqual(rows["Generation"]["Total tokens"], "96")
            self.assertEqual(rows["Request total"]["Total tokens"], "Unavailable")

            app.selectbox(key="demo_role").select("Support User").run()
            self.assertFalse(app.exception)
            self.assertIsNone(app.session_state["rag_current_result"])
            self.assertNotIn("Previous answer.", [item.value for item in app.markdown])
            self.assertEqual(app.text_input(key="rag_customer_id").value, "")
            self.assertEqual(app.text_area(key="rag_question").value, "")
            self.assertFalse(any(exp.label == "TokenOps Metrics" for exp in app.expander))
            app.selectbox(key="demo_role").select("Admin").run()
            self.assertFalse(any(exp.label == "TokenOps Metrics" for exp in app.expander))
            self.assertIsNone(app.session_state.get("rag_metrics"))

    def test_other_session_does_not_inherit_metrics(self):
        @token_metrics.track_request
        def answer(question, **_kwargs):
            return DecisionResult("CLARIFY", "TEST", question, [], "")

        with patch.object(rag_service, "answer_question", new=answer):
            first = self.app()
            first.selectbox(key="demo_role").select("Admin").run()
            first.text_area(key="rag_question").set_value("First session")
            first.button(key="ask_rag_question").click().run()
            self.assertEqual(first.session_state["rag_metrics"]["total_llm_tokens"], 0)
            panel = next(exp for exp in first.expander if exp.label == "TokenOps Metrics")
            self.assertIn("Retrieval: No", [item.value for item in panel.caption])
            rows = panel.table[0].value.set_index("Stage").to_dict("index")
            self.assertEqual(rows["Pre-router"]["Total tokens"], "0")
            self.assertEqual(rows["Request total"]["Total tokens"], "0")

            second = self.app()
            second.selectbox(key="demo_role").select("Admin").run()
            self.assertFalse(any(exp.label == "TokenOps Metrics" for exp in second.expander))
            second.text_area(key="rag_question").set_value("Second session")
            second.button(key="ask_rag_question").click().run()
            self.assertNotEqual(first.session_state["rag_metrics"]["request_id"],
                                second.session_state["rag_metrics"]["request_id"])
            self.assertNotIn("First session", [item.value for item in second.markdown])

    def test_existing_tab_configuration_still_applies_to_admin(self):
        with patch.dict("os.environ", {"COPILOT_SHOW_ADMIN": "false"}):
            app = self.app()
            app.selectbox(key="demo_role").select("Admin").run()
            self.assertFalse(app.exception)
            self.assertEqual([tab.label for tab in app.tabs], ["Copilot", "Developer Tools"])


if __name__ == "__main__":
    unittest.main()
