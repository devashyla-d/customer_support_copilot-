import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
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
            self.assertEqual([tab.label for tab in app.tabs], ["Copilot"])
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
            self.assertEqual([tab.label for tab in app.tabs], ["Copilot"])
            index.assert_not_called()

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
