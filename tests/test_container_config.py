import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ContainerConfigurationTests(unittest.TestCase):
    def inspect_config(self, **overrides):
        environment = os.environ.copy()
        environment.pop("OLLAMA_BASE_URL", None)
        environment.pop("COPILOT_LOG_DIR", None)
        environment.update(overrides)
        script = (
            "import json; import llm.ollama_client as client; "
            "import pre_router.pre_router_service as router; "
            "import logs.logger as logger; import logs.token_metrics as metrics; "
            "print(json.dumps([client.OLLAMA_URL, router.OLLAMA_URL, "
            "str(logger.DECISION_LOG_FILE), str(metrics.TOKEN_METRICS_FILE)]))"
        )
        return json.loads(subprocess.check_output([sys.executable, "-c", script], env=environment, text=True))

    def test_defaults_remain_unchanged(self):
        url, router_url, decision_log, token_log = self.inspect_config()
        self.assertEqual(url, "http://localhost:11434/api/generate")
        self.assertEqual(router_url, url)
        self.assertEqual(Path(decision_log), Path(__file__).resolve().parents[1] / "logs" / "decision_run_log.csv")
        self.assertEqual(Path(token_log), Path(__file__).resolve().parents[1] / "logs" / "token_metrics.jsonl")

    def test_environment_configures_both_model_calls_and_log_files(self):
        with tempfile.TemporaryDirectory() as directory:
            url, router_url, decision_log, token_log = self.inspect_config(
                OLLAMA_BASE_URL="http://host.example:11434/",
                COPILOT_LOG_DIR=directory,
            )
        self.assertEqual(url, "http://host.example:11434/api/generate")
        self.assertEqual(router_url, url)
        self.assertEqual(Path(decision_log), Path(directory) / "decision_run_log.csv")
        self.assertEqual(Path(token_log), Path(directory) / "token_metrics.jsonl")


if __name__ == "__main__":
    unittest.main()
