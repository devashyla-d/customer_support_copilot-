import json
import os

import requests

from config import LLM_NUM_PREDICT, MODEL_NAME
from logs.token_metrics import collect_ollama_metrics, track_llm_call

OLLAMA_URL = f"{os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434').rstrip('/')}/api/generate"
STOP_SEQUENCES = ["User Question:", "Customer Question:"]


def generate_response(prompt, model=MODEL_NAME, *, metrics=None, extra_stop_sequences=(), temperature=None):
    options = {"num_predict": LLM_NUM_PREDICT, "stop": [*STOP_SEQUENCES, *extra_stop_sequences]}
    if temperature is not None:
        options["temperature"] = temperature
    with track_llm_call("generation") as observed:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": options,
            },
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()
        collect_ollama_metrics(result, observed)
        if metrics is not None:
            collect_ollama_metrics(result, metrics)
        return result["response"]


def generate_response_stream(prompt, model=MODEL_NAME, *, metrics=None, extra_stop_sequences=(), temperature=None):
    options = {"num_predict": LLM_NUM_PREDICT, "stop": [*STOP_SEQUENCES, *extra_stop_sequences]}
    if temperature is not None:
        options["temperature"] = temperature
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": options,
    }

    with track_llm_call("generation") as observed, requests.post(
        OLLAMA_URL,
        json=payload,
        stream=True,
        timeout=120,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if not line:
                continue

            chunk = json.loads(line)
            collect_ollama_metrics(chunk, observed)
            if metrics is not None:
                collect_ollama_metrics(chunk, metrics)
            text = chunk.get("response", "")
            if text:
                yield text

            if chunk.get("done"):
                break