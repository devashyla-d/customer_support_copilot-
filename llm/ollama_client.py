import json

import requests

from config import LLM_NUM_PREDICT, MODEL_NAME

OLLAMA_URL = "http://localhost:11434/api/generate"
STOP_SEQUENCES = ["User Question:", "Customer Question:"]


def generate_response(prompt, model=MODEL_NAME, *, metrics=None, extra_stop_sequences=(), temperature=None):
    options = {"num_predict": LLM_NUM_PREDICT, "stop": [*STOP_SEQUENCES, *extra_stop_sequences]}
    if temperature is not None:
        options["temperature"] = temperature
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
    if metrics is not None:
        metrics.update({key: result[key] for key in ("prompt_eval_count", "eval_count") if key in result})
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

    with requests.post(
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
            if metrics is not None:
                metrics.update({key: chunk[key] for key in ("prompt_eval_count", "eval_count") if key in chunk})
            text = chunk.get("response", "")
            if text:
                yield text

            if chunk.get("done"):
                break