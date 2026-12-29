"""Optional local LLM narrator through Ollama.

No cloud service is used. When Ollama is not running (or GRIDTWIN_USE_LLM is
not set), every agent still returns its full deterministic result. The LLM only
adds a short written explanation; it never computes transformer values.
"""
from __future__ import annotations

import json
import os
import urllib.request

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:4b"

INSTRUCTIONS = {
    "diagnosis": "You are the diagnosis agent of GridTwin AI. Explain in 2 to 4 short sentences what the "
                 "evidence shows about the transformer condition. Use only the given facts. Do not invent numbers.",
    "prediction": "You are the prediction agent of GridTwin AI. Explain in 2 to 4 short sentences what the "
                  "failure risk and remaining useful life mean for the operator. Use only the given facts.",
    "simulation": "You are the simulation agent of GridTwin AI. Explain in 2 to 4 short sentences how the "
                  "what-if alternatives compare with the baseline. Use only the given facts.",
    "maintenance": "You are the maintenance planning agent of GridTwin AI. Explain in 2 to 4 short sentences why "
                   "the recommended action is suitable and that an engineer must approve it. Use only the given facts.",
}


class OllamaNarrator:
    """Small client for one local Ollama model shared by all four agents."""

    def __init__(self, model: str | None = None, url: str | None = None, timeout: float = 10.0):
        self.url = (url or os.environ.get("GRIDTWIN_OLLAMA_URL", DEFAULT_URL)).rstrip("/")
        self.model = model or os.environ.get("GRIDTWIN_OLLAMA_MODEL", DEFAULT_MODEL)
        self.timeout = timeout

    def explain(self, role: str, task: str, facts: dict) -> tuple[str | None, str | None]:
        """Return (text, error). Never raises."""
        prompt = (f"{INSTRUCTIONS.get(role, 'Explain these facts briefly.')}\n"
                  f"Task: {task}\nFacts (JSON): {json.dumps(facts, ensure_ascii=True, default=str)}")
        body = json.dumps(dict(model=self.model, prompt=prompt, stream=False,
                               options=dict(temperature=0.1, num_predict=160))).encode("utf-8")
        req = urllib.request.Request(self.url + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = (data.get("response") or "").strip()
            return (text, None) if text else (None, "empty response from Ollama")
        except Exception as e:                                    # noqa: BLE001 - optional service
            return None, f"{type(e).__name__}: {e}"


def add_explanation(result: dict, narrator, role: str, task: str) -> dict:
    """Attach an LLM explanation when a narrator is given; else keep deterministic output."""
    if narrator is None:
        return result
    facts = {k: v for k, v in result.items() if k != "explanation"}
    text, err = narrator.explain(role=role, task=task, facts=facts)
    if text:
        result["explanation"] = text
    else:
        result.setdefault("limitations", []).append(
            f"Local LLM explanation unavailable; deterministic output used ({err})")
    return result
