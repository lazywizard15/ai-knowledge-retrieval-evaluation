from __future__ import annotations
import os
import httpx

SYSTEM_PROMPT = """You are an operations copilot. Use supplied tool evidence, do not invent facts, and return a concise answer. If evidence is insufficient, say so."""

class OpenAICompatibleClient:
    """Small adapter for OpenAI-compatible chat-completions endpoints."""
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None):
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")

    def available(self) -> bool:
        return bool(self.api_key)

    def complete(self, user_prompt: str, timeout: float = 30.0) -> str:
        if not self.api_key:
            raise RuntimeError("LLM_API_KEY is not configured")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
        }
        with httpx.Client(timeout=timeout) as client:
            r = client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
