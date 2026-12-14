"""
LLM client for the Nova IR chatbot.

One tiny interface, three providers, so you can use whichever key you have:
    anthropic  -> Claude          (env ANTHROPIC_API_KEY)
    gemini     -> Google Gemini   (env GEMINI_API_KEY, has a free tier)
    openai     -> any OpenAI-compatible API: OpenAI, Groq, OpenRouter, ...
                  (env OPENAI_API_KEY, optional OPENAI_BASE_URL)
With no key the system still works in "extractive" mode (shows the passages).
"""

import os
from typing import Dict, List, Optional

PROVIDERS = ["anthropic", "gemini", "openai"]

DEFAULT_MODELS = {
    "anthropic": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
    "gemini": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
}

ENV_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
}


class LLMClient:
    def __init__(self, provider: str = "anthropic", api_key: Optional[str] = None,
                 model: Optional[str] = None, base_url: Optional[str] = None):
        self.provider = provider
        self.api_key = api_key or os.getenv(ENV_KEYS.get(provider, ""), "")
        self.model = model or DEFAULT_MODELS.get(provider, "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    # ------------------------------------------------------------------
    def generate(self, system: str, messages: List[Dict[str, str]],
                 max_tokens: int = 1200) -> str:
        """messages: [{"role": "user"|"assistant", "content": str}, ...]"""
        if not self.available:
            raise RuntimeError("No API key configured.")
        if self.provider == "anthropic":
            return self._anthropic(system, messages, max_tokens)
        if self.provider == "gemini":
            return self._gemini(system, messages, max_tokens)
        if self.provider == "openai":
            return self._openai(system, messages, max_tokens)
        raise ValueError(f"Unknown provider: {self.provider}")

    def _anthropic(self, system, messages, max_tokens):
        import anthropic

        client = anthropic.Anthropic(api_key=self.api_key)
        resp = client.messages.create(
            model=self.model, max_tokens=max_tokens, system=system, messages=messages
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()

    def _gemini(self, system, messages, max_tokens):
        import requests

        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent")
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [
                {"role": "user" if m["role"] == "user" else "model",
                 "parts": [{"text": m["content"]}]}
                for m in messages
            ],
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.3},
        }
        r = requests.post(url, json=body, timeout=60,
                          headers={"x-goog-api-key": self.api_key})
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()

    def _openai(self, system, messages, max_tokens):
        import requests

        r = requests.post(
            f"{self.base_url}/chat/completions", timeout=60,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "max_tokens": max_tokens, "temperature": 0.3,
                  "messages": [{"role": "system", "content": system}] + messages},
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


# ----------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------
LECTURE_SYSTEM = """You are a teaching assistant for a university course.
Answer the student's question using ONLY the lecture excerpts provided.
- Explain clearly and step by step, like a good teacher.
- After each key point cite the source as [file, location].
- If the excerpts only partly answer the question, say which part is not covered.
- Never invent content that is not in the excerpts.
- Reply in the same language as the student's question. If it is Arabic, write
  simple Egyptian-friendly Arabic and keep technical terms in English."""

WEB_SYSTEM = """You are a teaching assistant for a university course.
The student's question is NOT covered well in the course lectures, so you are
given web search results instead.
- Start by telling the student briefly that this was not found in the lectures
  and the answer comes from the web.
- Answer using the web results; cite sources as [title](url).
- If the results do not answer the question, say so honestly.
- Reply in the same language as the student's question. If it is Arabic, write
  simple Egyptian-friendly Arabic and keep technical terms in English."""

REWRITE_SYSTEM = """Rewrite the user's last message as ONE standalone English search
query for a course-materials search engine. Resolve pronouns using the chat
history, translate to English if needed, and keep only the key terms.
Output the query only, no quotes, no explanation."""
