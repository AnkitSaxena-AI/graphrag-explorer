"""LLM provider abstraction.

The whole package talks to one tiny interface -- ``LLM.complete(prompt)`` --
so the agent code is provider-agnostic. Heavy provider SDKs are imported
*lazily* inside each client, which means the offline tests (and anyone without
a key) can import this module and run the graph with a stub or the extractive
fallback, with no langchain / API dependency at all.
"""
from __future__ import annotations

import os
from typing import Optional


class LLM:
    """Base interface. A model is anything that maps a prompt to text."""

    name: str = "llm"
    is_generative: bool = True

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        raise NotImplementedError


class GroqLLM(LLM):
    """Groq chat models (recommended: free, fast, OpenAI-compatible)."""

    is_generative = True

    def __init__(self, model: str, api_key: str, temperature: float = 0.1,
                 max_tokens: int = 1024):
        self.name = f"groq:{model}"
        self.model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        # Lazy import so the package works without langchain installed.
        from langchain_groq import ChatGroq

        self._client = ChatGroq(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
        )

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = []
        if system:
            messages.append(SystemMessage(content=system))
        messages.append(HumanMessage(content=prompt))
        resp = self._client.invoke(messages)
        return resp.content if hasattr(resp, "content") else str(resp)


class GeminiLLM(LLM):
    """Google Gemini fallback provider (free tier via AI Studio)."""

    is_generative = True

    def __init__(self, model: str, api_key: str, temperature: float = 0.1,
                 max_tokens: int = 1024):
        self.name = f"gemini:{model}"
        self.model = model
        from langchain_google_genai import ChatGoogleGenerativeAI

        self._client = ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            max_output_tokens=max_tokens,
            google_api_key=api_key,
        )

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = []
        if system:
            messages.append(SystemMessage(content=system))
        messages.append(HumanMessage(content=prompt))
        resp = self._client.invoke(messages)
        return resp.content if hasattr(resp, "content") else str(resp)


class ExtractiveFallbackLLM(LLM):
    """A non-generative marker used when no API key is configured.

    The graph still loads from cache and retrieval still runs; the answer is
    assembled extractively from the retrieved relationships and passages (see
    :func:`graphrag.qa.answer`). This keeps the app usable with zero secrets.
    """

    name = "extractive-fallback"
    is_generative = False

    def complete(self, prompt: str, system: Optional[str] = None) -> str:  # pragma: no cover
        raise RuntimeError(
            "ExtractiveFallbackLLM cannot generate text; qa.answer() handles it."
        )


def get_llm(settings, api_key: Optional[str] = None) -> Optional[LLM]:
    """Construct the configured provider, or return ``None`` if no key is set.

    Resolution order for the key: explicit ``api_key`` arg, then the provider's
    standard env var (``GROQ_API_KEY`` / ``GOOGLE_API_KEY``).
    """
    provider = (settings.provider or "groq").lower()
    if provider == "groq":
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            return None
        return GroqLLM(settings.groq_model, key, settings.temperature,
                       settings.max_tokens)
    if provider in ("gemini", "google"):
        key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not key:
            return None
        return GeminiLLM(settings.gemini_model, key, settings.temperature,
                         settings.max_tokens)
    raise ValueError(f"Unknown provider: {settings.provider!r}")
