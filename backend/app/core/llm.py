from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.provider = self.settings.resolved_llm_provider
        self.base_url = (self.settings.llm_base_url or ("https://api.openai.com/v1" if self.settings.llm_api_key else "")).rstrip("/")
        self.api_key = self.settings.llm_api_key
        self.model = self.settings.llm_model
        self.timeout = self.settings.llm_timeout_seconds
        self.gemini_keys = self.settings.gemini_key_list
        self.gemini_model = self.settings.gemini_model
        self.gemini_base_url = self.settings.gemini_base_url.rstrip("/")

    @property
    def enabled(self) -> bool:
        if self.provider == "gemini":
            return bool(self.gemini_keys)
        if self.provider == "openai":
            return bool(self.base_url)
        return False

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2, max_tokens: int = 800) -> str | None:
        if not self.enabled:
            return None
        if self.provider == "gemini":
            return self._chat_gemini(messages, temperature=temperature, max_tokens=max_tokens)
        return self._chat_openai(messages, temperature=temperature, max_tokens=max_tokens)

    def _chat_openai(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str | None:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:  # pragma: no cover - network dependent
            logger.warning("OpenAI-compatible LLM request failed: %s", exc)
            return None

    @staticmethod
    def _gemini_payload(messages: list[dict[str, str]], temperature: float, max_tokens: int) -> dict[str, Any] | None:
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role", "user")
            text = message.get("content", "")
            if not text:
                continue
            if role == "system":
                system_parts.append({"text": text})
            else:
                contents.append({"role": "model" if role == "assistant" else "user", "parts": [{"text": text}]})
        if not contents:
            return None
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        return payload

    def _chat_gemini(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str | None:
        payload = self._gemini_payload(messages, temperature=temperature, max_tokens=max_tokens)
        if payload is None:
            return None
        url = f"{self.gemini_base_url}/models/{self.gemini_model}:generateContent"
        last_error: Exception | None = None
        for index, key in enumerate(self.gemini_keys, start=1):
            headers = {"Content-Type": "application/json", "x-goog-api-key": key}
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(url, headers=headers, json=payload)
                    response.raise_for_status()
                    data = response.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    raise ValueError("Gemini returned no candidates")
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = "".join(part.get("text", "") for part in parts).strip()
                if text:
                    return text
            except Exception as exc:  # pragma: no cover - network/key dependent
                last_error = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                logger.warning("Gemini request failed with key #%s (status=%s)", index, status)
        if last_error:
            logger.warning("All Gemini keys failed: %s", last_error)
        return None

    def chat_json(self, messages: list[dict[str, str]], temperature: float = 0.1) -> dict[str, Any] | None:
        text = self.chat(messages, temperature=temperature, max_tokens=1000)
        if not text:
            return None
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        import json

        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None


@lru_cache
def get_llm_client() -> LLMClient:
    return LLMClient()
