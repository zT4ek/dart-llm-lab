from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

from .settings import RagSettings


class VllmConnectionError(RuntimeError):
    """Raised when the vLLM HTTP endpoint cannot produce a chat response."""


class VllmChatClient:
    def __init__(self, settings: RagSettings):
        self.settings = settings
        self.chat_url = f"{settings.vllm_base_url}/chat/completions"

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        repetition_penalty: float | None = None,
        model: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model or self.settings.vllm_model,
            "messages": messages,
            "temperature": self.settings.temperature if temperature is None else temperature,
            "top_p": self.settings.top_p if top_p is None else top_p,
            "max_tokens": self.settings.max_tokens if max_tokens is None else max_tokens,
            "repetition_penalty": (
                self.settings.repetition_penalty
                if repetition_penalty is None
                else repetition_penalty
            ),
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.settings.vllm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.vllm_api_key}"

        request = urllib.request.Request(self.chat_url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.settings.request_timeout) as response:
                raw = response.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise VllmConnectionError(str(exc)) from exc

        try:
            parsed = json.loads(raw)
            content = parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise VllmConnectionError(f"unexpected vLLM response: {raw[:300]}") from exc
        return self.clean_output(str(content))

    def complete_prompt(self, prompt: str, system: str | None = None, **kwargs: Any) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, **kwargs)

    @staticmethod
    def clean_output(text: str) -> str:
        if not text:
            return ""
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        cleaned = cleaned.replace("<think>", "").replace("</think>", "")
        cleaned = re.sub(r"<ref>.*?</ref>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<ref>.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        role_tokens = (
            r"<\|im_end\|>|<\|im_start\|>|<start_of_turn>|<end_of_turn>"
            r"|<\|turn>|<turn\|>|\buser\n|\bassistant\n"
        )
        cleaned = re.split(role_tokens, cleaned)[0]
        cleaned = re.sub(r"^\s*(assistant|final)\s*[:：]?\s*", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()
