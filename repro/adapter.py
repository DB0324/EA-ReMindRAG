from __future__ import annotations

import os
import time
import uuid
import json
import urllib.request

from dataclasses import dataclass
from typing import Any


@dataclass
class Completion:
    text: str
    usage: dict[str, Any] | None
    request_id: str
    latency_ms: float


class OpenAIAdapter:
    """Instrumented LLM adapter with native Ollama support."""

    def __init__(self, settings: dict, retries: int = 3):
        self.settings = settings
        self.retries = retries
        self.base_url = settings["base_url"].rstrip("/")
        self.model = settings["name"]

        self.api_key = os.getenv(
            settings.get("api_key_env", ""),
            "not-needed"
        )

        self.provider = settings.get(
            "provider",
            "ollama" if ":11434" in self.base_url else "openai"
        )

        self.client = None

        if self.provider != "ollama":
            from openai import OpenAI

            self.client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=180,
                max_retries=0
            )

    def _ollama_complete(self, messages, max_tokens):

        base = self.base_url.removesuffix("/v1")
        url = base + "/api/chat"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.settings.get(
                "enable_thinking", False
            ),
            "options": {
                "temperature": self.settings.get(
                    "temperature", 0
                ),
                "num_ctx": self.settings.get(
                    "num_ctx", 8192
                ),
                "seed": self.settings.get(
                    "seed", 123
                ),
                "num_predict": max_tokens
            }
        }

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

        with urllib.request.urlopen(
            request, timeout=180
        ) as response:
            result = json.loads(response.read())

        text = result.get(
            "message", {}
        ).get("content", "").strip()

        finish_reason = result.get("done_reason")

        if not result.get("done", False):
            raise RuntimeError("Incomplete Ollama response")

        if finish_reason != "stop":
            raise RuntimeError(
                f"Ollama generation ended: {finish_reason}"
            )

        if not text:
            raise RuntimeError("Empty Ollama response")

        prompt_tokens = result.get("prompt_eval_count")
        completion_tokens = result.get("eval_count")

        if prompt_tokens is None or completion_tokens is None:
            raise RuntimeError("Missing Ollama token accounting")

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }

        return text, usage

    def _openai_complete(self, messages, max_tokens):

        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.settings.get(
                "temperature", 0
            ),
            "max_tokens": max_tokens
        }

        if (
            self.settings.get("enable_thinking") is False
            and (
                self.provider == "vllm"
                or ":8000" in self.base_url
            )
        ):
            kwargs["extra_body"] = {
                "chat_template_kwargs": {
                    "enable_thinking": False
                }
            }

        response = self.client.chat.completions.create(
            **kwargs
        )

        choice = response.choices[0]
        text = (choice.message.content or "").strip()

        if choice.finish_reason != "stop":
            raise RuntimeError(
                f"Generation ended: {choice.finish_reason}"
            )

        if not text:
            raise RuntimeError("Empty model response")

        usage = (
            response.usage.model_dump()
            if response.usage is not None
            else None
        )

        return text, usage

    def complete(
        self,
        messages,
        *,
        stage="generation",
        max_tokens=256
    ) -> Completion:

        last = None
        started = time.monotonic()
        request_id = str(uuid.uuid4())

        for attempt in range(1, self.retries + 1):

            try:
                if self.provider == "ollama":
                    text, usage = self._ollama_complete(
                        messages, max_tokens
                    )
                else:
                    text, usage = self._openai_complete(
                        messages, max_tokens
                    )

                return Completion(
                    text=text,
                    usage=usage,
                    request_id=request_id,
                    latency_ms=(
                        time.monotonic() - started
                    ) * 1000
                )

            except Exception as error:
                last = error

                print(
                    f"[{stage}] Attempt "
                    f"{attempt}/{self.retries}: {error}"
                )

                if attempt < self.retries:
                    time.sleep(
                        min(2 ** (attempt - 1), 8)
                    )

        raise RuntimeError(
            f"{stage} failed after "
            f"{self.retries} attempts: {last}"
        )
