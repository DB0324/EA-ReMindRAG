from __future__ import annotations

import json
from pathlib import Path
from .base import AgentBase
from repro.adapter import OpenAIAdapter


class OllamaAgent(AgentBase):

    def __init__(
        self,
        model_name="remindrag-qwen14b:latest",
        base_url="http://127.0.0.1:11434/v1",
        max_tokens=2048,
        log_path=None
    ):
        self.llm_model_name = model_name
        self.max_tokens = max_tokens

        self.adapter = OpenAIAdapter({
            "provider": "ollama",
            "base_url": base_url,
            "name": model_name,
            "temperature": 0,
            "enable_thinking": False,
            "num_ctx": 8192,
            "seed": 123
        })

        self.log_path = Path(log_path) if log_path else None
        self.reset_statistics()

    def reset_statistics(self):
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.latency_ms = 0.0

    def generate_response(self, system_prompt, chat_history):

        messages = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        messages.extend(chat_history)

        result = self.adapter.complete(
            messages,
            stage="official_remindrag",
            max_tokens=self.max_tokens
        )

        usage = result.usage or {}

        self.calls += 1
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.total_tokens += usage.get("total_tokens", 0)
        self.latency_ms += result.latency_ms

        if self.log_path:
            self.log_path.parent.mkdir(
                parents=True, exist_ok=True
            )

            with self.log_path.open("a") as f:
                f.write(json.dumps({
                    "request_id": result.request_id,
                    "call": self.calls,
                    "usage": usage,
                    "latency_ms": result.latency_ms
                }) + "\n")

        return result.text

    def statistics(self):
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms
        }
