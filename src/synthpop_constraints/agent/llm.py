"""Language-model clients. The agent depends only on the small :class:`ChatClient` protocol.

* :class:`OpenAICompatibleClient`: any OpenAI-compatible endpoint. GreenPT is the default
  (EU-hosted); the same class talks to a local model through Ollama, vLLM, llama.cpp or
  LM Studio by changing ``base_url``. Configure with environment variables, see
  :meth:`LLMConfig.from_env`.
* :class:`RecordingClient` / :class:`ReplayClient`: record every request and response to a
  *cassette* (JSON), and replay it later without network access. Replay is strict: a request
  that differs from the recorded one fails, so prompt drift is detected.
* :class:`ScriptedClient`: a fake model for tests (a Python function decides the answer).

API keys are read from the environment at call time and never stored, logged or recorded.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

GREENPT_BASE_URL = "https://api.greenpt.ai/v1"
DEFAULT_MODEL = "mistral-small-3.2-24b-instruct-2506"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, as the model produced it


@dataclass
class ChatResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""

    def as_message(self) -> dict[str, Any]:
        """The assistant message to append to the conversation."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": t.id, "type": "function",
                                  "function": {"name": t.name, "arguments": t.arguments}} for t in self.tool_calls]
        return msg

    def to_dict(self) -> dict[str, Any]:
        return {"content": self.content, "finish_reason": self.finish_reason, "usage": self.usage, "model": self.model,
                "tool_calls": [{"id": t.id, "name": t.name, "arguments": t.arguments} for t in self.tool_calls]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ChatResponse:
        return cls(d.get("content"), [ToolCall(**t) for t in d.get("tool_calls", [])], d.get("finish_reason"),
                   d.get("usage", {}), d.get("model", ""))


class ChatClient(Protocol):
    """What the agent needs from a language model."""

    model: str

    def describe(self) -> dict[str, Any]:
        """Provider, endpoint host and parameters, for the audit log (never the key)."""
        ...

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             response_format: dict[str, Any] | None = None) -> ChatResponse:
        ...


@dataclass(frozen=True)
class LLMConfig:
    """Connection settings. Defaults: GreenPT's EU endpoint, temperature 0, fixed seed."""

    base_url: str = GREENPT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key_env: str = "GREENPT_API_KEY"
    temperature: float = 0.0
    seed: int | None = 2834727
    timeout: float = 120.0
    max_retries: int = 3

    @classmethod
    def from_env(cls) -> LLMConfig:
        """``RULE_AGENT_BASE_URL``, ``RULE_AGENT_MODEL``, ``RULE_AGENT_API_KEY_ENV`` (name of the
        variable that holds the key, default ``GREENPT_API_KEY``), ``RULE_AGENT_TEMPERATURE``,
        ``RULE_AGENT_SEED``. For a local model, e.g. Ollama:
        ``RULE_AGENT_BASE_URL=http://localhost:11434/v1 RULE_AGENT_MODEL=mistral-small3.2``."""
        seed = os.environ.get("RULE_AGENT_SEED", "2834727").strip().lower()
        return cls(
            base_url=os.environ.get("RULE_AGENT_BASE_URL", GREENPT_BASE_URL),
            model=os.environ.get("RULE_AGENT_MODEL", DEFAULT_MODEL),
            api_key_env=os.environ.get("RULE_AGENT_API_KEY_ENV", "GREENPT_API_KEY"),
            temperature=float(os.environ.get("RULE_AGENT_TEMPERATURE", "0")),
            seed=None if seed in ("", "none") else int(seed),
        )


class OpenAICompatibleClient:
    """A client for any OpenAI-compatible chat completions endpoint (GreenPT by default)."""

    def __init__(self, config: LLMConfig | None = None):
        from openai import OpenAI  # optional dependency: pip install "synthpop-constraints[agent]"

        self.config = config or LLMConfig.from_env()
        self.model = self.config.model
        key = os.environ.get(self.config.api_key_env)
        host = urlparse(self.config.base_url).hostname or ""
        if not key:
            if host in ("localhost", "127.0.0.1", "::1"):
                key = "local"  # local servers usually ignore the key
            else:
                raise RuntimeError(f"set the API key in the environment variable {self.config.api_key_env}")
        self._client = OpenAI(api_key=key, base_url=self.config.base_url, timeout=self.config.timeout,
                              max_retries=self.config.max_retries)

    def describe(self) -> dict[str, Any]:
        c = self.config
        return {"provider": "openai-compatible", "host": urlparse(c.base_url).hostname, "model": c.model,
                "temperature": c.temperature, "seed": c.seed}

    def chat(self, messages, tools=None, response_format=None) -> ChatResponse:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.config.temperature}
        if self.config.seed is not None:
            kwargs["seed"] = self.config.seed
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if response_format:
            kwargs["response_format"] = response_format
        r = self._client.chat.completions.create(**kwargs)
        choice = r.choices[0]
        m = choice.message
        calls = [ToolCall(t.id or f"call_{i}", t.function.name, t.function.arguments or "{}")
                 for i, t in enumerate(m.tool_calls or [])]
        usage = {}
        if r.usage is not None:
            usage = {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens}
        return ChatResponse(m.content, calls, choice.finish_reason, usage, r.model or self.model)


def request_key(model: str, messages, tools, response_format) -> str:
    """A stable hash of a request, used to match recorded responses."""
    blob = json.dumps({"model": model, "messages": messages, "tools": tools, "response_format": response_format},
                      sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class RecordingClient:
    """Wraps a client and appends every exchange to a cassette file."""

    def __init__(self, inner: ChatClient, cassette: str | Path):
        self.inner, self.model, self.path = inner, inner.model, Path(cassette)
        self.entries: list[dict[str, Any]] = (json.loads(self.path.read_text("utf-8"))["entries"]
                                              if self.path.exists() else [])

    def describe(self) -> dict[str, Any]:
        return {**self.inner.describe(), "recording": self.path.name}

    def chat(self, messages, tools=None, response_format=None) -> ChatResponse:
        t0 = time.perf_counter()
        r = self.inner.chat(messages, tools, response_format)
        self.entries.append({"key": request_key(self.model, messages, tools, response_format),
                             "seconds": round(time.perf_counter() - t0, 2), "request": {"messages": messages},
                             "response": r.to_dict()})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"model": self.model, "client": self.inner.describe(),
                                         "entries": self.entries}, indent=1, ensure_ascii=False), "utf-8")
        return r


class ReplayError(RuntimeError):
    """The request is not in the cassette (the prompt, tools or data card changed)."""


class ReplayClient:
    """Replays a cassette without network access. Strict: requests must match exactly."""

    def __init__(self, cassette: str | Path):
        data = json.loads(Path(cassette).read_text("utf-8"))
        self.model = data["model"]
        self._recorded = data.get("client", {})
        self._by_key: dict[str, list[dict[str, Any]]] = {}
        for e in data["entries"]:
            self._by_key.setdefault(e["key"], []).append(e["response"])
        self.path = Path(cassette)

    def describe(self) -> dict[str, Any]:
        return {**self._recorded, "replay": self.path.name}

    def chat(self, messages, tools=None, response_format=None) -> ChatResponse:
        key = request_key(self.model, messages, tools, response_format)
        queue = self._by_key.get(key)
        if not queue:
            raise ReplayError(f"request {key[:12]} is not in {self.path.name}; record the cassette again")
        return ChatResponse.from_dict(queue.pop(0) if len(queue) > 1 else queue[0])


class ScriptedClient:
    """A fake model for tests: ``script(messages, tools, response_format) -> ChatResponse``.

    Every request is kept in :attr:`requests`, so tests can inspect exactly what would have
    been sent to a real model."""

    def __init__(self, script: Callable[..., ChatResponse], model: str = "scripted"):
        self.script, self.model = script, model
        self.requests: list[dict[str, Any]] = []

    def describe(self) -> dict[str, Any]:
        return {"provider": "scripted", "model": self.model}

    def chat(self, messages, tools=None, response_format=None) -> ChatResponse:
        self.requests.append(json.loads(json.dumps({"messages": messages, "tools": tools,
                                                    "response_format": response_format}, default=str)))
        return self.script(messages, tools, response_format)
