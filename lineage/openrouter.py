"""Run the LLM judge through OpenRouter instead of the Anthropic API.

OpenRouter speaks the OpenAI chat format. ``OpenRouterClient`` wraps it in the
small part of the Anthropic SDK interface the judges use
(``client.messages.create`` returning ``content``, ``usage`` and ``stop_reason``),
so ``LLMJudge(model=..., client=OpenRouterClient())`` works unchanged and every
call is still checked against the spending caps and logged under the
Anthropic model name, whose price is in ``data/prices.json``.

Needs only the standard library and ``$OPENROUTER_API_KEY``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from types import SimpleNamespace
from typing import Callable, Optional

URL = "https://openrouter.ai/api/v1/chat/completions"
STOP = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}


def slug(model: str) -> str:
    """claude-haiku-5-5 -> anthropic/claude-haiku-5.5 (OpenRouter's id)."""
    if "/" in model:
        return model
    head, _, tail = model.rpartition("-")
    if head and tail.isdigit() and head[-1].isdigit():  # a two-part version: 5-5 -> 5.5
        model = f"{head}.{tail}"
    return f"anthropic/{model}"


def _post(url: str, body: bytes, headers: dict, timeout: float = 120) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class OpenRouterClient:
    def __init__(self, api_key: Optional[str] = None, post: Callable = _post,
                 sleep: Callable[[float], None] = time.sleep, retries: int = 3):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("set OPENROUTER_API_KEY to use OpenRouter")
        self.post, self.sleep, self.retries = post, sleep, retries
        self.messages = SimpleNamespace(create=self.create)

    def create(self, model: str, max_tokens: int, messages: list, **_ignored):
        body = json.dumps({"model": slug(model), "max_tokens": max_tokens, "messages": messages}).encode()
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        for attempt in range(self.retries + 1):
            status, raw = self.post(URL, body, headers)
            if status in (429, 500, 502, 503, 504) and attempt < self.retries:
                self.sleep(2 ** attempt * 2)
                continue
            break
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
        if status != 200 or "error" in data:
            msg = (data.get("error") or {}).get("message") if isinstance(data.get("error"), dict) else raw[:200]
            raise RuntimeError(f"OpenRouter returned {status}: {msg}")
        choice = data["choices"][0]
        u = data.get("usage") or {}
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=choice["message"].get("content") or "")],
            usage=SimpleNamespace(input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0)),
            stop_reason=STOP.get(choice.get("finish_reason"), "end_turn"),
        )
