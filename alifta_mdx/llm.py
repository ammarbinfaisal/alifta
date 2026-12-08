"""Thin wrapper over the OpenAI-compatible Hyde endpoint."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

from .config import API_KEY_ENV, BASE_URL, ROOT

load_dotenv(ROOT / ".env")


def make_client() -> OpenAI:
    key = os.environ.get(API_KEY_ENV)
    if not key:
        sys.exit(f"Missing {API_KEY_ENV} (put it in .env).")
    return OpenAI(base_url=BASE_URL, api_key=key, timeout=900, max_retries=4)


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    seconds: float = 0.0

    def add(self, other: "Usage") -> None:
        for k in vars(self):
            setattr(self, k, getattr(self, k) + getattr(other, k))


@dataclass
class Reply:
    text: str
    finish_reason: Optional[str]
    usage: Usage = field(default_factory=Usage)
    error: Optional[str] = None


def chat(client: OpenAI, model: str, messages: list[dict], *, max_tokens: int,
         reasoning_effort: Optional[str] = None, attempts: int = 3) -> Reply:
    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    last_err = ""
    for attempt in range(attempts):
        t0 = time.time()
        try:
            resp = client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens,
                                                  temperature=0, **extra)
        except Exception as e:  # SDK already retried transient errors
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(10 * (attempt + 1))
            continue
        u = Usage(calls=1, seconds=time.time() - t0)
        if resp.usage:
            u.prompt_tokens = resp.usage.prompt_tokens or 0
            u.completion_tokens = resp.usage.completion_tokens or 0
            details = getattr(resp.usage, "completion_tokens_details", None)
            u.reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0
        choice = resp.choices[0]
        return Reply(choice.message.content or "", choice.finish_reason, u)
    return Reply("", None, error=last_err)
