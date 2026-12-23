"""OpenAI-compatible and OpenRouter chat JSON transport."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import random
import re
import socket
import threading
import time
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .models import require

_LOG_LOCK = threading.Lock()

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class JSONClient(Protocol):
    def complete(self, operation: str, system: str, payload: dict) -> dict: ...


def is_openrouter_config(
    base_url: str | None = None,
    api_key: str | None = None,
    provider: str | None = None,
) -> bool:
    if provider and provider.strip().lower() == "openrouter":
        return True
    if base_url and "openrouter.ai" in base_url.lower():
        return True
    if api_key and api_key.startswith("sk-or-"):
        return True
    return False


def resolve_api_config(
    *,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    api_key_env: str = "RIKA_API_KEY",
    api_key: str | None = None,
    provider: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, str, dict[str, str]]:
    key = api_key or os.environ.get(api_key_env)
    openrouter = is_openrouter_config(base_url=base_url, api_key=key, provider=provider)

    if not key and openrouter:
        key = os.environ.get("OPENROUTER_API_KEY")
    elif not key and base_url == DEFAULT_OPENAI_BASE_URL and os.environ.get("OPENROUTER_API_KEY"):
        key = os.environ.get("OPENROUTER_API_KEY")
        openrouter = True

    if key and not openrouter:
        openrouter = is_openrouter_config(api_key=key)

    resolved_url = base_url.rstrip("/")
    if openrouter and resolved_url == DEFAULT_OPENAI_BASE_URL:
        resolved_url = OPENROUTER_BASE_URL

    env_hint = api_key_env
    if openrouter and api_key_env != "OPENROUTER_API_KEY":
        env_hint += " or OPENROUTER_API_KEY"

    require(
        bool(key),
        f"set {env_hint} before making real model calls",
    )
    assert key is not None

    headers: dict[str, str] = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "RIKA/0.1.0",
    }
    if openrouter:
        site_url = os.environ.get("OPENROUTER_SITE_URL")
        if site_url:
            headers["HTTP-Referer"] = site_url
        headers["X-Title"] = os.environ.get("OPENROUTER_APP_NAME", "RIKA")
    if extra_headers:
        headers.update(extra_headers)
    return resolved_url, key, headers


def extract_message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        return "".join(parts)
    return ""


def fetch_openrouter_models(
    *,
    api_key: str | None = None,
    api_key_env: str = "OPENROUTER_API_KEY",
    filter_query: str | None = None,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    key = api_key or os.environ.get(api_key_env) or os.environ.get("RIKA_API_KEY")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(OPENROUTER_BASE_URL + "/models", headers=headers)
    with urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    models = payload.get("data", [])
    if filter_query:
        needle = filter_query.lower()
        models = [
            m
            for m in models
            if needle in str(m.get("id", "")).lower() or needle in str(m.get("name", "")).lower()
        ]
    return models


def compute_rate_limit_wait(
    exc: HTTPError,
    detail: str,
    attempt: int,
) -> float:
    jitter = random.uniform(0.5, 2.5)
    retry_after = exc.headers.get("Retry-After") if exc.headers else None
    if retry_after:
        try:
            return max(2.0, min(float(retry_after) + jitter, 70.0))
        except ValueError:
            pass
    reset_raw: Any = exc.headers.get("X-RateLimit-Reset") if exc.headers else None
    if reset_raw is None and detail:
        m = re.search(r'"X-RateLimit-Reset"\s*:\s*"?(\d+)"?', detail)
        if m:
            reset_raw = m.group(1)
    if reset_raw is not None:
        try:
            reset_val = float(reset_raw)
            if reset_val > 1e12:  # epoch milliseconds
                reset_val /= 1000.0
            delta = reset_val - time.time()
            if 0.0 < delta <= 120.0:
                return max(2.0, min(delta + jitter, 70.0))
        except ValueError:
            pass
    return min(10.0 * (attempt + 1), 65.0) + jitter


class ChatJSONClient:
    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        api_key_env: str = "RIKA_API_KEY",
        timeout: float = 120,
        max_tokens: int = 8192,
        retries: int = 5,
        log_path: str | Path | None = None,
        json_mode: bool = True,
        *,
        api_key: str | None = None,
        provider: str | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        temperature: float | None = 0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.api_key = api_key
        self.provider = provider
        self.extra_headers = dict(extra_headers) if extra_headers else None
        self.extra_body = dict(extra_body) if extra_body else None
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.retries = retries
        self.log_path = Path(log_path) if log_path else None
        self.json_mode = json_mode

    @classmethod
    def for_openrouter(
        cls,
        model: str = "google/gemini-3-flash-preview",
        *,
        api_key: str | None = None,
        api_key_env: str = "OPENROUTER_API_KEY",
        **kwargs: Any,
    ) -> ChatJSONClient:
        return cls(
            model=model,
            base_url=OPENROUTER_BASE_URL,
            api_key_env=api_key_env,
            api_key=api_key,
            provider="openrouter",
            **kwargs,
        )

    def complete(self, operation, system, payload):
        resolved_url, _, headers = resolve_api_config(
            base_url=self.base_url,
            api_key_env=self.api_key_env,
            api_key=self.api_key,
            provider=self.provider,
            extra_headers=self.extra_headers,
        )
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.extra_body:
            body.update(self.extra_body)
        if "provider" not in body and "openrouter.ai" in resolved_url:
            if self.model == "openai/gpt-5.4":
                body["provider"] = {"order": ["openai/flex"], "allow_fallbacks": True}
            elif self.model == "google/gemini-3-flash-preview":
                body["provider"] = {
                    "order": ["google-ai-studio/flex", "google-vertex/global/flex"],
                    "allow_fallbacks": True,
                }
        started = time.monotonic()
        result: dict[str, Any] | None = None
        parsed: Any = None
        rate_limit_hits = 0
        max_rate_limit_retries = 8
        attempt = 0
        cur_max_tokens = int(body.get("max_tokens") or self.max_tokens)
        cur_effort: str | None = (
            body.get("reasoning", {}).get("effort")
            if isinstance(body.get("reasoning"), dict)
            else None
        )
        while attempt <= self.retries:
            req_body = dict(body)
            req_body["max_tokens"] = cur_max_tokens
            if cur_effort is not None and isinstance(req_body.get("reasoning"), dict):
                req_body["reasoning"] = {**req_body["reasoning"], "effort": cur_effort}
            if attempt > 0:
                if req_body.get("temperature") == 0:
                    req_body["temperature"] = min(0.2 * attempt, 0.7)
                req_body.pop("response_format", None)
            request = Request(
                resolved_url + "/chat/completions",
                data=json.dumps(req_body).encode("utf-8"),
                headers=headers,
            )
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    result = json.load(response)
            except HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:600]
                except Exception:
                    pass
                if exc.code == 429 and rate_limit_hits < max_rate_limit_retries:
                    time.sleep(compute_rate_limit_wait(exc, detail, rate_limit_hits))
                    rate_limit_hits += 1
                    continue
                retryable_422 = exc.code == 422 and (
                    "called a tool" in detail.lower() or "tool_choice" in detail.lower()
                )
                if (exc.code not in (408, 429, 500, 502, 503, 504) and not retryable_422) or attempt == self.retries:
                    suffix = f": {detail[:300]}" if detail else ""
                    raise RuntimeError(f"{operation}: model HTTP {exc.code}{suffix}") from None
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after:
                    try:
                        time.sleep(min(float(retry_after), 30.0))
                        attempt += 1
                        continue
                    except ValueError:
                        pass
                time.sleep(min(2 ** attempt, 16))
                attempt += 1
                continue
            except (URLError, TimeoutError, socket.timeout, OSError, http.client.HTTPException):
                if attempt == self.retries:
                    raise RuntimeError(f"{operation}: model transport failed") from None
                time.sleep(min(2 ** attempt, 16))
                attempt += 1
                continue

            choice = result["choices"][0]
            if choice.get("finish_reason") in ("length", "content_filter"):
                if attempt < self.retries:
                    if choice.get("finish_reason") == "length":
                        if cur_max_tokens < 65536:
                            cur_max_tokens = min(65536, cur_max_tokens * 2)
                        elif cur_effort == "high":
                            cur_effort = "medium"
                    time.sleep(min(2 ** attempt, 8))
                    attempt += 1
                    continue
                require(
                    False,
                    f"{operation}: incomplete model response; do not mutate state",
                )
            content = extract_message_text(choice["message"])
            if not content.strip():
                if attempt < self.retries:
                    time.sleep(min(2 ** attempt, 8))
                    attempt += 1
                    continue
                require(False, f"{operation}: missing text response")
            cleaned = content.strip()
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                if len(lines) >= 2 and lines[-1].strip().startswith("```"):
                    cleaned = "\n".join(lines[1:-1]).strip()
            parsed = None
            last_err: Exception | None = None
            repaired_cleaned = re.sub(r'\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})', r'\\\\', cleaned)
            for candidate_text in (cleaned, repaired_cleaned):
                try:
                    parsed = json.loads(candidate_text)
                    break
                except json.JSONDecodeError as exc:
                    last_err = exc
                    decoder = json.JSONDecoder()
                    for idx, ch in enumerate(candidate_text):
                        if ch in "{[":
                            try:
                                obj, _ = decoder.raw_decode(candidate_text, idx)
                                if isinstance(obj, (dict, list)):
                                    parsed = obj
                                    break
                            except json.JSONDecodeError:
                                continue
                    if parsed is not None:
                        break
            if parsed is None:
                if attempt < self.retries:
                    time.sleep(min(2 ** attempt, 8))
                    attempt += 1
                    continue
                raise last_err if last_err is not None else ValueError(f"{operation}: invalid JSON")
            if isinstance(parsed, list):
                if operation.startswith("extract_") or operation == "atomize":
                    parsed = {"items": parsed}
                elif operation == "relations":
                    parsed = {"judgments": parsed}
                elif operation == "evidence":
                    parsed = {"votes": parsed}
                elif operation == "route" and len(parsed) == 1 and isinstance(parsed[0], dict):
                    parsed = parsed[0]
            if not isinstance(parsed, dict) and attempt < self.retries:
                time.sleep(min(2 ** attempt, 8))
                attempt += 1
                continue
            require(isinstance(parsed, dict), f"{operation}: JSON object required")
            break
        assert result is not None and isinstance(parsed, dict)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            line = (
                json.dumps(
                    {
                        "operation": operation,
                        "model": self.model,
                        "seconds": time.monotonic() - started,
                        "usage": result.get("usage", {}),
                        "input": payload,
                        "output": parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            with _LOG_LOCK:
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(line)
        return parsed
