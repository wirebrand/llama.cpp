#!/usr/bin/env python3
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class ChatResult:
    content: str
    reasoning_content: str
    elapsed_s: float
    usage: dict[str, Any]
    timings: dict[str, Any]
    raw: dict[str, Any]


class LlamaServerClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", model: str = "local", timeout_s: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.2,
        stream: bool = False,
    ) -> ChatResult:
        if stream:
            raise ValueError("stream=True is handled by stream_chat()")

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        raw, elapsed_s = self._post_json("/v1/chat/completions", payload)
        choice = raw["choices"][0]["message"]
        return ChatResult(
            content=choice.get("content", ""),
            reasoning_content=choice.get("reasoning_content", ""),
            elapsed_s=elapsed_s,
            usage=raw.get("usage", {}),
            timings=raw.get("timings", {}),
            raw=raw,
        )

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.4,
    ):
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        req = self._request("/v1/chat/completions", payload)
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                event = json.loads(data)
                choice = event.get("choices", [{}])[0]
                delta = choice.get("delta", {})
                yield {
                    "content": delta.get("content", ""),
                    "reasoning_content": delta.get("reasoning_content", ""),
                    "finish_reason": choice.get("finish_reason"),
                    "timings": event.get("timings", {}),
                }

    def health(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                return 200 <= resp.status < 500
        except (OSError, urllib.error.URLError):
            return False

    def _post_json(self, path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        req = self._request(path, payload)
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        elapsed_s = time.perf_counter() - start
        return json.loads(body), elapsed_s

    def _request(self, path: str, payload: dict[str, Any]) -> urllib.request.Request:
        data = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
