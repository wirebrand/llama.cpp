#!/usr/bin/env python3
from __future__ import annotations

import argparse

from mtp_client import LlamaServerClient


def compact_thinking(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ")


def redraw_status_line(label: str, text: str, width: int = 160) -> None:
    compact = compact_thinking(text).strip()
    if len(compact) > width:
        compact = "..." + compact[-(width - 3):]
    print(f"\r\033[2K{label}> {compact}", end="", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Simple terminal chat client for llama-server.")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL")
    parser.add_argument("--model", default="local", help="model name sent to the API")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--no-stream", action="store_true", help="wait for full responses instead of streaming")
    parser.add_argument("--hide-thinking", action="store_true", help="hide reasoning_content chunks from thinking models")
    args = parser.parse_args()

    client = LlamaServerClient(args.url, args.model)
    if not client.health():
        print(f"Server is not reachable at {args.url}")
        return 2

    messages = [
        {
            "role": "system",
            "content": "You are a concise local assistant. Answer in the user's language unless asked otherwise.",
        }
    ]

    print("Connected. Type /exit to quit, /reset to clear history.")
    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not user_text:
            continue
        if user_text == "/exit":
            return 0
        if user_text == "/reset":
            messages = messages[:1]
            print("History cleared.")
            continue

        messages.append({"role": "user", "content": user_text})

        if args.no_stream:
            print("Assistant> ", end="", flush=True)
            result = client.chat(messages, max_tokens=args.max_tokens, temperature=args.temperature)
            content = result.content or result.reasoning_content
            print(content)
            messages.append({"role": "assistant", "content": content})
            continue

        assistant_parts: list[str] = []
        reasoning_parts: list[str] = []
        content_seen = False
        finish_reason = None
        for event in client.stream_chat(messages, max_tokens=args.max_tokens, temperature=args.temperature):
            content = event["content"]
            reasoning = event["reasoning_content"]
            finish_reason = event["finish_reason"] or finish_reason
            if reasoning and not content and not args.hide_thinking:
                reasoning_parts.append(reasoning)
                redraw_status_line("Thinking", "".join(reasoning_parts))
                continue
            if reasoning:
                reasoning_parts.append(reasoning)
            if content and not content_seen:
                print("\r\033[2KAssistant> ", end="", flush=True)
                content_seen = True
            if content:
                print(content, end="", flush=True)
                assistant_parts.append(content)
        print()
        final_text = "".join(assistant_parts)
        if not final_text and reasoning_parts:
            print(f"[No final answer before --max-tokens={args.max_tokens}; rerun with a larger value if needed.]")
        elif finish_reason == "length":
            print(f"[Stopped at --max-tokens={args.max_tokens}; rerun with a larger value to continue longer outputs.]")
        messages.append({"role": "assistant", "content": final_text})


if __name__ == "__main__":
    raise SystemExit(main())
