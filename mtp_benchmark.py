#!/usr/bin/env python3
from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass

from mtp_client import LlamaServerClient


PROMPTS = [
    "Svara kort pa svenska: fungerar servern?",
    "Write a concise Python function that checks whether a number is prime.",
    "Sammanfatta skillnaden mellan latency och throughput med tva meningar.",
    "Give three practical tips for reducing VRAM usage in local LLM inference.",
]


@dataclass
class RunStats:
    prompt: str
    elapsed_s: float
    prompt_tokens: int
    predicted_tokens: int
    prompt_tps: float
    predicted_tps: float
    draft_tokens: int
    accepted_draft_tokens: int

    @property
    def acceptance_rate(self) -> float:
        if self.draft_tokens == 0:
            return 0.0
        return self.accepted_draft_tokens / self.draft_tokens


def run_once(client: LlamaServerClient, prompt: str, max_tokens: int, temperature: float) -> RunStats:
    result = client.chat(
        [{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    timings = result.timings
    usage = result.usage
    return RunStats(
        prompt=prompt,
        elapsed_s=result.elapsed_s,
        prompt_tokens=int(usage.get("prompt_tokens", timings.get("prompt_n", 0)) or 0),
        predicted_tokens=int(usage.get("completion_tokens", timings.get("predicted_n", 0)) or 0),
        prompt_tps=float(timings.get("prompt_per_second", 0.0) or 0.0),
        predicted_tps=float(timings.get("predicted_per_second", 0.0) or 0.0),
        draft_tokens=int(timings.get("draft_n", 0) or 0),
        accepted_draft_tokens=int(timings.get("draft_n_accepted", 0) or 0),
    )


def summarize(stats: list[RunStats]) -> None:
    predicted_tps = [s.predicted_tps for s in stats if s.predicted_tps > 0]
    acceptance = [s.acceptance_rate for s in stats if s.draft_tokens > 0]
    total_predicted = sum(s.predicted_tokens for s in stats)
    total_draft = sum(s.draft_tokens for s in stats)
    total_accepted = sum(s.accepted_draft_tokens for s in stats)

    print("\nSummary")
    print("-------")
    print(f"runs:                   {len(stats)}")
    print(f"completion tokens:      {total_predicted}")
    print(f"avg completion tok/s:   {statistics.mean(predicted_tps):.2f}" if predicted_tps else "avg completion tok/s:   n/a")
    print(f"median completion tok/s:{statistics.median(predicted_tps):.2f}" if predicted_tps else "median completion tok/s:n/a")
    print(f"draft tokens:           {total_draft}")
    print(f"accepted draft tokens:  {total_accepted}")
    print(f"avg draft acceptance:   {statistics.mean(acceptance) * 100:.1f}%" if acceptance else "avg draft acceptance:   n/a")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark llama-server MTP performance via the OpenAI-compatible API.")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL")
    parser.add_argument("--model", default="local", help="model name sent to the API")
    parser.add_argument("--max-tokens", type=int, default=96, help="completion tokens per prompt")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--repeat", type=int, default=1, help="number of passes over the prompt set")
    parser.add_argument("--warmup", action="store_true", help="run one short warmup request first")
    args = parser.parse_args()

    client = LlamaServerClient(args.url, args.model)
    if not client.health():
        print(f"Server is not reachable at {args.url}")
        return 2

    if args.warmup:
        print("Warmup...")
        run_once(client, "Svara med ett ord: redo", 8, 0.0)

    stats: list[RunStats] = []
    for pass_idx in range(args.repeat):
        for prompt in PROMPTS:
            stat = run_once(client, prompt, args.max_tokens, args.temperature)
            stats.append(stat)
            print(
                f"run {len(stats):02d} pass={pass_idx + 1} "
                f"pred={stat.predicted_tokens:3d} "
                f"tok/s={stat.predicted_tps:7.2f} "
                f"draft={stat.draft_tokens:3d} "
                f"accepted={stat.accepted_draft_tokens:3d} "
                f"accept={stat.acceptance_rate * 100:5.1f}% "
                f"elapsed={stat.elapsed_s:6.2f}s"
            )

    summarize(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
