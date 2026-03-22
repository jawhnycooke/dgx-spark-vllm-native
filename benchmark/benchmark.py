#!/usr/bin/env python3
"""
Benchmark script for vLLM on DGX Spark.
Run from a remote machine (not on the Spark) to avoid impacting inference performance.

Measures:
  - Time to First Token (TTFT) via streaming
  - Generation throughput (tokens/sec)
  - End-to-end latency
  - Prompt throughput (prompt tokens/sec)

Usage:
  python benchmark.py                          # defaults to http://localhost:8000
  python benchmark.py --url http://host:8000   # custom endpoint
  python benchmark.py --quick                  # fast 3-prompt run
  python benchmark.py --concurrency 4          # parallel requests
"""

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field

from openai import AsyncOpenAI

PROMPTS = [
    # Short prompt — tests TTFT and raw generation speed
    {
        "name": "short_math",
        "messages": [{"role": "user", "content": "What is 17 * 23? Be brief."}],
        "max_tokens": 128,
    },
    # Medium prompt — tests typical conversational use
    {
        "name": "medium_explain",
        "messages": [
            {
                "role": "user",
                "content": "Explain the difference between TCP and UDP in networking. "
                "Cover when you'd use each one and give a real-world example for both.",
            }
        ],
        "max_tokens": 512,
    },
    # Longer generation — tests sustained throughput
    {
        "name": "long_generate",
        "messages": [
            {
                "role": "user",
                "content": "Write a detailed step-by-step guide for setting up a Python "
                "web application with FastAPI, including project structure, database "
                "integration with SQLAlchemy, authentication with JWT tokens, and "
                "deployment with Docker. Include code examples for each step.",
            }
        ],
        "max_tokens": 1024,
    },
    # Reasoning-heavy prompt — tests the reasoning parser
    {
        "name": "reasoning_logic",
        "messages": [
            {
                "role": "user",
                "content": "A farmer has 100 meters of fencing. What dimensions should "
                "a rectangular pen have to maximize the enclosed area? Show your work.",
            }
        ],
        "max_tokens": 512,
    },
    # Code generation — tests structured output
    {
        "name": "code_generation",
        "messages": [
            {
                "role": "user",
                "content": "Write a Python function that implements a binary search tree "
                "with insert, search, and delete operations. Include type hints.",
            }
        ],
        "max_tokens": 768,
    },
]


@dataclass
class BenchmarkResult:
    name: str
    ttft_ms: float  # time to first token in milliseconds
    total_time_s: float  # total wall clock time
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_tok_s: float = 0.0  # completion tokens / generation time
    prompt_tok_s: float = 0.0
    error: str | None = None


@dataclass
class ConcurrencyResult:
    concurrency: int
    results: list[BenchmarkResult] = field(default_factory=list)
    total_time_s: float = 0.0
    total_tokens: int = 0
    aggregate_tok_s: float = 0.0


async def benchmark_single(
    client: AsyncOpenAI, model: str, prompt: dict
) -> BenchmarkResult:
    messages = prompt["messages"]
    max_tokens = prompt["max_tokens"]
    name = prompt["name"]

    try:
        # Streaming request for TTFT measurement
        t_start = time.perf_counter()
        first_token_time = None
        token_count = 0

        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
            temperature=0.7,
        )

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta:
                delta = chunk.choices[0].delta
                content = getattr(delta, "reasoning", None) or getattr(
                    delta, "content", None
                )
                if content and first_token_time is None:
                    first_token_time = time.perf_counter()
                if content:
                    token_count += 1  # approximate — count chunks as tokens

        t_end = time.perf_counter()

        # Non-streaming request to get accurate token counts from usage
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            stream=False,
            temperature=0.7,
        )
        t_nonstream_end = time.perf_counter()

        prompt_tokens = resp.usage.prompt_tokens
        completion_tokens = resp.usage.completion_tokens
        total_time = t_nonstream_end - t_end + (t_end - t_start)

        ttft = (
            (first_token_time - t_start) * 1000
            if first_token_time
            else float("inf")
        )
        gen_time = t_end - (first_token_time or t_start)
        gen_tok_s = completion_tokens / gen_time if gen_time > 0 else 0
        prompt_tok_s = prompt_tokens / ttft * 1000 if ttft > 0 else 0

        return BenchmarkResult(
            name=name,
            ttft_ms=ttft,
            total_time_s=t_end - t_start,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            generation_tok_s=gen_tok_s,
            prompt_tok_s=prompt_tok_s,
        )

    except Exception as e:
        return BenchmarkResult(
            name=name,
            ttft_ms=float("inf"),
            total_time_s=0,
            error=str(e),
        )


async def run_concurrency_test(
    client: AsyncOpenAI, model: str, prompt: dict, concurrency: int
) -> ConcurrencyResult:
    t_start = time.perf_counter()
    tasks = [
        benchmark_single(client, model, prompt) for _ in range(concurrency)
    ]
    results = await asyncio.gather(*tasks)
    t_end = time.perf_counter()

    total_tokens = sum(r.completion_tokens for r in results if not r.error)
    total_time = t_end - t_start

    return ConcurrencyResult(
        concurrency=concurrency,
        results=list(results),
        total_time_s=total_time,
        total_tokens=total_tokens,
        aggregate_tok_s=total_tokens / total_time if total_time > 0 else 0,
    )


def print_results(results: list[BenchmarkResult], label: str = ""):
    if label:
        print(f"\n{'=' * 60}")
        print(f"  {label}")
        print(f"{'=' * 60}")

    print(
        f"\n{'Prompt':<20} {'TTFT(ms)':>10} {'Gen(tok/s)':>12} "
        f"{'Prompt(tok/s)':>14} {'CompTok':>8} {'Time(s)':>8}"
    )
    print("-" * 76)

    ttfts = []
    gen_rates = []

    for r in results:
        if r.error:
            print(f"{r.name:<20} ERROR: {r.error}")
            continue

        print(
            f"{r.name:<20} {r.ttft_ms:>10.1f} {r.generation_tok_s:>12.1f} "
            f"{r.prompt_tok_s:>14.1f} {r.completion_tokens:>8} "
            f"{r.total_time_s:>8.2f}"
        )
        ttfts.append(r.ttft_ms)
        gen_rates.append(r.generation_tok_s)

    if ttfts:
        print("-" * 76)
        print(
            f"{'AVERAGE':<20} {statistics.mean(ttfts):>10.1f} "
            f"{statistics.mean(gen_rates):>12.1f}"
        )
        if len(ttfts) > 1:
            print(
                f"{'MEDIAN':<20} {statistics.median(ttfts):>10.1f} "
                f"{statistics.median(gen_rates):>12.1f}"
            )
            print(
                f"{'MIN':<20} {min(ttfts):>10.1f} {min(gen_rates):>12.1f}"
            )
            print(
                f"{'MAX':<20} {max(ttfts):>10.1f} {max(gen_rates):>12.1f}"
            )


async def main():
    parser = argparse.ArgumentParser(description="Benchmark vLLM on DGX Spark")
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="vLLM API base URL",
    )
    parser.add_argument(
        "--model",
        default="nvidia/nemotron-3-super-120b-a12b",
        help="Model name",
    )
    parser.add_argument(
        "--quick", action="store_true", help="Quick run (3 prompts, no concurrency)"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=0,
        help="Also run a concurrency test with N parallel requests",
    )
    parser.add_argument(
        "--repeat", type=int, default=1, help="Repeat each prompt N times"
    )
    parser.add_argument(
        "--output", type=str, help="Save results to JSON file"
    )
    args = parser.parse_args()

    client = AsyncOpenAI(base_url=f"{args.url}/v1", api_key="not-needed")

    # Verify connectivity
    print(f"Connecting to {args.url}...")
    try:
        models = await client.models.list()
        model_id = models.data[0].id
        print(f"Connected. Model: {model_id}")
    except Exception as e:
        print(f"Failed to connect: {e}")
        return

    prompts = PROMPTS[:3] if args.quick else PROMPTS

    # Single-request benchmarks
    all_results = []
    for run in range(args.repeat):
        label = f"Single-Request Benchmark (run {run + 1}/{args.repeat})"
        results = []
        for p in prompts:
            print(f"  Running: {p['name']}...", end="", flush=True)
            r = await benchmark_single(client, args.model, p)
            results.append(r)
            if r.error:
                print(f" ERROR: {r.error}")
            else:
                print(
                    f" TTFT={r.ttft_ms:.0f}ms, {r.generation_tok_s:.1f} tok/s"
                )

        print_results(results, label)
        all_results.extend(results)

    # Concurrency test
    if args.concurrency > 0:
        print(f"\n{'=' * 60}")
        print(f"  Concurrency Test ({args.concurrency} parallel requests)")
        print(f"{'=' * 60}")

        # Use the medium prompt for concurrency testing
        test_prompt = PROMPTS[1]
        cr = await run_concurrency_test(
            client, args.model, test_prompt, args.concurrency
        )

        print(f"\n  Prompt: {test_prompt['name']}")
        print(f"  Concurrency: {cr.concurrency}")
        print(f"  Total time: {cr.total_time_s:.2f}s")
        print(f"  Total completion tokens: {cr.total_tokens}")
        print(f"  Aggregate throughput: {cr.aggregate_tok_s:.1f} tok/s")

        errors = [r for r in cr.results if r.error]
        if errors:
            print(f"  Errors: {len(errors)}")

    # Save results
    if args.output:
        output = {
            "url": args.url,
            "model": args.model,
            "results": [
                {
                    "name": r.name,
                    "ttft_ms": r.ttft_ms,
                    "total_time_s": r.total_time_s,
                    "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens,
                    "generation_tok_s": r.generation_tok_s,
                    "prompt_tok_s": r.prompt_tok_s,
                    "error": r.error,
                }
                for r in all_results
            ],
        }
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults saved to {args.output}")

    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
