from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path

import requests

from ragas_eval import DEFAULT_API_BASE, TEST_CASES


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure RAG API response time without RAGAS judging.",
    )
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--api-base",
        default=os.getenv("RAG_API_BASE", DEFAULT_API_BASE),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("evals/results"),
    )
    args = parser.parse_args()

    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    endpoint = f"{args.api_base.rstrip('/')}/query"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    jsonl_path = args.out_dir / f"latency_{stamp}.jsonl"
    md_path = args.out_dir / f"latency_{stamp}.md"

    rows: list[dict[str, object]] = []
    for index, case in enumerate(TEST_CASES[: args.limit], start=1):
        for repeat in range(1, args.repeats + 1):
            print(
                f"[{index:02d}/{args.limit}] {case.id} "
                f"run {repeat}/{args.repeats}",
                flush=True,
            )
            started = time.perf_counter()
            error = ""
            status_code = 0
            try:
                response = requests.post(
                    endpoint,
                    json={
                        "question": case.question,
                        "filters": case.filters,
                        "top_k": case.top_k,
                    },
                    timeout=180,
                )
                status_code = response.status_code
                response.raise_for_status()
            except Exception as exc:
                error = str(exc)
            elapsed = time.perf_counter() - started
            row = {
                "case_id": case.id,
                "question": case.question,
                "repeat": repeat,
                "status_code": status_code,
                "response_seconds": round(elapsed, 4),
                "error": error,
            }
            rows.append(row)
            with jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    successful = [
        float(row["response_seconds"])
        for row in rows
        if not row["error"]
    ]
    lines = [
        "# RAG API Latency Benchmark",
        "",
        f"- Endpoint: `{endpoint}`",
        f"- Cases: {min(args.limit, len(TEST_CASES))}",
        f"- Repeats per case: {args.repeats}",
        f"- Requests: {len(rows)}",
        f"- Successful: {len(successful)}",
        f"- Failed: {len(rows) - len(successful)}",
        f"- Detailed JSONL: `{jsonl_path}`",
        "",
    ]
    if successful:
        lines.extend(
            [
                "## Response Time",
                "",
                f"- Mean: {statistics.mean(successful):.3f} s",
                f"- p50: {percentile(successful, 0.50):.3f} s",
                f"- p95: {percentile(successful, 0.95):.3f} s",
                f"- Min: {min(successful):.3f} s",
                f"- Max: {max(successful):.3f} s",
            ]
        )
    else:
        lines.extend(["## Response Time", "", "No successful requests."])

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {jsonl_path}")
    print(f"Wrote {md_path}")
    if not successful:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
