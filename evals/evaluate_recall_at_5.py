from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_SET = PROJECT_ROOT / "evals" / "data" / "logistics_100.jsonl"
DEFAULT_OUT_DIR = PROJECT_ROOT / "evals" / "results" / "recall_at_5"


def normalize(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", text or "")


def context_matches(
    source_text: str,
    expected_context: str,
) -> bool:
    source = normalize(source_text)
    expected = normalize(expected_context)
    candidates = {expected}

    for separator in ("：", ":"):
        if separator in expected_context:
            candidates.add(normalize(expected_context.split(separator, 1)[1]))

    return bool(source) and any(
        candidate
        and (
            source == candidate
            or candidate in source
            or source in candidate
        )
        for candidate in candidates
    )


def load_cases(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def intent_group(case: dict[str, Any]) -> int:
    return (int(case["id"].split("-")[-1]) - 1) // 5


def query_api(
    case: dict[str, Any],
    api_base: str,
    k: int,
) -> dict[str, Any]:
    response = requests.post(
        f"{api_base.rstrip('/')}/query",
        json={
            "question": case["question"],
            "filters": case.get("filters") or {},
            "top_k": k,
        },
        timeout=240,
    )
    response.raise_for_status()
    return response.json()


def direct_retrieve(
    case: dict[str, Any],
    retriever: Any,
    session: Any,
    k: int,
) -> dict[str, Any]:
    from boeing_rag.schemas import QueryFilters

    results = retriever.retrieve(
        session=session,
        question=case["question"],
        filters=QueryFilters(**(case.get("filters") or {})),
        top_k=k,
    )
    sources = [
        {
            "chunk_id": result.chunk.id,
            "text": (
                (result.chunk.metadata_json or {}).get("parent_text")
                or result.chunk.raw_text
                or result.chunk.text
            ),
            "page_start": result.chunk.page_start,
            "section_path": result.chunk.section_path,
        }
        for result in results
    ]
    return {"sources": sources}


async def evaluate_case(
    case: dict[str, Any],
    api_base: str,
    k: int,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    async with semaphore:
        started = time.perf_counter()
        try:
            response = await asyncio.to_thread(
                query_api,
                case,
                api_base,
                k,
            )
        except Exception as exc:
            return {
                "case": case,
                "error": str(exc)[:500],
                "retrieved_count": 0,
                "chunk_hit": False,
                "page_hit": False,
                "section_hit": False,
                "reciprocal_rank": 0.0,
                "latency_seconds": round(
                    time.perf_counter() - started,
                    4,
                ),
            }

        sources = response.get("sources") or response.get("contexts") or []
        chunk_rank = None
        for rank, source in enumerate(sources, start=1):
            source_text = (
                str(source.get("text") or source.get("content") or "")
            )
            if context_matches(
                source_text,
                case["reference_context"],
            ):
                chunk_rank = rank
                break

        source_pages = {
            source.get("page_start")
            for source in sources
            if source.get("page_start") is not None
        }
        source_sections = {
            section
            for source in sources
            for section in (source.get("section_path") or [])
        }
        return {
            "case": case,
            "retrieved_count": len(sources),
            "retrieved_chunk_ids": [
                source.get("chunk_id") for source in sources
            ],
            "retrieved_pages": sorted(source_pages),
            "retrieved_sections": sorted(source_sections),
            "chunk_hit": chunk_rank is not None,
            "chunk_rank": chunk_rank,
            "page_hit": case["expected_page"] in source_pages,
            "section_hit": (
                case["expected_section"] in source_sections
            ),
            "reciprocal_rank": (
                1.0 / chunk_rank if chunk_rank is not None else 0.0
            ),
            "latency_seconds": round(
                time.perf_counter() - started,
                4,
            ),
        }


def rate(rows: list[dict[str, Any]], key: str) -> float:
    return (
        sum(bool(row.get(key)) for row in rows) / len(rows)
        if rows
        else 0.0
    )


def write_report(
    path: Path,
    rows: list[dict[str, Any]],
    jsonl_path: Path,
    k: int,
) -> None:
    rows = sorted(rows, key=lambda row: row["case"]["id"])
    unique_rows = [
        row
        for row in rows
        if (int(row["case"]["id"].split("-")[-1]) - 1) % 5 == 0
    ]
    latencies = [
        float(row["latency_seconds"])
        for row in rows
        if row.get("latency_seconds") is not None
    ]

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[row["case"]["category"]].append(row)

    failures = [row for row in rows if not row.get("chunk_hit")]
    lines = [
        f"# Retrieval Recall@{k}",
        "",
        f"- Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Cases: {len(rows)}",
        f"- Unique intents: {len(unique_rows)}",
        f"- Detailed JSONL: `{jsonl_path}`",
        "",
        f"## Overall Recall@{k}",
        "",
        f"- Chunk Recall@{k}: {rate(rows, 'chunk_hit'):.3f}",
        f"- Page Recall@{k}: {rate(rows, 'page_hit'):.3f}",
        f"- Section Recall@{k}: {rate(rows, 'section_hit'):.3f}",
        f"- MRR@{k}: "
        f"{statistics.mean(float(row['reciprocal_rank']) for row in rows):.3f}",
        "",
        f"## Unique-intent Recall@{k}",
        "",
        f"- Chunk Recall@{k}: {rate(unique_rows, 'chunk_hit'):.3f}",
        f"- Page Recall@{k}: {rate(unique_rows, 'page_hit'):.3f}",
        f"- Section Recall@{k}: {rate(unique_rows, 'section_hit'):.3f}",
        "",
        "## By Category",
        "",
        "| Category | Cases | Chunk Recall@5 | Section Recall@5 |",
        "|---|---:|---:|---:|",
    ]
    for category, category_rows in sorted(by_category.items()):
        lines.append(
            f"| {category} | {len(category_rows)} | "
            f"{rate(category_rows, 'chunk_hit'):.3f} | "
            f"{rate(category_rows, 'section_hit'):.3f} |"
        )

    lines.extend(
        [
            "",
            f"## Misses ({len(failures)})",
            "",
        ]
    )
    for row in failures:
        case = row["case"]
        lines.append(f"### {case['id']} - {case['question']}")
        lines.append(
            f"- Expected: p. {case['expected_page']}, "
            f"{case['expected_section']}"
        )
        lines.append(
            f"- Retrieved pages: {row.get('retrieved_pages', [])}"
        )
        lines.append(
            f"- Retrieved sections: {row.get('retrieved_sections', [])}"
        )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run(args: argparse.Namespace) -> None:
    cases = load_cases(args.test_set)[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    jsonl_path = args.out_dir / f"recall_at_{args.k}_{stamp}.jsonl"
    md_path = args.out_dir / f"recall_at_{args.k}_{stamp}.md"

    semaphore = asyncio.Semaphore(args.concurrency)
    tasks = (
        []
        if args.direct
        else [
            evaluate_case(
                case=case,
                api_base=args.api_base,
                k=args.k,
                semaphore=semaphore,
            )
            for case in cases
        ]
    )

    rows: list[dict[str, Any]] = []
    if args.direct:
        from boeing_rag.db import SessionLocal
        from boeing_rag.services import retriever

        session = SessionLocal()
        try:
            for completed, case in enumerate(cases, start=1):
                started = time.perf_counter()
                response = direct_retrieve(
                    case,
                    retriever(),
                    session,
                    args.k,
                )
                sources = response["sources"]
                chunk_rank = None
                for rank, source in enumerate(sources, start=1):
                    if context_matches(
                        str(source.get("text") or ""),
                        case["reference_context"],
                    ):
                        chunk_rank = rank
                        break
                source_pages = {
                    source.get("page_start")
                    for source in sources
                    if source.get("page_start") is not None
                }
                source_sections = {
                    section
                    for source in sources
                    for section in (source.get("section_path") or [])
                }
                row = {
                    "case": case,
                    "retrieved_count": len(sources),
                    "retrieved_chunk_ids": [
                        source.get("chunk_id") for source in sources
                    ],
                    "retrieved_pages": sorted(source_pages),
                    "retrieved_sections": sorted(source_sections),
                    "chunk_hit": chunk_rank is not None,
                    "chunk_rank": chunk_rank,
                    "page_hit": case["expected_page"] in source_pages,
                    "section_hit": (
                        case["expected_section"] in source_sections
                    ),
                    "reciprocal_rank": (
                        1.0 / chunk_rank
                        if chunk_rank is not None
                        else 0.0
                    ),
                    "latency_seconds": round(
                        time.perf_counter() - started,
                        4,
                    ),
                }
                rows.append(row)
                with jsonl_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(row, ensure_ascii=False) + "\n"
                    )
                print(
                    f"[{completed:03d}/{len(cases)}] "
                    f"{case['id']} chunk_hit={row['chunk_hit']} "
                    f"chunk_rank={row['chunk_rank']}",
                    flush=True,
                )
        finally:
            session.close()
    else:
        completed = 0
        for future in asyncio.as_completed(tasks):
            row = await future
            rows.append(row)
            with jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            completed += 1
            print(
                f"[{completed:03d}/{len(cases)}] "
                f"{row['case']['id']} "
                f"chunk_hit={row.get('chunk_hit')} "
                f"chunk_rank={row.get('chunk_rank')}",
                flush=True,
            )

    write_report(md_path, rows, jsonl_path, args.k)
    print(f"Wrote {jsonl_path}")
    print(f"Wrote {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-set",
        type=Path,
        default=DEFAULT_TEST_SET,
    )
    parser.add_argument(
        "--api-base",
        default="http://127.0.0.1:8001",
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Call Retriever directly instead of generating an answer through /query",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
    )
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
