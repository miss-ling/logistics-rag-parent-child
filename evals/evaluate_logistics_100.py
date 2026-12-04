from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import statistics
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

import requests
import numpy as np
from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    ContextPrecisionWithReference,
    ContextRecall,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_SET = PROJECT_ROOT / "evals" / "data" / "logistics_100.jsonl"
DEFAULT_OUT_DIR = PROJECT_ROOT / "evals" / "results"
DEFAULT_API_BASE = "http://127.0.0.1:8001"
METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


def load_cases(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def safe_error(exc: Exception) -> str:
    message = " ".join(str(exc).split())
    if "<html" in message.lower():
        return "model endpoint returned HTML instead of JSON"
    return message[:500]


def clean_metric_answer(answer: str, question: str) -> str:
    body = answer.split("References:", 1)[0]
    body = re.sub(r"\[\d+\]", "", body)
    normalized_question = re.sub(
        r"^(请问|我想咨询一下|麻烦帮我看一下|遇到这种情况时|根据物流规则)[，,]?",
        "",
        re.sub(r"\s+", "", question),
    )
    sentences = [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[。！？!?；;])\s*|\n+",
            body,
        )
        if sentence.strip()
    ]
    kept: list[str] = []
    for sentence in sentences:
        normalized_sentence = re.sub(r"\s+", "", sentence)
        if normalized_sentence == normalized_question:
            continue
        if (
            len(normalized_sentence) > 8
            and normalized_sentence in normalized_question
        ):
            continue
        kept.append(sentence)
    return "".join(kept[:4])[:800]


class RobustFaithfulness:
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
    ) -> None:
        self.client = client
        self.model = model

    @staticmethod
    def _claims(answer: str) -> list[str]:
        cleaned = re.sub(r"\[\d+\]", "", answer)
        cleaned = cleaned.split("References:", 1)[0]
        claims = re.split(
            r"(?<=[。！？!?；;])\s*|\n+",
            cleaned,
        )
        return [
            claim.strip()
            for claim in claims
            if len(claim.strip()) >= 4
        ]

    async def _is_supported(
        self,
        claim: str,
        contexts: str,
    ) -> bool:
        prompt = (
            "判断下面的陈述是否能由证据直接支持。\n"
            '只输出JSON：{"supported": true或false, '
            '"reason":"简短理由"}\n'
            f"证据：{contexts[:5000]}\n"
            f"陈述：{claim}"
        )
        for _ in range(2):
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=128,
            )
            text = response.choices[0].message.content or ""
            match = re.search(r"\{.*?\}", text, flags=re.S)
            if match:
                try:
                    payload = json.loads(match.group(0))
                    return bool(payload.get("supported"))
                except json.JSONDecodeError:
                    pass
            lowered = text.lower()
            if '"supported"' in lowered and "true" in lowered:
                return True
            if '"supported"' in lowered and "false" in lowered:
                return False
        return False

    async def ascore(
        self,
        *,
        user_input: str,
        response: str,
        retrieved_contexts: list[str],
    ) -> SimpleNamespace:
        del user_input
        claims = self._claims(response)
        if not claims:
            return SimpleNamespace(value=0.0)
        context_text = "\n\n".join(retrieved_contexts)
        supported = 0
        for claim in claims:
            if await self._is_supported(claim, context_text):
                supported += 1
        return SimpleNamespace(value=supported / len(claims))


class RobustAnswerRelevancy:
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        embeddings: Any,
        fallback_model: str = "qwen2:1.5b",
    ) -> None:
        self.client = client
        self.model = model
        self.embeddings = embeddings
        self.fallback_model = fallback_model

    @staticmethod
    def _is_noncommittal(response: str) -> bool:
        compact = re.sub(r"\s+", "", response)
        if len(compact) < 10:
            return True
        evasive_markers = (
            "不知道",
            "无法判断",
            "无法回答",
            "信息不足",
            "不清楚",
        )
        return any(marker in compact for marker in evasive_markers)

    async def _generate_question(
        self,
        model: str,
        response: str,
    ) -> str:
        prompt = (
            "根据回答生成一个能由该回答直接回答的自然问题。"
            "保留回答中的核心业务对象、条件和数字。"
            "只输出JSON：{\"question\":\"...\"}\n"
            f"回答：{response}"
        )
        for _ in range(2):
            completion = await self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=120,
            )
            text = completion.choices[0].message.content or ""
            match = re.search(r"\{.*?\}", text, flags=re.S)
            if match:
                try:
                    payload = json.loads(match.group(0))
                    question = str(payload.get("question") or "").strip()
                    if question:
                        return question
                except json.JSONDecodeError:
                    pass
            question_match = re.search(
                r"([^\n。！？?]{4,100}[？?])",
                text,
            )
            if question_match:
                return question_match.group(1).strip()
        return ""

    async def ascore(
        self,
        *,
        user_input: str,
        response: str,
    ) -> SimpleNamespace:
        generated_question = await self._generate_question(
            self.model,
            response,
        )
        if not generated_question:
            generated_question = await self._generate_question(
                self.fallback_model,
                response,
            )

        if not generated_question:
            raise ValueError("judge failed to generate a reverse question")

        question_vector = np.asarray(
            await self.embeddings.aembed_text(user_input),
            dtype=float,
        )
        generated_vector = np.asarray(
            await self.embeddings.aembed_text(generated_question),
            dtype=float,
        )
        denominator = np.linalg.norm(question_vector) * np.linalg.norm(
            generated_vector
        )
        similarity = (
            float(np.dot(question_vector, generated_vector) / denominator)
            if denominator
            else 0.0
        )
        return SimpleNamespace(
            value=(
                0.0
                if self._is_noncommittal(response)
                else similarity
            )
        )


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def query_rag(
    case: dict[str, Any],
    api_base: str,
    top_k: int,
) -> dict[str, Any]:
    response = requests.post(
        f"{api_base.rstrip('/')}/query",
        json={
            "question": case["question"],
            "filters": case.get("filters") or {},
            "top_k": top_k,
        },
        timeout=240,
    )
    response.raise_for_status()
    return response.json()


def extract_contexts(response: dict[str, Any]) -> list[str]:
    sources = response.get("sources") or response.get("contexts") or []
    contexts = []
    for source in sources:
        text = source.get("text") or source.get("content") or ""
        if str(text).strip():
            contexts.append(str(text))
    return contexts


def intent_group(case: dict[str, Any]) -> int:
    number = int(case["id"].split("-")[-1])
    return (number - 1) // 5


async def query_only_case(
    case: dict[str, Any],
    semaphore: asyncio.Semaphore,
    api_base: str,
    top_k: int,
) -> dict[str, Any]:
    async with semaphore:
        started = time.perf_counter()
        try:
            response = await asyncio.to_thread(
                query_rag,
                case,
                api_base,
                top_k,
            )
        except Exception as exc:
            return {
                "case": case,
                "error": safe_error(exc),
                "scores": {name: None for name in METRIC_NAMES},
                "metric_errors": {},
                "api_response_seconds": round(
                    time.perf_counter() - started,
                    4,
                ),
            }

        sources = response.get("sources") or response.get("contexts") or []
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
            "answer_preview": str(response.get("answer") or "")[:500],
            "source_count": len(extract_contexts(response)),
            "source_pages": sorted(source_pages),
            "source_sections": sorted(source_sections),
            "expected_page_hit": case["expected_page"] in source_pages,
            "expected_section_hit": (
                case["expected_section"] in source_sections
            ),
            "scores": {name: None for name in METRIC_NAMES},
            "metric_errors": {},
            "api_response_seconds": round(
                time.perf_counter() - started,
                4,
            ),
            "evaluation_seconds": 0.0,
        }


async def score_with_retry(
    scorer: Any,
    kwargs: dict[str, Any],
    attempts: int = 2,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return await scorer.ascore(**kwargs)
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(0.5)
    if last_error is not None:
        raise last_error
    raise RuntimeError("metric evaluation failed without an exception")


async def evaluate_case(
    case: dict[str, Any],
    metrics: dict[str, Any],
    semaphore: asyncio.Semaphore,
    api_base: str,
    top_k: int,
) -> dict[str, Any]:
    async with semaphore:
        started = time.perf_counter()
        api_started = time.perf_counter()
        try:
            response = await asyncio.to_thread(
                query_rag,
                case,
                api_base,
                top_k,
            )
        except Exception as exc:
            return {
                "case": case,
                "error": safe_error(exc),
                "scores": {name: None for name in METRIC_NAMES},
                "metric_errors": {},
                "api_response_seconds": round(
                    time.perf_counter() - api_started,
                    4,
                ),
                "evaluation_seconds": 0.0,
            }
        api_seconds = time.perf_counter() - api_started

        answer = str(response.get("answer") or "")
        contexts = extract_contexts(response)
        if not answer.strip() or not contexts:
            return {
                "case": case,
                "answer_preview": answer[:500],
                "error": "empty answer or retrieved contexts",
                "source_count": len(contexts),
                "scores": {name: None for name in METRIC_NAMES},
                "metric_errors": {},
                "api_response_seconds": round(api_seconds, 4),
                "evaluation_seconds": 0.0,
            }

        evaluation_started = time.perf_counter()
        metric_answer = (
            clean_metric_answer(answer, case["question"])
            or answer
        )
        metric_calls: dict[str, tuple[Any, dict[str, Any]]] = {}
        if "faithfulness" in metrics:
            metric_calls["faithfulness"] = (
                metrics["faithfulness"],
                {
                    "user_input": case["question"],
                    "response": metric_answer,
                    "retrieved_contexts": contexts,
                },
            )
        if "answer_relevancy" in metrics:
            metric_calls["answer_relevancy"] = (
                metrics["answer_relevancy"],
                {
                    "user_input": case["question"],
                    "response": metric_answer,
                },
            )
        if "context_precision" in metrics:
            metric_calls["context_precision"] = (
                metrics["context_precision"],
                {
                    "user_input": case["question"],
                    "reference": case["ground_truth"],
                    "retrieved_contexts": contexts,
                },
            )
        if "context_recall" in metrics:
            metric_calls["context_recall"] = (
                metrics["context_recall"],
                {
                    "user_input": case["question"],
                    "retrieved_contexts": contexts,
                    "reference": case["ground_truth"],
                },
            )
        results = await asyncio.gather(
            *[
                score_with_retry(scorer, kwargs)
                for scorer, kwargs in metric_calls.values()
            ],
            return_exceptions=True,
        )

        scores: dict[str, float | None] = {}
        metric_errors: dict[str, str] = {}
        for name, result in zip(metric_calls, results, strict=True):
            if isinstance(result, Exception):
                scores[name] = None
                metric_errors[name] = safe_error(result)
                continue
            value = float(result.value)
            if math.isnan(value):
                scores[name] = None
                metric_errors[name] = "metric returned NaN"
            else:
                scores[name] = value

        source_pages = {
            source.get("page_start")
            for source in (
                response.get("sources")
                or response.get("contexts")
                or []
            )
            if source.get("page_start") is not None
        }
        source_sections = {
            section
            for source in (
                response.get("sources")
                or response.get("contexts")
                or []
            )
            for section in (source.get("section_path") or [])
        }
        return {
            "case": case,
            "answer_preview": answer[:500],
            "source_count": len(contexts),
            "source_pages": sorted(source_pages),
            "source_sections": sorted(source_sections),
            "expected_page_hit": case["expected_page"] in source_pages,
            "expected_section_hit": (
                case["expected_section"] in source_sections
            ),
            "scores": scores,
            "metric_errors": metric_errors,
            "api_response_seconds": round(api_seconds, 4),
            "evaluation_seconds": round(
                time.perf_counter() - evaluation_started,
                4,
            ),
            "elapsed_seconds": round(
                time.perf_counter() - started,
                4,
            ),
        }


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(row, ensure_ascii=False)
            + "\n"
        )


def write_summary(
    path: Path,
    rows: list[dict[str, Any]],
    jsonl_path: Path,
    model_name: str,
    scoring_mode: str,
) -> None:
    rows = sorted(rows, key=lambda row: row["case"]["id"])
    metric_values = {
        name: [
            float(row["scores"][name])
            for row in rows
            if row.get("scores", {}).get(name) is not None
        ]
        for name in METRIC_NAMES
    }
    latencies = [
        float(row["api_response_seconds"])
        for row in rows
        if row.get("api_response_seconds") is not None
    ]

    lines = [
        "# Local Logistics RAGAS Evaluation",
        "",
        f"- Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Test set: `{DEFAULT_TEST_SET}`",
        f"- Cases: {len(rows)}",
        f"- Scoring mode: {scoring_mode}",
        f"- Judge model: `{model_name}`",
        f"- Judge embedding: `nomic-embed-text`",
        f"- Detailed JSONL: `{jsonl_path}`",
        "",
        "## RAGAS Metrics",
        "",
        "| Metric | Mean | Min | Max | Valid |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in METRIC_NAMES:
        values = metric_values[name]
        if values:
            lines.append(
                f"| {name} | {statistics.mean(values):.3f} | "
                f"{min(values):.3f} | {max(values):.3f} | "
                f"{len(values)}/{len(rows)} |"
            )
        else:
            lines.append(
                f"| {name} | N/A | N/A | N/A | 0/{len(rows)} |"
            )

    if latencies:
        lines.extend(
            [
                "",
                "## API Response Time",
                "",
                f"- Mean: {statistics.mean(latencies):.3f} s",
                f"- p50: {percentile(latencies, 0.50):.3f} s",
                f"- p95: {percentile(latencies, 0.95):.3f} s",
            ]
        )

    page_hits = [
        row for row in rows if row.get("expected_page_hit")
    ]
    section_hits = [
        row for row in rows if row.get("expected_section_hit")
    ]
    lines.extend(
        [
            "",
            "## Retrieval Locator Checks",
            "",
            f"- Expected page hit: {len(page_hits)}/{len(rows)}",
            f"- Expected section hit: {len(section_hits)}/{len(rows)}",
        ]
    )

    weak_rows = [
        row
        for row in rows
        if row.get("error")
        or row.get("metric_errors")
        or any(
            value is not None and value < 0.65
            for value in row.get("scores", {}).values()
        )
    ]
    lines.extend(
        [
            "",
            f"## Weak or Failed Cases ({len(weak_rows)})",
            "",
        ]
    )
    for row in weak_rows[:50]:
        case = row["case"]
        lines.append(
            f"### {case['id']} - {case['question']}"
        )
        if row.get("error"):
            lines.append(f"- Error: {row['error']}")
        for name, value in row.get("scores", {}).items():
            if value is not None and value < 0.65:
                lines.append(f"- **{name}**: {value:.3f}")
        for name, message in row.get("metric_errors", {}).items():
            lines.append(f"- **{name} error**: {message}")
        lines.append(
            f"- Expected: p. {case['expected_page']}, "
            f"{case['expected_section']}"
        )
        lines.append(
            f"- Retrieved pages: {row.get('source_pages', [])}"
        )
        lines.append("")

    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


async def run(args: argparse.Namespace) -> None:
    cases = load_cases(args.test_set)[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    jsonl_path = args.out_dir / f"logistics_100_ragas_{stamp}.jsonl"
    md_path = args.out_dir / f"logistics_100_ragas_{stamp}.md"

    client = AsyncOpenAI(
        api_key="ollama",
        base_url=args.ollama_base_url,
        timeout=240,
    )
    llm = llm_factory(
        args.ollama_chat_model,
        client=client,
        temperature=0,
        max_tokens=256,
    )
    embeddings = OpenAIEmbeddings(
        client=client,
        model=args.ollama_embed_model,
    )
    metrics: dict[str, Any] = {}
    if "faithfulness" in args.metrics:
        metrics["faithfulness"] = RobustFaithfulness(
            client=client,
            model=args.ollama_chat_model,
        )
    if "answer_relevancy" in args.metrics:
        metrics["answer_relevancy"] = RobustAnswerRelevancy(
            client=client,
            model=args.ollama_chat_model,
            embeddings=embeddings,
        )
    if "context_precision" in args.metrics:
        metrics["context_precision"] = ContextPrecisionWithReference(
            llm=llm
        )
    if "context_recall" in args.metrics:
        metrics["context_recall"] = ContextRecall(llm=llm)

    semaphore = asyncio.Semaphore(args.concurrency)
    scored_cases = (
        [
            case
            for case in cases
            if (int(case["id"].split("-")[-1]) - 1) % 5 == 0
        ]
        if args.intent_mode
        else cases
    )
    rows: list[dict[str, Any]] = []
    tasks = [
        evaluate_case(
            case=case,
            metrics=metrics,
            semaphore=semaphore,
            api_base=args.api_base,
            top_k=args.top_k,
        )
        for case in scored_cases
    ]
    completed = 0
    for future in asyncio.as_completed(tasks):
        row = await future
        rows.append(row)
        append_jsonl(jsonl_path, row)
        completed += 1
        scores = row.get("scores", {})
        print(
            f"[score {completed:03d}/{len(scored_cases)}] "
            f"{row['case']['id']} "
            + " ".join(
                f"{name}={scores.get(name)}"
                for name in METRIC_NAMES
            ),
            flush=True,
        )

    if args.intent_mode:
        scored_by_group = {
            intent_group(row["case"]): row
            for row in rows
        }
        remaining = [
            case
            for case in cases
            if intent_group(case) in scored_by_group
            and case not in scored_cases
        ]
        query_semaphore = asyncio.Semaphore(args.query_concurrency)
        query_tasks = [
            query_only_case(
                case=case,
                semaphore=query_semaphore,
                api_base=args.api_base,
                top_k=args.top_k,
            )
            for case in remaining
        ]
        queried = 0
        for future in asyncio.as_completed(query_tasks):
            row = await future
            representative = scored_by_group[intent_group(row["case"])]
            row["scores"] = representative["scores"]
            row["metric_errors"] = representative["metric_errors"]
            row["score_source"] = representative["case"]["id"]
            rows.append(row)
            append_jsonl(jsonl_path, row)
            queried += 1
            print(
                f"[query {queried:03d}/{len(remaining)}] "
                f"{row['case']['id']} -> "
                f"{representative['case']['id']}",
                flush=True,
            )

    scoring_mode = (
        "20 unique intents; metrics propagated to five paraphrases"
        if args.intent_mode
        else "full per-case RAGAS metrics"
    )
    write_summary(
        md_path,
        rows,
        jsonl_path,
        args.ollama_chat_model,
        scoring_mode,
    )
    print(f"Wrote {jsonl_path}")
    print(f"Wrote {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the 100-case local logistics RAG test set",
    )
    parser.add_argument(
        "--test-set",
        type=Path,
        default=DEFAULT_TEST_SET,
    )
    parser.add_argument(
        "--api-base",
        default=DEFAULT_API_BASE,
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--query-concurrency", type=int, default=4)
    parser.add_argument(
        "--intent-mode",
        action="store_true",
        help=(
            "Score one representative per five paraphrases and propagate "
            "the metrics to the remaining paraphrases"
        ),
    )
    parser.add_argument(
        "--answer-relevancy-strictness",
        type=int,
        default=3,
        help="Retained for CLI compatibility; the robust judge uses one structured question",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=list(METRIC_NAMES),
        default=list(METRIC_NAMES),
    )
    parser.add_argument(
        "--ollama-base-url",
        default="http://127.0.0.1:11434/v1",
    )
    parser.add_argument(
        "--ollama-chat-model",
        default=os.getenv("RAGAS_JUDGE_MODEL", "qwen2.5:0.5b"),
    )
    parser.add_argument(
        "--ollama-embed-model",
        default="nomic-embed-text",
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
