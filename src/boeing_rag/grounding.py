from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher


FAQ_HEADINGS = (
    "下单后多久发货",
    "物流信息长时间没有更新",
    "修改收货地址",
    "包裹显示签收但没有收到",
    "派送失败",
    "物流理赔规则",
    "包裹丢失",
    "商品少件",
    "理赔限制",
    "包裹破损",
    "包裹异常处理手册",
    "已揽收但没有运输轨迹",
    "物流停滞",
    "已签收未收到",
    "错误投递",
    "包裹退回",
    "退换货物流规则",
    "七天无理由退货",
    "质量问题退货",
    "物流破损退货",
    "换货物流",
    "运费险",
)

_FAQ_ALIASES = {
    "下单后多久发货": (
        "发货时间",
        "多久发货",
        "预售发货",
        "48小时发货",
    ),
    "物流信息长时间没有更新": (
        "物流没有更新",
        "物流不更新",
        "多久不更新",
        "物流催办",
    ),
    "包裹显示签收但没有收到": (
        "显示签收未收到",
        "虚假签收",
        "签收但没收到",
    ),
    "包裹丢失": (
        "丢件",
        "快递丢失",
        "包裹不见",
        "丢失理赔材料",
    ),
    "商品少件": (
        "包裹少件",
        "少件",
        "商品少了",
    ),
    "理赔限制": (
        "理赔金额",
        "赔付金额",
        "承诺赔付",
        "承诺理赔",
        "审核前承诺",
    ),
    "包裹破损": (
        "商品破损",
        "包装破损",
        "快递破损",
    ),
    "物流停滞": (
        "物流不动",
        "停留同一节点",
        "运输停滞",
    ),
    "错误投递": (
        "投递错误",
        "送错地址",
        "错误地址",
    ),
    "换货物流": (
        "换货流程",
        "换货申请",
        "换货寄回",
    ),
    "物流破损退货": (
        "包裹破损",
        "快递破损",
        "破损处理",
    ),
    "运费险": (
        "运费险赔付",
        "运费险赔多少",
        "赔付全部运费",
    ),
}

_ANSWER_SENTENCE_RE = re.compile(
    r"(?<=[。！？!?；;])\s*|\n+"
)


@dataclass(frozen=True)
class FaqMatch:
    title: str
    body: str
    evidence_index: int
    score: float


def _normalize(text: str) -> str:
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", text or "")


def _bigrams(text: str) -> set[str]:
    normalized = _normalize(text)
    return {
        normalized[index : index + 2]
        for index in range(max(len(normalized) - 1, 0))
    }


def _trigrams(text: str) -> set[str]:
    normalized = _normalize(text)
    return {
        normalized[index : index + 3]
        for index in range(max(len(normalized) - 2, 0))
    }


def _coverage(query_grams: set[str], target: str) -> float:
    if not query_grams:
        return 0.0
    target_grams = _bigrams(target)
    if not target_grams:
        return 0.0
    intersection = len(query_grams & target_grams)
    return max(
        intersection / len(query_grams),
        intersection / len(target_grams),
    )


def split_faq_sections(text: str) -> list[tuple[str, str]]:
    headings = sorted(FAQ_HEADINGS, key=len, reverse=True)
    bodies: dict[str, list[str]] = {}
    current: str | None = None

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if (
            current is None
            and line.startswith("签收时发现外包装明显破损")
        ):
            current = "包裹破损"
            bodies.setdefault(current, []).append(line)
            continue
        heading = next(
            (
                candidate
                for candidate in headings
                if line == candidate or line.startswith(candidate)
            ),
            None,
        )
        if heading is not None:
            current = heading
            bodies.setdefault(heading, [])
            remainder = line[len(heading) :].strip()
            if remainder:
                bodies[heading].append(remainder)
            continue
        if current is not None:
            bodies[current].append(line)

    sections: list[tuple[str, str]] = []
    for title in FAQ_HEADINGS:
        body = "".join(bodies.get(title, [])).strip()
        if _normalize(body):
            sections.append((title, body))
    return sections


def find_best_faq_section(
    question: str,
    text: str,
    evidence_index: int,
) -> FaqMatch | None:
    normalized_question = _normalize(question)
    question_grams = _bigrams(question)
    if not normalized_question or not question_grams:
        return None

    best: FaqMatch | None = None
    for title, body in split_faq_sections(text):
        candidates = (title, *_FAQ_ALIASES.get(title, ()))
        title_coverage = max(
            _coverage(question_grams, candidate)
            for candidate in candidates
        )
        title_similarity = max(
            SequenceMatcher(
                None,
                normalized_question,
                _normalize(candidate),
            ).ratio()
            for candidate in candidates
        )
        body_coverage = _coverage(question_grams, body)
        score = (
            title_coverage * 5.0
            + title_similarity * 2.0
            + min(body_coverage, 1.0) * 0.5
        )
        match = FaqMatch(
            title=title,
            body=body,
            evidence_index=evidence_index,
            score=score,
        )
        if best is None or match.score > best.score:
            best = match
    return best


def find_faq_answer(
    question: str,
    evidence_texts: list[str],
    min_score: float = 3.0,
) -> FaqMatch | None:
    matches: list[FaqMatch] = []
    for index, text in enumerate(evidence_texts, start=1):
        match = find_best_faq_section(
            question,
            text,
            index,
        )
        if match is not None:
            matches.append(match)
    if not matches:
        return None
    best = max(matches, key=lambda match: match.score)
    return best if best.score >= min_score else None


def answer_grounding_coverage(
    answer: str,
    evidence_texts: list[str],
) -> float:
    answer_without_references = re.split(
        r"\n\s*References:\s*",
        answer or "",
        maxsplit=1,
        flags=re.I,
    )[0]
    answer_without_references = re.sub(
        r"\[\d+\]",
        "",
        answer_without_references,
    )
    evidence_grams = _trigrams("\n".join(evidence_texts))
    if not evidence_grams:
        return 0.0

    total_chars = 0
    supported_chars = 0
    for sentence in _ANSWER_SENTENCE_RE.split(answer_without_references):
        normalized = _normalize(sentence)
        if len(normalized) < 8:
            continue
        sentence_grams = _trigrams(normalized)
        coverage = (
            len(sentence_grams & evidence_grams) / len(sentence_grams)
            if sentence_grams
            else 0.0
        )
        total_chars += len(normalized)
        if coverage >= 0.55:
            supported_chars += len(normalized)

    return supported_chars / total_chars if total_chars else 0.0


def is_answer_grounded(
    answer: str,
    evidence_texts: list[str],
    min_coverage: float = 0.65,
) -> bool:
    return (
        answer_grounding_coverage(answer, evidence_texts)
        >= min_coverage
    )
