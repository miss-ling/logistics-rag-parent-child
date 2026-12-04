from __future__ import annotations

import logging
import re
from functools import lru_cache

from boeing_rag.config import Settings
from boeing_rag.orm import ChunkRecord

try:
    import jieba
except ImportError:  # pragma: no cover
    jieba = None

logger = logging.getLogger(__name__)

_BOILERPLATE_RE = re.compile(
    r"(?:"
    r"originally incorporated|Executive Officers of the Registrant"
    r"|No material portion.*seasonal"
    r"|FORM 10-K|SECURITIES AND EXCHANGE COMMISSION"
    r"|Exhibit\s+\d+\.\d+|PART\s+[IVX]+\s*\|.*Page"
    r"|\.{5,}"
    r")",
    re.I,
)

_LATIN_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\-&]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

_STOPWORDS = {
    "的",
    "了",
    "呢",
    "吗",
    "啊",
    "呀",
    "哦",
    "我",
    "我们",
    "你",
    "你们",
    "请问",
    "一下",
    "如何",
    "怎么",
    "怎么办",
    "可以",
    "是否",
    "一个",
    "这个",
    "那个",
    "需要",
    "想要",
    "哪些",
    "什么",
    "为什么",
    "怎样",
    "应该",
    "提供",
}

_TERM_WEIGHTS = {
    "少件": 3.0,
    "丢件": 3.0,
    "破损": 2.5,
    "漏液": 3.0,
    "错投": 2.5,
    "错误投递": 3.0,
    "拒收": 2.5,
    "退回": 2.5,
    "预售": 3.0,
    "运费险": 3.0,
    "七天无理由": 3.0,
    "出库": 2.0,
    "签收": 2.0,
    "理赔": 2.0,
    "停滞": 2.0,
    "催查": 2.0,
    "催办": 2.0,
    "换货": 2.0,
}

if jieba is not None:
    for _term in (
        "已签收未收到",
        "物流停滞",
        "物流催查",
        "物流催办",
        "包裹异常",
        "配送延迟",
        "派送失败",
        "丢件理赔",
        "破损理赔",
        "少件理赔",
        "七天无理由",
        "质量问题",
        "退货运费",
        "运费险",
        "换货物流",
        "错误投递",
    ):
        jieba.add_word(_term, freq=10000)


def _noise_penalty(chunk: ChunkRecord) -> float:
    text = chunk.text
    hits = len(_BOILERPLATE_RE.findall(text))
    if hits >= 3:
        return -2.0
    if hits >= 1:
        return -0.6
    alpha = sum(1 for c in text if c.isalpha())
    if len(text) > 100 and alpha / len(text) < 0.35:
        return -0.4
    return 0.0


class Reranker:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.cross_encoder = None
        if settings.reranker_provider == "sentence_transformers":
            try:
                self.cross_encoder = self._load_cross_encoder(
                    settings.reranker_model
                )
            except Exception as exc:
                logger.warning(
                    "BGE reranker unavailable (%s); falling back to lexical reranker",
                    type(exc).__name__,
                )

    def rerank(self, question: str, chunks: list[ChunkRecord], limit: int) -> list[tuple[ChunkRecord, float]]:
        if not chunks:
            return []
        if self.cross_encoder:
            pairs = [(question, _rank_text(chunk)) for chunk in chunks]
            scores = self.cross_encoder.predict(pairs)
            ranked = sorted(zip(chunks, scores, strict=True), key=lambda item: float(item[1]), reverse=True)
            return [(chunk, float(score)) for chunk, score in ranked[:limit]]

        query_terms = set(_terms(question))
        query_phrases = _phrases(question)
        wants_table = any(term in question.lower() for term in ["table", "metric", "amount", "total", "progress"])
        query_weight = sum(_term_weight(term) for term in query_terms)
        ranked: list[tuple[ChunkRecord, float]] = []
        for chunk in chunks:
            text = _rank_text(chunk)
            terms = _terms(text)
            lower = text.lower()
            if not terms:
                score = 0.0
            else:
                term_set = set(terms)
                weighted_overlap = sum(
                    _term_weight(term)
                    for term in query_terms & term_set
                )
                exact_phrase_bonus = sum(1.5 for phrase in query_phrases if phrase in lower)
                term_frequency_bonus = sum(
                    min(lower.count(term), 3) * _term_weight(term)
                    for term in query_terms
                ) / 20
                score = (
                    weighted_overlap / max(query_weight, 1.0)
                    + exact_phrase_bonus
                    + term_frequency_bonus
                )
                if chunk.content_type == "table" and not wants_table:
                    score -= 0.15
            score += _noise_penalty(chunk)
            ranked.append((chunk, float(score)))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:limit]

    @lru_cache(maxsize=1)
    def _load_cross_encoder(self, model_name: str):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(model_name)


def _terms(text: str) -> list[str]:
    normalized = text.lower()
    terms: list[str] = []

    if jieba is not None:
        terms.extend(
            token.strip()
            for token in jieba.lcut(normalized)
            if token.strip()
        )
    else:
        terms.extend(_LATIN_TOKEN_RE.findall(normalized))
        for run in _CJK_RUN_RE.findall(normalized):
            if len(run) <= 2:
                terms.append(run)
            else:
                terms.extend(
                    run[index : index + 2]
                    for index in range(len(run) - 1)
                )

    output: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if term in _STOPWORDS or term.isspace():
            continue
        if re.fullmatch(r"[\W_]+", term):
            continue
        if re.fullmatch(r"[\u4e00-\u9fff]+", term):
            if len(term) < 2:
                continue
        elif not term.isdigit() and len(term) <= 2:
            continue
        if term not in seen:
            seen.add(term)
            output.append(term)
    return output


def _term_weight(term: str) -> float:
    if term in _TERM_WEIGHTS:
        return _TERM_WEIGHTS[term]
    if term.isdigit():
        return 2.0
    return 1.0


def _phrases(text: str) -> list[str]:
    terms = _terms(text)
    phrases: list[str] = []
    for width in [4, 3, 2]:
        for index in range(0, max(len(terms) - width + 1, 0)):
            phrase = " ".join(terms[index : index + width])
            if len(phrase) > 8:
                phrases.append(phrase)
    return phrases


def _rank_text(chunk: ChunkRecord) -> str:
    return chunk.contextual_text or chunk.text
