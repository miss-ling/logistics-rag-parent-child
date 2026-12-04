from __future__ import annotations

import re
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from boeing_rag.config import Settings
from boeing_rag.embeddings import EmbeddingProvider
from boeing_rag.orm import ChunkRecord
from boeing_rag.query_rewrite import QueryRewriter
from boeing_rag.rerank import Reranker
from boeing_rag.schemas import QueryFilters, SourceCitation
from boeing_rag.vector_store import VectorStore


@dataclass(frozen=True)
class RetrievalResult:
    chunk: ChunkRecord
    score: float


class Retriever:
    def __init__(
        self,
        settings: Settings,
        embeddings: EmbeddingProvider,
        vector_store: VectorStore,
        reranker: Reranker,
        query_rewriter: QueryRewriter | None = None,
    ) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.reranker = reranker
        self.query_rewriter = query_rewriter

    def retrieve(
        self,
        session: Session,
        question: str,
        filters: QueryFilters,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        limit = top_k or self.settings.rerank_top_k
        queries = [question]
        if self.query_rewriter is not None:
            queries = self.query_rewriter.rewrite(
                question
            ).rewritten_queries

        candidate_limit = max(
            self.settings.retrieval_candidate_k,
            self.settings.rerank_top_k,
            limit,
        )
        branches: list[list[tuple[str, float]]] = []
        for query in queries:
            query_vector = self.embeddings.embed_query(query)
            hits = self.vector_store.search(
                query_vector=query_vector,
                query_text=query,
                filters=filters,
                limit=candidate_limit,
            )
            if hits:
                branches.append(hits)

        if not branches:
            return []
        fused = (
            self.vector_store.rrf(branches)
            if len(branches) > 1
            else branches[0]
        )
        fused = fused[:candidate_limit]
        fused_ids = [chunk_id for chunk_id, _score in fused]
        if not fused_ids:
            return []

        chunk_map = {
            chunk.id: chunk
            for chunk in session.scalars(
                select(ChunkRecord).where(ChunkRecord.id.in_(fused_ids))
            ).all()
        }
        candidates = [
            chunk
            for chunk_id in fused_ids
            if (chunk := chunk_map.get(chunk_id)) is not None
            and self._passes_quality_gate(chunk, filters)
        ]
        reranked = self.reranker.rerank(
            question,
            candidates,
            max(limit * 4, limit),
        )
        reranked = self._collapse_parent_contexts(reranked, limit)
        return [
            RetrievalResult(chunk=chunk, score=score)
            for chunk, score in reranked
        ]

    @staticmethod
    def _collapse_parent_contexts(
        ranked: list[tuple[ChunkRecord, float]],
        limit: int,
    ) -> list[tuple[ChunkRecord, float]]:
        output: list[tuple[ChunkRecord, float]] = []
        seen_parents: set[str] = set()
        for chunk, score in ranked:
            parent_id = str(
                (chunk.metadata_json or {}).get("parent_id")
                or chunk.id
            )
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            output.append((chunk, score))
            if len(output) >= limit:
                break
        return output

    def _passes_quality_gate(
        self,
        chunk: ChunkRecord,
        filters: QueryFilters,
    ) -> bool:
        if _is_noise_chunk(chunk):
            return False
        if chunk.content_type != "table":
            return True
        if filters.content_type == "table":
            return not _is_toc_table(chunk)
        return chunk.metadata_json.get("table_quality_status") != "fail"


def citation_from_result(result: RetrievalResult) -> SourceCitation:
    chunk = result.chunk
    doc = chunk.document
    text = (
        (chunk.metadata_json or {}).get("parent_text")
        or chunk.raw_text
        or chunk.text
    )
    return SourceCitation(
        chunk_id=chunk.id,
        document_id=doc.id,
        file_name=doc.file_name,
        report_year=doc.report_year,
        report_type=doc.report_type,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        citation_label=chunk.citation_label,
        content_type=chunk.content_type,
        text=text[:4000],
        score=result.score,
        page_image_path=chunk.metadata_json.get("page_image_path"),
        section_path=chunk.section_path or [],
        pdf_url=f"/documents/{doc.id}/file",
        page_image_url=(
            f"/chunks/{chunk.id}/page-image"
            if chunk.metadata_json.get("page_image_path")
            else None
        ),
    )


def get_retriever(settings: Settings) -> Retriever:
    return Retriever(
        settings=settings,
        embeddings=EmbeddingProvider(settings),
        vector_store=VectorStore(settings),
        reranker=Reranker(settings),
        query_rewriter=build_query_rewriter(settings),
    )


def build_query_rewriter(
    settings: Settings,
) -> QueryRewriter | None:
    if not settings.query_rewrite_enabled:
        return None
    api_key = settings.answer_api_key or settings.nebius_api_key
    model = settings.answer_model or settings.nebius_chat_model
    base_url = settings.answer_base_url or settings.nebius_base_url
    if not api_key or not model:
        return None

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=0,
    )
    return QueryRewriter(
        llm=llm,
        max_queries=settings.query_rewrite_max_queries,
    )


_NOISE_PATTERNS = [
    re.compile(r"UNITED STATES SECURITIES AND EXCHANGE COMMISSION", re.I),
    re.compile(r"FORM 10-K", re.I),
    re.compile(r"ANNUAL REPORT PURSUANT TO SECTION", re.I),
    re.compile(r"originally incorporated in the State of", re.I),
    re.compile(
        r"No material portion of our business is considered to be seasonal",
        re.I,
    ),
    re.compile(r"Executive Officers of the Registrant", re.I),
]

_TOC_INDICATORS = re.compile(
    r"(?:"
    r"PART\s+[IVX]+\s*\|.*Page"
    r"|\.{5,}"
    r"|(?:Item\s+\d+[A-Z]?\.\s+.{10,60}\s+\d{1,3}\s*\n){3,}"
    r")",
    re.I | re.M,
)

_EXHIBIT_INDICATOR = re.compile(
    r"(?:Exhibit\s+\d+|(?:Exhibit|Form)\s+\d+[A-Za-z.\-]*\s*\|){2,}",
    re.I,
)


def _is_noise_chunk(chunk: ChunkRecord) -> bool:
    text = chunk.text
    if len(text.strip()) < 20:
        return True
    return any(pattern.search(text) for pattern in _NOISE_PATTERNS)


def _is_toc_table(chunk: ChunkRecord) -> bool:
    text = chunk.text
    return bool(
        _TOC_INDICATORS.search(text)
        or _EXHIBIT_INDICATOR.search(text)
    )
