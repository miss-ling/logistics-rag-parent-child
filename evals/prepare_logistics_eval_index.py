from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from sqlalchemy import delete, select

from boeing_rag.chunking import ChunkBuilder
from boeing_rag.config import get_settings
from boeing_rag.db import init_db, session_scope
from boeing_rag.embeddings import EmbeddingProvider
from boeing_rag.orm import ChunkRecord, DocumentRecord
from boeing_rag.parser import MarkItDownPdfParser
from boeing_rag.utils import stable_uuid
from boeing_rag.vector_store import VectorStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "src" / "boeing_rag" / "data" / "uploads" / "logistics.pdf"
DOCUMENT_ID = "logistics-eval-document"


def main() -> None:
    settings = get_settings()
    init_db()
    if settings.chunk_strategy.strip().lower() != "parent_child":
        raise RuntimeError(
            "This evaluation index must be built with "
            "CHUNK_STRATEGY=parent_child"
        )

    embeddings = EmbeddingProvider(settings)
    parser = MarkItDownPdfParser(settings)
    parsed = parser.parse(
        PDF_PATH,
        render_pages=False,
        do_ocr=False,
    )
    parsed = replace(parsed, document_id=DOCUMENT_ID)
    payloads = ChunkBuilder(
        settings,
        embedding_provider=embeddings,
    ).build(parsed)
    if not payloads:
        raise RuntimeError(f"No chunks were produced from {PDF_PATH}")

    document = DocumentRecord(
        id=DOCUMENT_ID,
        file_name=PDF_PATH.name,
        file_path=str(PDF_PATH),
        file_hash=parsed.file_hash,
        report_year=parsed.report_year,
        report_type=parsed.report_type,
        title=parsed.title,
        page_count=parsed.page_count,
        status="indexed",
        metadata_json={
            **parsed.metadata,
            "evaluation_dataset": True,
            "chunk_strategy": settings.chunk_strategy,
        },
    )
    chunks: list[ChunkRecord] = []
    for payload in payloads:
        chunks.append(
            ChunkRecord(
                id=payload.id,
                document_id=DOCUMENT_ID,
                ordinal=payload.ordinal,
                text=payload.text,
                raw_text=payload.raw_text,
                contextual_text=payload.contextual_text,
                content_type=payload.content_type,
                page_start=payload.page_start,
                page_end=payload.page_end,
                section_path=payload.section_path,
                citation_label=payload.citation_label,
                extraction_method=payload.extraction_method,
                token_estimate=payload.token_estimate,
                vector_id=stable_uuid(payload.id),
                score=None,
                metadata_json={
                    **payload.metadata,
                    "evaluation_dataset": True,
                },
            )
        )

    dense_vectors = embeddings.embed_texts(
        [chunk.text for chunk in chunks]
    )
    vector_store = VectorStore(settings)
    vector_store.delete_document(DOCUMENT_ID)
    vector_store.ensure_collection(len(dense_vectors[0]))
    vector_store.upsert_chunks(
        chunks,
        {document.id: document},
        dense_vectors,
    )

    with session_scope() as session:
        existing = session.get(DocumentRecord, DOCUMENT_ID)
        if existing is not None:
            session.execute(
                delete(ChunkRecord).where(
                    ChunkRecord.document_id == DOCUMENT_ID
                )
            )
            session.delete(existing)
            session.flush()
        session.add(document)
        session.flush()
        session.add_all(chunks)

    with session_scope() as session:
        count = len(
            session.scalars(
                select(ChunkRecord).where(
                    ChunkRecord.document_id == DOCUMENT_ID
                )
            ).all()
        )

    print(f"Indexed document: {DOCUMENT_ID}")
    print(f"Chunks: {count}")
    child_count = sum(
        bool((chunk.metadata_json or {}).get("parent_id"))
        for chunk in chunks
    )
    parent_count = len(
        {
            (chunk.metadata_json or {}).get("parent_id")
            for chunk in chunks
            if (chunk.metadata_json or {}).get("parent_id")
        }
    )
    print(f"Parent-child chunks: {parent_count} parents, {child_count} children")
    print(f"Chunk strategy: {settings.chunk_strategy}")
    print(f"Database: {settings.database_url}")
    print(f"Milvus: {settings.milvus_uri}")


if __name__ == "__main__":
    main()
