from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from boeing_rag.config import Settings
from boeing_rag.embeddings import EmbeddingProvider
from boeing_rag.parser import ParsedDocument
from boeing_rag.utils import clean_text, estimate_tokens, stable_id


@dataclass(frozen=True)
class ChunkPayload:
    id: str
    document_id: str
    ordinal: int
    text: str
    raw_text: str
    contextual_text: str
    content_type: str
    page_start: int | None
    page_end: int | None
    section_path: list[str]
    citation_label: str
    extraction_method: str
    token_estimate: int
    metadata: dict[str, Any] = field(default_factory=dict)


class ChunkBuilder:
    def __init__(
        self,
        settings: Settings,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_provider = embedding_provider
        if (
            embedding_provider is None
            and settings.chunk_strategy in {
                "semantic",
                "hybrid",
                "parent_child",
            }
        ):
            self.embedding_provider = EmbeddingProvider(settings)

    def build(self, parsed: ParsedDocument) -> list[ChunkPayload]:
        chunks: list[ChunkPayload] = []
        ordinal = 0
        current_section: list[str] = []

        for page in parsed.pages:
            section_hint = self._section_hint(page.text)
            if section_hint:
                current_section = [section_hint]
            for part, part_metadata in self._split_page_text(
                page.text,
                parsed.document_id,
                page.page_number,
            ):
                ordinal += 1
                chunk_id = self._chunk_id(parsed.document_id, ordinal, part)
                citation = f"{parsed.file_name}, p. {page.page_number}"
                chunks.append(
                    ChunkPayload(
                        id=chunk_id,
                        document_id=parsed.document_id,
                        ordinal=ordinal,
                        text=part,
                        raw_text=part,
                        contextual_text=part,
                        content_type="text",
                        page_start=page.page_number,
                        page_end=page.page_number,
                        section_path=current_section,
                        citation_label=citation,
                        extraction_method=page.extraction_method,
                        token_estimate=estimate_tokens(part),
                        metadata={
                            "page_image_path": page.image_path,
                            "page_image_count": page.image_count,
                            **part_metadata,
                        },
                    )
                )

        for table in parsed.tables:
            ordinal += 1
            page = table.page_number
            page_label = f", p. {page}" if page else ""
            text = f"Table {table.ordinal}\n\n{table.markdown}"
            chunks.append(
                ChunkPayload(
                    id=self._chunk_id(parsed.document_id, ordinal, text),
                    document_id=parsed.document_id,
                    ordinal=ordinal,
                    text=text,
                    raw_text=text,
                    contextual_text=text,
                    content_type="table",
                    page_start=page,
                    page_end=page,
                    section_path=[],
                    citation_label=f"{parsed.file_name}{page_label}, table {table.ordinal}",
                    extraction_method=table.extraction_method,
                    token_estimate=estimate_tokens(text),
                    metadata={
                        "table_ordinal": table.ordinal,
                        "table_rows": table.rows,
                        "table_cols": table.cols,
                        "table_quality_score": table.quality_score,
                        "table_quality_status": table.quality_status,
                        "table_quality_issues": table.quality_issues,
                        "table_extraction_method": table.extraction_method,
                        "table_bbox": table.bbox,
                        "table_csv_path": table.csv_path,
                        "table_html_path": table.html_path,
                        "table_json_path": table.json_path,
                    },
                )
            )

        for page in parsed.pages:
            visual_text = getattr(page, "visual_text", None)
            if not visual_text:
                continue
            ordinal += 1
            text = f"Visual extraction for page {page.page_number}\n\n{visual_text}"
            chunks.append(
                ChunkPayload(
                    id=self._chunk_id(parsed.document_id, ordinal, text),
                    document_id=parsed.document_id,
                    ordinal=ordinal,
                    text=text,
                    raw_text=text,
                    contextual_text=text,
                    content_type="image",
                    page_start=page.page_number,
                    page_end=page.page_number,
                    section_path=["Visual extraction"],
                    citation_label=f"{parsed.file_name}, p. {page.page_number}, visual extraction",
                    extraction_method=page.extraction_method,
                    token_estimate=estimate_tokens(text),
                    metadata={
                        "page_image_path": page.image_path,
                        "visual_model": parsed.metadata.get("markitdown_llm_model"),
                    },
                )
            )

        return chunks

    def _split_page_text(
        self,
        text: str,
        document_id: str,
        page_number: int,
    ) -> list[tuple[str, dict[str, Any]]]:
        strategy = self.settings.chunk_strategy.strip().lower()
        if strategy == "sliding_window":
            return [
                (chunk, {})
                for chunk in self._sliding_window_chunks(text)
            ]
        if strategy == "semantic":
            return [
                (chunk, {})
                for chunk in self._semantic_chunks(text)
            ]
        if strategy == "hybrid":
            return [
                (chunk, {})
                for chunk in self._hybrid_chunks(text)
            ]
        if strategy == "parent_child":
            return self._parent_child_chunks(
                text,
                document_id,
                page_number,
            )
        raise ValueError(
            "chunk_strategy must be one of: "
            "semantic, sliding_window, hybrid, parent_child"
        )

    def _sliding_window_chunks(
        self,
        text: str,
        target_chars: int | None = None,
        overlap_chars: int | None = None,
    ) -> list[str]:
        text = clean_text(text)
        if not text:
            return []

        target = max(
            target_chars
            if target_chars is not None
            else self.settings.chunk_target_chars,
            1,
        )
        overlap = min(
            max(
                overlap_chars
                if overlap_chars is not None
                else self.settings.chunk_overlap_chars,
                0,
            ),
            target - 1,
        )
        if len(text) <= target:
            return [text]

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + target, len(text))
            if end < len(text):
                search_start = max(
                    start + target // 2,
                    end - overlap - 100,
                )
                boundary = max(
                    (
                        index
                        for index in range(search_start, end)
                        if text[index] in "。！？!?；;\n"
                    ),
                    default=-1,
                )
                if boundary > start:
                    end = boundary + 1

            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(text):
                break
            next_start = max(end - overlap, start + 1)
            start = next_start
        return chunks

    def _semantic_chunks(
        self,
        text: str,
        target_chars: int | None = None,
        overlap_chars: int | None = None,
        min_chars: int | None = None,
    ) -> list[str]:
        text = clean_text(text)
        if not text:
            return []
        target = max(
            target_chars
            if target_chars is not None
            else self.settings.chunk_target_chars,
            1,
        )
        if len(text) <= target:
            return [text]

        sentences = self._sentences(text)
        if (
            len(sentences) < 2
            or len(sentences) > self.settings.semantic_max_sentences
            or self.embedding_provider is None
        ):
            return self._sliding_window_chunks(
                text,
                target_chars=target,
                overlap_chars=overlap_chars,
            )

        vectors = np.asarray(
            self.embedding_provider.embed_texts(sentences),
            dtype=float,
        )
        if vectors.ndim != 2 or len(vectors) != len(sentences):
            return self._sliding_window_chunks(
                text,
                target_chars=target,
                overlap_chars=overlap_chars,
            )

        distances = []
        for left, right in zip(vectors, vectors[1:]):
            denominator = np.linalg.norm(left) * np.linalg.norm(right)
            similarity = (
                float(np.dot(left, right) / denominator)
                if denominator
                else 0.0
            )
            distances.append(max(0.0, 1.0 - similarity))
        threshold = float(
            max(
                np.percentile(
                    distances,
                    self.settings.semantic_breakpoint_percentile,
                ),
                self.settings.semantic_min_breakpoint_distance,
            )
        )

        minimum_chars = max(
            min_chars
            if min_chars is not None
            else self.settings.semantic_min_chunk_chars,
            1,
        )
        groups: list[list[str]] = []
        current: list[str] = []
        current_chars = 0

        for index, sentence in enumerate(sentences):
            sentence_chars = len(sentence)
            semantic_break = (
                bool(current)
                and current_chars >= minimum_chars
                and distances[index - 1] >= threshold
            )
            overflow = (
                bool(current)
                and current_chars + sentence_chars > target
            )
            if semantic_break or overflow:
                groups.append(current)
                current = [sentence]
                current_chars = sentence_chars
            else:
                current.append(sentence)
                current_chars += sentence_chars
        if current:
            groups.append(current)

        chunks = [clean_text("".join(group)) for group in groups]
        chunks = [chunk for chunk in chunks if chunk]
        return self._sentence_overlap(
            chunks,
            overlap_chars=overlap_chars,
        )

    def _hybrid_chunks(self, text: str) -> list[str]:
        semantic_chunks = self._semantic_chunks(text)
        target = max(self.settings.chunk_target_chars, 1)
        overlap = max(self.settings.chunk_overlap_chars, 0)
        max_semantic_chars = target + overlap
        output: list[str] = []
        for chunk in semantic_chunks:
            if len(chunk) <= max_semantic_chars:
                output.append(chunk)
            else:
                output.extend(self._sliding_window_chunks(chunk))
        return output

    def _parent_child_chunks(
        self,
        text: str,
        document_id: str,
        page_number: int,
    ) -> list[tuple[str, dict[str, Any]]]:
        parents = self._semantic_chunks(
            text,
            target_chars=self.settings.parent_chunk_target_chars,
            overlap_chars=0,
            min_chars=self.settings.semantic_min_chunk_chars,
        )
        output: list[tuple[str, dict[str, Any]]] = []
        for parent_ordinal, parent_text in enumerate(parents, start=1):
            parent_id = (
                f"{document_id}:p{page_number:04d}:"
                f"{parent_ordinal:04d}:{stable_id(parent_text, 8)}"
            )
            children = self._sliding_window_chunks(
                parent_text,
                target_chars=self.settings.child_chunk_target_chars,
                overlap_chars=self.settings.child_chunk_overlap_chars,
            )
            children = self._merge_short_children(children)
            for child_ordinal, child_text in enumerate(
                children,
                start=1,
            ):
                output.append(
                    (
                        child_text,
                        {
                            "chunk_role": "child",
                            "parent_id": parent_id,
                            "parent_text": parent_text,
                            "parent_ordinal": parent_ordinal,
                            "child_ordinal": child_ordinal,
                            "parent_chars": len(parent_text),
                            "child_chars": len(child_text),
                        },
                    )
                )
        return output

    def _merge_short_children(self, children: list[str]) -> list[str]:
        minimum = max(self.settings.child_chunk_min_chars, 1)
        if not children:
            return []
        merged: list[str] = []
        for child in children:
            if merged and len(child) < minimum:
                merged[-1] = clean_text(
                    f"{merged[-1]}{child}"
                )
            else:
                merged.append(child)
        return merged

    def _sentence_overlap(
        self,
        chunks: list[str],
        overlap_chars: int | None = None,
    ) -> list[str]:
        overlap_chars = max(
            overlap_chars
            if overlap_chars is not None
            else self.settings.chunk_overlap_chars,
            0,
        )
        if overlap_chars == 0 or len(chunks) <= 1:
            return chunks

        output = [chunks[0]]
        for previous, current in zip(chunks, chunks[1:]):
            tail = ""
            running_chars = 0
            for sentence in reversed(self._sentences(previous)):
                if (
                    running_chars
                    and running_chars + len(sentence) > overlap_chars
                ):
                    break
                tail = sentence + tail
                running_chars += len(sentence)
            output.append(
                clean_text(f"{tail}{current}")
                if tail and not current.startswith(tail)
                else current
            )
        return output

    @staticmethod
    def _sentences(text: str) -> list[str]:
        parts = re.split(
            r"(?<=[。！？!?；;])\s*|\n+",
            clean_text(text),
        )
        return [part.strip() for part in parts if part.strip()]

    def _section_hint(self, text: str) -> str | None:
        lines = [clean_text(line) for line in text.splitlines() if clean_text(line)]
        for line in lines[:8]:
            if 4 <= len(line) <= 90 and self._looks_like_heading(line):
                return line
        return None

    def _looks_like_heading(self, line: str) -> bool:
        if re.search(r"\.{4,}", line):
            return False
        alpha = [char for char in line if char.isalpha()]
        if not alpha:
            return False
        uppercase_ratio = sum(1 for char in alpha if char.isupper()) / len(alpha)
        title_words = sum(1 for word in line.split() if word[:1].isupper())
        return uppercase_ratio > 0.55 or title_words >= max(2, len(line.split()) - 1)

    def _chunk_id(self, document_id: str, ordinal: int, text: str) -> str:
        return f"{document_id}:c{ordinal:05d}:{stable_id(text, 10)}"
