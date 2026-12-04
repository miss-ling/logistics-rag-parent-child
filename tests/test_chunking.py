from __future__ import annotations

import unittest
from types import SimpleNamespace

from boeing_rag.chunking import ChunkBuilder
from boeing_rag.config import Settings
from boeing_rag.retrieval import Retriever


class FakeEmbeddingProvider:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [
            [0.0, 1.0]
            if any(word in text for word in ("物流", "揽收", "催查"))
            else [1.0, 0.0]
            for text in texts
        ]


def parsed_document(text: str) -> SimpleNamespace:
    page = SimpleNamespace(
        page_number=1,
        text=text,
        image_path=None,
        image_count=0,
        extraction_method="test",
        visual_text=None,
    )
    return SimpleNamespace(
        document_id="test-document",
        file_name="test.pdf",
        pages=[page],
        tables=[],
        metadata={},
    )


class ChunkingStrategyTest(unittest.TestCase):
    def test_semantic_split_at_topic_boundary(self) -> None:
        settings = Settings(
            chunk_strategy="semantic",
            chunk_target_chars=24,
            chunk_overlap_chars=0,
            semantic_min_chunk_chars=1,
            semantic_breakpoint_percentile=70,
        )
        builder = ChunkBuilder(
            settings,
            embedding_provider=FakeEmbeddingProvider(),
        )
        chunks = builder.build(
            parsed_document(
                "发货规则。普通商品48小时内发货。"
                "物流催查。揽收24小时后可发起催查。"
            )
        )

        self.assertEqual(len(chunks), 2)
        self.assertIn("发货", chunks[0].text)
        self.assertNotIn("催查", chunks[0].text)
        self.assertIn("催查", chunks[1].text)

    def test_sliding_window_has_overlap(self) -> None:
        settings = Settings(
            chunk_strategy="sliding_window",
            chunk_target_chars=24,
            chunk_overlap_chars=8,
        )
        builder = ChunkBuilder(settings)
        text = (
            "第一段说明。第二段说明。第三段说明。"
            "第四段说明。第五段说明。"
        )
        chunks = builder._sliding_window_chunks(text)

        self.assertGreater(len(chunks), 1)
        shared = set(chunks[0][-8:]) & set(chunks[1])
        self.assertTrue(shared)

    def test_hybrid_splits_long_unpunctuated_text(self) -> None:
        settings = Settings(
            chunk_strategy="hybrid",
            chunk_target_chars=30,
            chunk_overlap_chars=5,
            semantic_min_chunk_chars=1,
        )
        builder = ChunkBuilder(
            settings,
            embedding_provider=FakeEmbeddingProvider(),
        )
        chunks = builder.build(
            parsed_document("甲" * 100)
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.text) <= 35 for chunk in chunks))

    def test_parent_child_chunks_keep_parent_context(self) -> None:
        settings = Settings(
            chunk_strategy="parent_child",
            parent_chunk_target_chars=80,
            child_chunk_target_chars=30,
            child_chunk_overlap_chars=6,
            child_chunk_min_chars=5,
            semantic_min_chunk_chars=1,
            semantic_breakpoint_percentile=70,
        )
        builder = ChunkBuilder(
            settings,
            embedding_provider=FakeEmbeddingProvider(),
        )
        chunks = builder.build(
            parsed_document(
                "发货说明。普通商品48小时内发货。"
                "物流催查说明。揽收24小时后可发起催查。"
                "签收异常说明。签收后未收到应核查签收凭证。"
            )
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(chunk.metadata["chunk_role"] == "child" for chunk in chunks)
        )
        self.assertTrue(
            all(chunk.metadata.get("parent_text") for chunk in chunks)
        )
        self.assertTrue(
            all(chunk.text in chunk.metadata["parent_text"] for chunk in chunks)
        )

    def test_retrieval_deduplicates_same_parent(self) -> None:
        first = SimpleNamespace(
            id="child-1",
            metadata_json={"parent_id": "parent-1"},
        )
        second = SimpleNamespace(
            id="child-2",
            metadata_json={"parent_id": "parent-1"},
        )
        third = SimpleNamespace(
            id="child-3",
            metadata_json={"parent_id": "parent-2"},
        )
        collapsed = Retriever._collapse_parent_contexts(
            [(first, 1.0), (second, 0.9), (third, 0.8)],
            limit=3,
        )

        self.assertEqual([chunk.id for chunk, _ in collapsed], ["child-1", "child-3"])


if __name__ == "__main__":
    unittest.main()
