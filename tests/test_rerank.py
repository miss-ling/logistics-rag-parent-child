from __future__ import annotations

import unittest
from types import SimpleNamespace

from boeing_rag.config import Settings
from boeing_rag.rerank import Reranker, _terms


def make_chunk(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        raw_text=text,
        contextual_text=text,
        content_type="text",
        metadata_json={},
    )


class ChineseLexicalRerankerTest(unittest.TestCase):
    def test_jieba_terms_keep_business_phrase(self) -> None:
        terms = _terms("包裹少件需要提供哪些证明")
        self.assertIn("包裹", terms)
        self.assertIn("少件", terms)
        self.assertIn("证明", terms)

    def test_missing_item_chunk_ranks_above_other_claims(self) -> None:
        question = "包裹少件需要提供哪些证明？"
        wrong_first = make_chunk(
            "包裹丢失：申请材料包括订单编号、物流单号、"
            "商品价值证明和承运商异常证明。"
        )
        wrong_second = make_chunk(
            "包裹破损：签收时发现外包装破损，应提交破损照片或开箱视频。"
        )
        correct = make_chunk(
            "商品少件：用户应提供外包装照片、物流面单、"
            "包裹重量信息和开箱视频。平台核实出库记录与物流重量后处理。"
        )

        reranker = Reranker(
            Settings(reranker_provider="lexical")
        )
        ranked = reranker.rerank(
            question,
            [wrong_first, wrong_second, correct],
            limit=3,
        )

        self.assertIs(ranked[0][0], correct)
        self.assertGreater(ranked[0][1], 0.0)
        self.assertGreater(ranked[0][1], ranked[1][1])


if __name__ == "__main__":
    unittest.main()
