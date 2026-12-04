from __future__ import annotations

import unittest

from boeing_rag.grounding import (
    answer_grounding_coverage,
    find_faq_answer,
    is_answer_grounded,
)


LOGISTICS_TEXT = """\
签收时发现外包装明显破损，应优先拒收并拍摄外包装、面单和商品破损照片。
物流全套文档合集
网购物流常见问题
下单后多久发货
普通商品通常在付款后 48 小时内发货。预售、定制和生鲜商品以商品页面标注的发货时间为准。
包裹显示签收但没有收到
用户应先检查门卫、快递柜、驿站或家人代收情况。仍未找到时，应在订单详情页选择“已签收未收到”，平台将联系承运商核查。
派送失败
派送失败通常由电话无人接听、地址不完整、超出配送范围或交通限制导致。用户应及时联系快递员或在订单页面补充地址信息。
"""


class GroundingTest(unittest.TestCase):
    def test_signed_not_received_uses_exact_faq_section(self) -> None:
        match = find_faq_answer(
            "包裹显示已签收，但我没有收到",
            [LOGISTICS_TEXT],
        )

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.title, "包裹显示签收但没有收到")
        self.assertIn("检查门卫、快递柜、驿站", match.body)
        self.assertNotIn("包装材料质量差", match.body)

    def test_presale_question_uses_shipping_section(self) -> None:
        match = find_faq_answer(
            "预售商品什么时候发货",
            [LOGISTICS_TEXT],
        )

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.title, "下单后多久发货")
        self.assertIn("预售", match.body)

    def test_uncovered_refund_request_does_not_match_faq(self) -> None:
        self.assertIsNone(
            find_faq_answer(
                "怎么申请退款",
                [LOGISTICS_TEXT],
            )
        )

    def test_packaging_damage_uses_untitled_opening_section(self) -> None:
        match = find_faq_answer(
            "收到的包裹破损应该如何处理",
            [LOGISTICS_TEXT],
        )

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.title, "包裹破损")
        self.assertIn("外包装明显破损", match.body)

    def test_rejects_hallucinated_causes(self) -> None:
        hallucinated = (
            "包裹破损通常由包装材料质量差、运输过程中碰撞等原因导致。"
            "用户应及时联系快递员或在订单页面补充描述破损情况。"
        )
        self.assertFalse(
            is_answer_grounded(hallucinated, [LOGISTICS_TEXT])
        )

    def test_accepts_evidence_backed_answer(self) -> None:
        grounded = (
            "用户应先检查门卫、快递柜、驿站或家人代收情况。"
            "仍未找到时，应在订单详情页选择“已签收未收到”。"
        )
        self.assertTrue(
            is_answer_grounded(grounded, [LOGISTICS_TEXT])
        )
        self.assertGreater(
            answer_grounding_coverage(grounded, [LOGISTICS_TEXT]),
            0.8,
        )


if __name__ == "__main__":
    unittest.main()
