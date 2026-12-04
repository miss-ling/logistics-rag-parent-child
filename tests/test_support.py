from __future__ import annotations

import unittest

from boeing_rag.support import (
    HUMAN_HANDOFF_ANSWER,
    is_human_handoff_request,
)


class HumanHandoffTest(unittest.TestCase):
    def test_detects_common_handoff_requests(self) -> None:
        for question in (
            "转人工",
            "请帮我转人工客服",
            "我要找人工",
            "联系真人客服",
            "转 人 工",
        ):
            with self.subTest(question=question):
                self.assertTrue(is_human_handoff_request(question))

    def test_normal_logistics_question_is_not_handoff(self) -> None:
        self.assertFalse(
            is_human_handoff_request("包裹破损以后应该怎么处理？")
        )

    def test_handoff_answer_is_explicit_and_does_not_claim_transfer(self) -> None:
        self.assertIn("尚未接入实时人工坐席", HUMAN_HANDOFF_ANSWER)
        self.assertIn("无法直接完成转接", HUMAN_HANDOFF_ANSWER)


if __name__ == "__main__":
    unittest.main()
