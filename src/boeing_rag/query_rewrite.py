from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage


logger = logging.getLogger(__name__)


QUERY_REWRITE_SYSTEM_PROMPT = """
你是网购物流智能客服系统中的查询改写模块。

你的任务不是回答问题，而是把用户的口语化问题改写为适合知识库检索的查询。

知识库包含：
1. 配送时效与物流轨迹；
2. 包裹丢失、破损、少件、漏液；
3. 已签收但未收到、虚假签收；
4. 派送失败、地址错误、拒收、退回；
5. 物流理赔、举证材料、赔付标准；
6. 退货、换货、运费险和逆向物流。

要求：
1. 保留订单状态、快递公司、时间、金额等关键信息；
2. 补充规范的物流业务术语；
3. 不得虚构用户没有提供的订单号、快递公司、金额和日期；
4. 生成最多 3 条检索查询；
5. 查询之间应覆盖不同表达，但不能改变原意；
6. 不要回答用户问题；
7. 只输出 JSON，不要输出 Markdown。

输出格式：
{
  "queries": [
    "第一条查询",
    "第二条查询",
    "第三条查询"
  ]
}
""".strip()


@dataclass(slots=True)
class QueryRewriteResult:
    original_query: str
    rewritten_queries: list[str]


class QueryRewriter:
    def __init__(
        self,
        llm: BaseChatModel,
        max_queries: int = 3,
    ) -> None:
        self.llm = llm
        self.max_queries = max_queries

    def rewrite(self, query: str) -> QueryRewriteResult:
        query = query.strip()

        if not query:
            raise ValueError("query 不能为空")

        try:
            response = self.llm.invoke(
                [
                    SystemMessage(
                        content=QUERY_REWRITE_SYSTEM_PROMPT
                    ),
                    HumanMessage(
                        content=f"用户问题：{query}"
                    ),
                ]
            )

            content = str(response.content).strip()
            data = self._parse_json(content)
            rewritten = self._normalize_queries(
                data.get("queries", [])
            )

        except Exception:
            logger.exception(
                "Query Rewrite 失败，退化为原始查询"
            )
            rewritten = []

        # 原始查询必须保留，防止改写损失信息。
        all_queries = self._deduplicate(
            [query, *rewritten]
        )

        return QueryRewriteResult(
            original_query=query,
            rewritten_queries=all_queries[
                : self.max_queries
            ],
        )

    @staticmethod
    def _parse_json(content: str) -> dict:
        if content.startswith("```"):
            content = content.strip("`")
            content = content.removeprefix("json").strip()

        start = content.find("{")
        end = content.rfind("}")

        if start < 0 or end < start:
            raise ValueError("Query Rewrite 未返回 JSON")

        return json.loads(content[start : end + 1])

    @staticmethod
    def _normalize_queries(
        values: object,
    ) -> list[str]:
        if not isinstance(values, list):
            return []

        return [
            value.strip()
            for value in values
            if isinstance(value, str) and value.strip()
        ]

    @staticmethod
    def _deduplicate(
        queries: list[str],
    ) -> list[str]:
        output: list[str] = []
        seen: set[str] = set()

        for query in queries:
            normalized = query.strip()

            if not normalized:
                continue

            key = normalized.casefold()

            if key in seen:
                continue

            seen.add(key)
            output.append(normalized)

        return output