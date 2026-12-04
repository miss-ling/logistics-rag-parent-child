from __future__ import annotations

import re


HUMAN_HANDOFF_ANSWER = (
    "当前页面尚未接入实时人工坐席，无法直接完成转接，也不会把您的问题"
    "自动转给真人客服。请继续描述具体的物流问题，我可以按平台规则协助"
    "查询；如需真人处理，请通过平台正式公布的人工客服入口联系。"
)

_HANDOFF_PATTERNS = (
    re.compile(r"转\s*人工"),
    re.compile(r"人工\s*(?:客服|服务|坐席)"),
    re.compile(r"真人\s*(?:客服|坐席)"),
    re.compile(r"(?:找|要|接|联系)\s*人工"),
)


def is_human_handoff_request(text: str) -> bool:
    compact = re.sub(r"\s+", "", text or "")
    return any(pattern.search(compact) for pattern in _HANDOFF_PATTERNS)
