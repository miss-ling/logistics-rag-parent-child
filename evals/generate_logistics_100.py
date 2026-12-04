from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "src" / "boeing_rag" / "data" / "uploads" / "logistics.pdf"
OUTPUT_PATH = PROJECT_ROOT / "evals" / "data" / "logistics_100.jsonl"


BASE_CASES = [
    {
        "question": "普通商品付款后多久发货？",
        "ground_truth": "普通商品通常在付款后48小时内发货；预售、定制和生鲜商品以商品页面标注的发货时间为准。",
        "reference_context": (
            "下单后多久发货：普通商品通常在付款后 48 小时内发货。"
            "预售、定制和生鲜商品以商品页面标注的发货时间为准。"
        ),
        "page": 1,
        "section": "下单后多久发货",
        "category": "发货时效",
    },
    {
        "question": "包裹揽收后物流多久不更新可以发起催办？",
        "ground_truth": "包裹揽收后超过48小时没有新的物流轨迹，可以通过订单详情页发起物流催办；节假日、极端天气或交通管制可能造成延迟。",
        "reference_context": (
            "物流信息长时间没有更新：包裹揽收后超过 48 小时没有新的物流轨迹，"
            "可通过订单详情页发起物流催办。遇到节假日、极端天气或交通管制时，"
            "物流时效可能延迟。"
        ),
        "page": 1,
        "section": "物流信息长时间没有更新",
        "category": "物流催办",
    },
    {
        "question": "订单出库后还能修改收货地址吗？",
        "ground_truth": "订单未出库时可以联系平台客服申请修改；已出库后需要承运快递确认是否支持转寄，转寄可能产生额外费用并延长配送时间。",
        "reference_context": (
            "修改收货地址：订单未出库时，可以联系平台客服申请修改。"
            "订单已出库后，需要由承运快递确认是否支持转寄。"
            "转寄可能产生额外费用并延长配送时间。"
        ),
        "page": 1,
        "section": "修改收货地址",
        "category": "地址修改",
    },
    {
        "question": "包裹显示已签收但实际没有收到应该怎么办？",
        "ground_truth": "先检查门卫、快递柜、驿站或家人代收情况；仍未找到时，在订单详情页选择“已签收未收到”，由平台联系承运商核查。",
        "reference_context": (
            "包裹显示签收但没有收到：用户应先检查门卫、快递柜、驿站或家人代收情况。"
            "仍未找到时，应在订单详情页选择“已签收未收到”，平台将联系承运商核查。"
        ),
        "page": 1,
        "section": "包裹显示签收但没有收到",
        "category": "签收异常",
    },
    {
        "question": "哪些情况会导致派送失败？",
        "ground_truth": "派送失败通常由电话无人接听、地址不完整、超出配送范围或交通限制导致；用户应及时联系快递员或在订单页面补充地址信息。",
        "reference_context": (
            "派送失败：派送失败通常由电话无人接听、地址不完整、超出配送范围或交通限制导致。"
            "用户应及时联系快递员或在订单页面补充地址信息。"
        ),
        "page": 1,
        "section": "派送失败",
        "category": "派送异常",
    },
    {
        "question": "包裹丢失后申请理赔需要哪些材料？",
        "ground_truth": "物流轨迹超过规定核查周期仍无法确认位置且承运商确认丢失后可以申请丢件理赔，材料包括订单编号、物流单号、商品价值证明和承运商异常证明。",
        "reference_context": (
            "包裹丢失：物流轨迹超过规定核查周期仍无法确认包裹位置，且承运商确认丢失的，"
            "可以发起丢件理赔。申请材料包括订单编号、物流单号、商品价值证明和承运商异常证明。"
        ),
        "page": 1,
        "section": "包裹丢失",
        "category": "丢件理赔",
    },
    {
        "question": "收到的包裹破损应该如何处理？",
        "ground_truth": "签收时发现外包装明显破损应优先拒收，并拍摄外包装、面单和商品破损照片；已经签收的应尽快提交清晰照片或开箱视频，平台根据商品价值、责任认定和实际损失审核。",
        "reference_context": (
            "包裹破损：签收时发现外包装明显破损，应优先拒收并拍摄外包装、面单和商品破损照片。"
            "已经签收的，应在发现破损后尽快提交清晰照片或开箱视频。"
            "平台根据商品价值、责任认定和实际损失进行审核。"
        ),
        "page": 2,
        "section": "包裹破损",
        "category": "破损理赔",
    },
    {
        "question": "包裹少件需要提供哪些证明？",
        "ground_truth": "应提供外包装照片、物流面单、包裹重量信息和开箱视频，平台核实出库记录与物流重量后处理。",
        "reference_context": (
            "商品少件：用户应提供外包装照片、物流面单、包裹重量信息和开箱视频。"
            "平台核实出库记录与物流重量后进行处理。"
        ),
        "page": 2,
        "section": "商品少件",
        "category": "少件理赔",
    },
    {
        "question": "客服可以在审核前承诺具体理赔金额吗？",
        "ground_truth": "不可以。理赔金额和责任认定以订单实际支付金额、商品价值证明、承运合同及审核结论为准，客服不得在审核前承诺具体赔付金额。",
        "reference_context": (
            "理赔限制：理赔金额和责任认定以订单实际支付金额、商品价值证明、"
            "承运合同及审核结论为准。客服不得在审核前承诺具体赔付金额。"
        ),
        "page": 2,
        "section": "理赔限制",
        "category": "理赔规则",
    },
    {
        "question": "包裹已揽收但没有运输轨迹应该怎么处理？",
        "ground_truth": "揽收后超过24小时没有运输轨迹可以发起物流催查；超过48小时仍无更新时，平台应联系承运商核实是否漏扫或遗失。",
        "reference_context": (
            "已揽收但没有运输轨迹：揽收后超过 24 小时没有运输轨迹，可以发起物流催查。"
            "超过 48 小时仍无更新时，平台应联系承运商核实是否漏扫或遗失。"
        ),
        "page": 2,
        "section": "已揽收但没有运输轨迹",
        "category": "物流催查",
    },
    {
        "question": "物流停留在同一节点多久可以按停滞处理？",
        "ground_truth": "运输途中超过48小时停留在同一节点，可按物流停滞处理；偏远地区、节假日和极端天气除外。",
        "reference_context": (
            "物流停滞：运输途中超过 48 小时停留在同一节点，可按物流停滞处理。"
            "偏远地区、节假日和极端天气除外。"
        ),
        "page": 2,
        "section": "物流停滞",
        "category": "物流停滞",
    },
    {
        "question": "已签收未收到且无法提供有效签收凭证会怎样？",
        "ground_truth": "先核查快递柜、驿站、门卫和家人代收；仍未找到时申请签收凭证核验，无法提供有效签收凭证的进入异常责任核查。",
        "reference_context": (
            "已签收未收到：先核查快递柜、驿站、门卫和家人代收。"
            "仍未找到时，申请签收凭证核验。无法提供有效签收凭证的，进入异常责任核查。"
        ),
        "page": 2,
        "section": "已签收未收到",
        "category": "签收异常",
    },
    {
        "question": "包裹被错误投递到其他地址应该怎么办？",
        "ground_truth": "不建议用户自行联系陌生收件人，应由平台或承运商安排追回和重新派送。",
        "reference_context": (
            "错误投递：包裹被投递到错误地址时，不建议用户自行联系陌生收件人。"
            "应由平台或承运商安排追回和重新派送。"
        ),
        "page": 2,
        "section": "错误投递",
        "category": "错误投递",
    },
    {
        "question": "哪些原因可能导致包裹退回？",
        "ground_truth": "地址错误、电话无法联系、拒收、超过驿站保管期都可能导致包裹退回；退回后是否重新发货及运费承担以退回原因和平台规则为准。",
        "reference_context": (
            "包裹退回：地址错误、电话无法联系、拒收、超过驿站保管期都可能导致包裹退回。"
            "退回后是否重新发货及运费承担，以退回原因和平台规则为准。"
        ),
        "page": 2,
        "section": "包裹退回",
        "category": "退回规则",
    },
    {
        "question": "七天无理由退货需要满足什么条件？",
        "ground_truth": "商品应保持商品完好、附件齐全且不影响二次销售；退货运费根据商品规则、会员权益和运费险状态确定。",
        "reference_context": (
            "七天无理由退货：符合七天无理由条件的商品，应保持商品完好、附件齐全且不影响二次销售。"
            "退货运费根据商品规则、会员权益和运费险状态确定。"
        ),
        "page": 3,
        "section": "七天无理由退货",
        "category": "退货规则",
    },
    {
        "question": "质量问题退货的运费由谁承担？",
        "ground_truth": "因商品质量问题退货，经审核确认后，由责任方承担合理退货运费。",
        "reference_context": (
            "质量问题退货：因商品质量问题退货，经审核确认后，由责任方承担合理退货运费。"
        ),
        "page": 3,
        "section": "质量问题退货",
        "category": "退货规则",
    },
    {
        "question": "物流破损退货需要提交什么材料？",
        "ground_truth": "签收时发现物流破损应优先拒收；已签收的应提交外包装、面单、商品破损照片或开箱视频。",
        "reference_context": (
            "物流破损退货：签收时发现物流破损，应优先拒收。"
            "已签收的，应提交外包装、面单、商品破损照片或开箱视频。"
        ),
        "page": 3,
        "section": "物流破损退货",
        "category": "退货规则",
    },
    {
        "question": "换货申请审核通过后的流程是什么？",
        "ground_truth": "换货申请审核通过后，用户按页面提供的地址寄回商品，仓库验收完成后安排新商品发出。",
        "reference_context": (
            "换货物流：换货申请审核通过后，用户按页面提供的地址寄回商品。"
            "仓库验收完成后安排新商品发出。"
        ),
        "page": 3,
        "section": "换货物流",
        "category": "换货规则",
    },
    {
        "question": "运费险一定能赔付全部退货运费吗？",
        "ground_truth": "不一定。运费险赔付金额根据保险规则、寄件地址和收件地址计算，不一定等于实际支付的全部运费。",
        "reference_context": (
            "运费险：运费险赔付金额根据保险规则、寄件地址和收件地址计算，"
            "不一定等于实际支付的全部运费。"
        ),
        "page": 3,
        "section": "运费险",
        "category": "运费险",
    },
    {
        "question": "预售商品是否适用普通商品48小时发货规则？",
        "ground_truth": "不适用。预售商品以商品页面标注的发货时间为准，普通商品的48小时规则不适用。",
        "reference_context": (
            "普通商品通常在付款后 48 小时内发货。"
            "预售、定制和生鲜商品以商品页面标注的发货时间为准。"
        ),
        "page": 1,
        "section": "下单后多久发货",
        "category": "发货时效",
    },
]


QUESTION_TEMPLATES = (
    lambda question: f"请问，{question}",
    lambda question: f"我想咨询一下，{question}",
    lambda question: f"麻烦帮我看一下，{question}",
    lambda question: f"遇到这种情况时，{question}",
    lambda question: f"根据物流规则，{question}",
)


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text)


def load_pages() -> dict[int, str]:
    with pymupdf.open(PDF_PATH) as document:
        return {
            index: page.get_text("text")
            for index, page in enumerate(document, start=1)
        }


def main() -> None:
    pages = load_pages()
    normalized_pages = {
        page: normalize(text)
        for page, text in pages.items()
    }

    for case in BASE_CASES:
        source_text = case["reference_context"].split("：", 1)[-1]
        if normalize(source_text) not in normalized_pages[case["page"]]:
            raise ValueError(
                f"Reference context is not in page {case['page']}: "
                f"{case['section']}"
            )

    records = []
    sequence = 1
    for case in BASE_CASES:
        for template in QUESTION_TEMPLATES:
            records.append(
                {
                    "id": f"logistics-{sequence:03d}",
                    "question": template(case["question"]),
                    "ground_truth": case["ground_truth"],
                    "reference_context": case["reference_context"],
                    "expected_page": case["page"],
                    "expected_section": case["section"],
                    "category": case["category"],
                    "filters": {"file_name": "logistics.pdf"},
                    "top_k": 4,
                }
            )
            sequence += 1

    assert len(records) == 100
    assert len({record["question"] for record in records}) == 100

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    print(f"Generated {len(records)} cases: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
