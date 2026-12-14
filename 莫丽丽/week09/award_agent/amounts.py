"""在原文里定位明确的人民币中标金额，并保留原始字符位置。"""

import re
from dataclasses import dataclass
from decimal import Decimal, localcontext

FULLWIDTH = str.maketrans("０１２３４５６７８９．，：　", "0123456789.,: ")
NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3}){1,5}|[0-9]{1,18})(?:\.[0-9]{1,12})?"
MULTIPLIER = {"元": 1, "万元": 10_000, "亿元": 100_000_000}
MONEY = rf"(?:人民币[ \t]*)?(?P<number>{NUMBER})[ \t]*(?P<unit>亿元|万元|元)(?:人民币)?"
CLAIM = re.compile(MONEY)

AWARD = re.compile(
    rf"(?<!预)(?<!拟)(?<!未)(?<!预计)(?<!有望)(?<!计划)"
    rf"中标(?:总造价|合同价|总金额|总价|金额总计|金额|价格|价|总额)?"
    rf"(?:[（(]含税[）)])?"
    rf"[ \t:]*(?P<qualifier>约为|约|为|达)?[ \t:]*"
    rf"(?:[零壹贰叁肆伍陆柒捌玖拾佰仟万亿圆元角分整]+[（(]￥?)?(?P<amount>{MONEY})"
)
NON_SINGLE = re.compile(r"\s*(?:[-~～—–至到－](?=\s*[0-9])|以上|以下|起步|[/／]|每年|每吨|美元|港元|港币|欧元)")
TENTATIVE = re.compile(
    r"(?:预中标|拟中标|未中标|有望中标|预计中标|中标候选人|预计中标金额)"
)


def _yuan(match: re.Match) -> Decimal:
    # Allow large numbers and long decimal fractions without losing precision.
    with localcontext() as context:
        context.prec = 40
        return Decimal(match["number"].replace(",", "")) * MULTIPLIER[match["unit"]]


def parse_claim(text: str) -> Decimal:
    match = CLAIM.fullmatch(text.translate(FULLWIDTH).strip())
    if not match:
        raise ValueError("请输入单个人民币数值和单位，例如 546.8亿元、5468000万元或 5000元。")
    return _yuan(match)


def format_yuan(value: Decimal) -> str:
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


@dataclass(frozen=True)
class Evidence:
    original_amount: str
    amount_yuan: Decimal
    approximate: bool
    excerpt: str
    start: int
    end: int
    amount_start: int
    amount_end: int

    def as_data(self, source_start: int) -> dict:
        return {
            "original_amount": self.original_amount,
            "amount_yuan": format_yuan(self.amount_yuan),
            "approximate": self.approximate,
            "excerpt": self.excerpt,
            "span": [self.start, self.end],
            "amount_span": [self.amount_start, self.amount_end],
            "source_span": [source_start + self.start, source_start + self.end],
        }


def collect_evidence(text: str) -> list[Evidence]:
    """保留不同金额。数组为空时，调用方应表示缺少可核对的证据。"""
    normalized = text.translate(FULLWIDTH)
    # 表格式公告常把中标单位和总金额分别列在相邻两行。等长替换保持证据偏移。
    table = re.compile(r"(?m)^中标(?:人|单位):[^\r\n。]{1,80}\r?\n[ \t]*(?P<label>总金额)(?=:)")
    chars = list(normalized)
    for match in table.finditer(normalized):
        pos = match.start("label")
        chars[pos:pos + 3] = "中标价"
    normalized = "".join(chars)
    found = {}
    headline = {}
    first_line = re.match(r"\s*原标题:[^\r\n]*[\r\n]+", normalized)
    for clause in re.finditer(r"[^。！？；\n\r]+", normalized):
        if TENTATIVE.search(clause.group()):
            continue
        for match in AWARD.finditer(normalized, clause.start(), clause.end()):
            if NON_SINGLE.match(normalized, match.end(), clause.end()):
                continue
            amount_start, amount_end = match.span("amount")
            last_comma = text.rfind("，", clause.start(), match.start())
            next_comma = text.find("，", match.end(), clause.end())
            quote_start = max(clause.start(), last_comma + 1, match.start() - 30)
            quote_end = min(clause.end(), match.end() + 28)
            if next_comma >= 0:
                quote_end = min(quote_end, next_comma)
            value = _yuan(match)
            evidence = Evidence(
                original_amount=text[amount_start:amount_end],
                amount_yuan=value,
                approximate="约" in (match["qualifier"] or ""),
                excerpt=text[quote_start:quote_end],
                start=quote_start,
                end=quote_end,
                amount_start=amount_start,
                amount_end=amount_end,
            )
            target = headline if first_line and match.start() < first_line.end() else found
            if value not in target or (target[value].approximate and not evidence.approximate):
                target[value] = evidence
    return list((found or headline).values())
