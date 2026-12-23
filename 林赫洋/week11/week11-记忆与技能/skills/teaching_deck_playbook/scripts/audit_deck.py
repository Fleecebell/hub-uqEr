"""
audit_deck.py — 在做事后，用机器查三类「眼睛容易漏掉」的版面问题。

为什么需要它：
    形状超出画布、文字撑破自己的文本框、两块内容互相压住——这三类问题在
    缩略图里几乎看不出来，导出成图后也常被忽略，但放到投影上非常明显。
    它们的共同点是**生成时不报错**，所以只能事后查。

两种模式：
    python audit_deck.py deck.pptx          查成品：出界 / 文字溢出 / 相互遮挡
    python audit_deck.py section1.js --src  查源码：出界 / 退化形状 / 表宽不符

局限（务必知道）：
    · 文字溢出是**估算**：按字号猜字宽与行高，单行小字常被估成两行，会有误报。
      报出来的一律先去渲染图上确认，图上没问题就记为误报。
    · 遮挡按「两个文本框的矩形相交面积」算，**框相交不等于字相交**
      （文字没占满自己的框很常见），所以遮挡类误报最多，务必看图。
    · 源码模式只解析写死的数字字面量（x: 1.2）；带变量的（x: x + 0.2）会跳过，
      所以「源码干净」不等于「版本干净」，成品模式仍要跑。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

EMU_PER_INCH = 914400
SLIDE_W, SLIDE_H = 10.0, 5.625      # 16:9 标准画布（英寸）

CJK_RATIO, ASCII_RATIO = 1.0, 0.56  # 字宽相对字号的系数
LINE_H_RATIO = 1.35                 # 行高相对字号的系数
PAD = 0.1                           # 文本框左右内边距合计（英寸，粗略）


# ---------------------------------------------------------------- 成品 PPTX

def _inches(v) -> float:
    return (v or 0) / EMU_PER_INCH


def _text_size(para) -> float:
    """取段落里第一个有字号的 run；都没有就按 18pt 兜底。"""
    for run in para.runs:
        if run.font.size is not None:
            return run.font.size.pt
    return 18.0


def _est_needed_height(shape) -> tuple[float, list[str]]:
    """估算文字需要的高度，返回（英寸，几行原文的样本）。"""
    tf = shape.text_frame
    box_w = max(_inches(shape.width) - PAD, 0.2)
    total = 0.0
    samples: list[str] = []
    for para in tf.paragraphs:
        text = "".join(run.text or "" for run in para.runs)
        if not text.strip():
            total += 6 / 72
            continue
        pt = _text_size(para)
        unit = pt / 72.0
        width = sum(unit * (CJK_RATIO if ord(ch) > 127 else ASCII_RATIO) for ch in text)
        lines = max(1, int(width / box_w) + (1 if width % box_w else 0))
        total += lines * unit * LINE_H_RATIO
        samples.append(text[:28])
    return total, samples


def audit_pptx(path: Path) -> list[str]:
    from pptx import Presentation

    prs = Presentation(str(path))
    issues: list[str] = []
    tol = 0.02

    for idx, slide in enumerate(prs.slides, 1):
        boxes = []
        for shp in slide.shapes:
            x, y = _inches(shp.left), _inches(shp.top)
            w, h = _inches(shp.width), _inches(shp.height)
            if w <= 0 or h <= 0:
                continue

            # 1) 出界
            if x + w > SLIDE_W + tol or y + h > SLIDE_H + tol or x < -tol or y < -tol:
                issues.append(
                    f"第 {idx} 页 出界：({x:.2f},{y:.2f}) 尺寸 {w:.2f}×{h:.2f} → 右下角 "
                    f"({x + w:.2f},{y + h:.2f}) 超出 {SLIDE_W}×{SLIDE_H}"
                )

            # 2) 文字溢出自己的框
            if shp.has_text_frame and (shp.text_frame.text or "").strip():
                need, samples = _est_needed_height(shp)
                if need > h * 1.25 and need - h > 0.05:
                    issues.append(
                        f"第 {idx} 页 文字可能溢出：需约 {need:.2f}\" / 框高 {h:.2f}\""
                        f"（{need / max(h, .01):.2f}×）「{samples[0] if samples else ''}」"
                    )
                boxes.append((x, y, w, h, (shp.text_frame.text or "").strip()[:20]))

        # 3) 相互遮挡（只比带文字的形状；小的压住大的才算问题）
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ax, ay, aw, ah, at = boxes[i]
                bx, by, bw, bh, bt = boxes[j]
                ox = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
                oy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
                if ox <= 0 or oy <= 0:
                    continue
                inter = ox * oy
                small = min(aw * ah, bw * bh)
                if small > 0 and inter / small > 0.15:
                    issues.append(
                        f"第 {idx} 页 框相交 {inter / small:.0%}：「{at}」×「{bt}」"
                        f"（框相交不代表字相交，看图确认）"
                    )
    return issues


# ---------------------------------------------------------------- 源码 JS

NUM = r"-?\d+(?:\.\d+)?"
CALL_HEAD = re.compile(r"(?<![A-Za-z0-9_])(addText|addShape|addTable|addImage)\s*\(")
KV = re.compile(rf"(?<![\w.])(x|y|w|h)\s*:\s*({NUM})")
COLW = re.compile(rf"colW\s*:\s*\[([^\]]*)\]")


def _calls(src: str):
    """按括号配平切出每个 add*(...) 的实参文本，跳过字符串里的括号。"""
    for m in CALL_HEAD.finditer(src):
        i = m.end()                      # 指向 '(' 之后
        depth, quote = 1, None
        start = i
        while i < len(src) and depth:
            ch = src[i]
            if quote:
                if ch == quote and src[i - 1] != "\\":
                    quote = None
            elif ch in "\"'`":
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        yield m.group(1), src[start:i - 1], src[: m.start()].count("\n") + 1


def _strip_nested(body: str) -> str:
    """去掉 { ... } 这类嵌套块（fill / line / options），只留顶层键值。"""
    prev = None
    while prev != body:
        prev = body
        body = re.sub(r"[\w.]+\s*:\s*\{[^{}]*\}", "", body)
    return body


def audit_js(path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    issues: list[str] = []

    for kind, body, line in _calls(src):
        flat = _strip_nested(body)
        vals = {k: float(v) for k, v in KV.findall(flat)}

        # 负宽高：只要 w/h 是写死的负数就得报，不要求 x/y 也是数字
        # （x 常写成 Math.min(...) 这类表达式，但那是合法的）
        if vals.get("w", 0) < 0 or vals.get("h", 0) < 0:
            issues.append(
                f"第 {line} 行 退化形状：w={vals.get('w')} h={vals.get('h')}"
                "（负宽高会让整个文件打不开）"
            )
        elif {"x", "y", "w", "h"} <= vals.keys():
            x, y, w, h = vals["x"], vals["y"], vals["w"], vals["h"]
            if x + w > SLIDE_W + 0.02 or y + h > SLIDE_H + 0.02:
                issues.append(
                    f"第 {line} 行 出界：{kind} 右下角 ({x + w:.2f},{y + h:.2f})"
                    f" 超出 {SLIDE_W}×{SLIDE_H}"
                )

        # 表宽：colW 之和必须等于同一调用里的 w（w 可能写在 colW 之前，取最近的）
        cm = COLW.search(flat)
        if cm:
            nums = [float(v) for v in re.findall(NUM, cm.group(1))]
            tw = None
            for tw in re.finditer(rf"(?<![\w.])(?:w|width)\s*:\s*({NUM})", flat[: cm.start()]):
                pass
            if len(nums) >= 2 and tw:
                total, tbl = sum(nums), float(tw.group(1))
                if abs(total - tbl) > 0.06:
                    issues.append(
                        f"第 {line} 行 表宽不符：colW 合计 {total:.2f}\" ≠ 表宽 {tbl:.2f}\""
                    )
    return issues


# ---------------------------------------------------------------- 入口

def main() -> None:
    ap = argparse.ArgumentParser(description="查 PPTX / 源码的版面硬问题")
    ap.add_argument("path", help="deck.pptx 或 section*.js")
    ap.add_argument("--src", action="store_true", help="按源码模式解析 JS")
    args = ap.parse_args()

    p = Path(args.path)
    if not p.exists():
        print(f"找不到文件：{p}")
        sys.exit(1)

    issues = audit_js(p) if args.src else audit_pptx(p)
    if not issues:
        print(f"{p.name}：未发现机械问题（文字溢出是估算，仍需看图确认）")
        return

    print(f"{p.name}：{len(issues)} 处")
    for s in issues:
        print("  -", s)
    print("\n处理规则：逐条去渲染图上确认；图上没问题 = 误报，"
          "不要为了「让脚本变绿」去改本来正常的版式。")


if __name__ == "__main__":
    main()

