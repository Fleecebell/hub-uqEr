"""
作业示例：用一套最小 harness 加载并使用自制的 study_notes 技能。

跑法（在 code/ 目录下）：
    python demo_skill_harness.py "帮我把这节课的上下文压缩整理成笔记，写清楚怎么理解"
    python demo_skill_harness.py "帮我把这节课的上下文压缩整理成笔记" --material ../week11_记忆与技能.pptx
    python demo_skill_harness.py "帮我对比一下太极股份和海康威视的营收"      # 不命中技能
    python demo_skill_harness.py "整理成笔记" --dry-run    # 只看会组装出什么，不调模型

它做的事就五步，和 service/app.py 里的真实链路一致：
    1) 常驻索引  registry.index_block()      —— 每个技能一行，每轮都发
    2) 触发匹配  registry.match(question)    —— 规则命中关键词
    3) 加载正文  registry.load(name)         —— 命中才付这 450 tokens
    4) 问材料    resolve_material()          —— 指代解析不成时，回头问用户「课在哪」
    5) 交给 harness.react.run_agent 跑一轮
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness.react import run_agent  # noqa: E402
from modes.function_call.runner import FunctionCallProvider  # noqa: E402
from skills import registry  # noqa: E402

CODE_ROOT = Path(__file__).resolve().parent
# 读入的材料正文上限（字符），防止把整本仓库塞进 system 把窗口撑爆
MAX_MATERIAL_CHARS = 12_000

# 问题里出现这些"指代词"，说明用户说的是「这节课/这个文件」但没给具体路径
DEICTIC_WORDS = ("这节课", "本节课", "这一课", "课的内容", "这个文件", "这份", "上面那节", "刚才那节", "上面那个")
# 用户是在要求「总结/整理」，而不是问一个具体数值
STUDY_WORDS = ("笔记", "总结", "整理", "学懂", "讲明白", "怎么理解", "自测", "复习", "知识点")


def resolve_material(path_text: str) -> tuple[Path, str]:
    """把路径解析成真实文件并读出正文。

    依次尝试：原样路径 → 相对 code/ → 相对项目根（code/ 的上一级）。
    找到返回 (文件路径, 正文)；**找不到抛 FileNotFoundError**——
    宁可让调用方直接报「路径不存在」，也不要让模型凭空编。
    """
    candidates = [Path(path_text)]
    if not Path(path_text).is_absolute():
        candidates = [CODE_ROOT / path_text, CODE_ROOT.parent / path_text, Path(path_text)]
    hit = next((p for p in candidates if p.exists()), None)
    if hit is None:
        raise FileNotFoundError(
            f"路径不存在：{path_text}\n"
            f"  已尝试： {', '.join(str(p) for p in candidates)}"
        )
    body = hit.read_text(encoding="utf-8", errors="replace").strip()
    if len(body) > MAX_MATERIAL_CHARS:
        body = body[:MAX_MATERIAL_CHARS] + "\n…（材料过长，已截断）"
    return hit, body


def needs_material(question: str) -> bool:
    """判断这句话是不是「在问材料、但没给路径」。

    命中条件：问题里既出现了指代（这节课/这个文件…）或学习意图（笔记/总结/学懂…），
    又没有出现任何看起来像文件路径的东西（带 / \\ 或扩展名）。
    """
    has_path = ("/" in question) or ("\\" in question) or (".md" in question) or (".txt" in question) or (".pptx" in question) or (".pdf" in question)
    return (not has_path) and (any(w in question for w in DEICTIC_WORDS)
                               or any(w in question for w in STUDY_WORDS))


def build_skills_prompt(question: str, hits: list[str], material: str = "") -> tuple[str, str]:
    """把「技能索引 + 命中技能正文 + 材料正文」拼成注入 system 的块。

    返回 (注入块, 材料标签)。material 为空时，材料块写“未提供”，让模型先问材料。
    """
    block = registry.index_block()
    material_label = ""

    if not hits:
        return block, ""

    if material:
        path, body = resolve_material(material)
        material_label = str(path)
        block += (
            f"\n\n【学习材料：{material_label}】\n{body}"
            "\n（以上材料来自项目文件，请只基于它回答，不要编造）"
        )
    else:
        block += ("\n\n【学习材料：未提供】\n"
                  "（用户的问题里没有给出可读的材料，请先用一句话问用户：\n"
                  " 「课/材料在哪个文件？请给出路径，例如 ../week11_记忆与技能.pptx 或 ARCHITECTURE.md。」\n"
                  " 再开始写笔记。不要凭猜测内容。）")

    block += "\n\n" + "\n\n".join(f"【技能正文：{n}】\n{registry.load(n)}" for n in hits)
    return block, material_label


def ask_material(question: str, candidates_md: list[str]) -> str:
    """未给路径时，交互式问用户要路径。

    候选 md 不是自动选——只是给用户例子的提示，真正用哪个由用户回答决定。
    输入空 / 输入 quit → 返回 ""，让 build_skills_prompt 走“未提供材料”分支。
    """
    print("\n[需要材料] 你提到了「这节课 / 这份材料」，但没说文件在哪。")
    print("  请输入材料的文件路径（例如 ../week11_记忆与技能.pptx 或 ARCHITECTURE.md）：")
    if candidates_md:
        print("  项目里的文档（供参考）：")
        for c in candidates_md[:8]:
            print(f"    - {c}")
    print("  （直接回车 = 不给材料，模型会先向你确认；输入 q 退出）")
    try:
        raw = input("  路径> ").strip()
    except EOFError:
        return ""
    if raw.lower() in ("q", "quit", "exit"):
        raise SystemExit(0)
    return raw


def find_project_docs() -> list[str]:
    """随便给几个候选路径做提示，不替用户做决定。"""
    cands = sorted(CODE_ROOT.glob("*.md"))
    return [str(p.relative_to(CODE_ROOT)).replace("\\", "/") for p in cands]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--material", default="",
                        help="材料文件（相对 code/、相对项目根或绝对路径），如 ARCHITECTURE.md")
    parser.add_argument("--dry-run", action="store_true", help="只打印组装结果，不调模型")
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()

    hits = registry.match(args.question)
    if not hits and any(w in args.question for w in STUDY_WORDS):
        # 口语兜底：只说「帮我总结一下这份材料」没带触发词也算学习问题
        hits = ["study_notes"]

    material = args.material.strip()
    if hits and not material and needs_material(args.question):
        # 用户提了「这节课」却没给路径 → 先问用户
        material = ask_material(args.question, find_project_docs())
        if not material:
            print("\n[提示] 未提供材料，模型会先向你确认材料在哪里。\n")

    try:
        skills_block, label = build_skills_prompt(args.question, hits, material)
    except FileNotFoundError as e:
        print(f"[路径不存在] {e}")
        return 2

    print(f"[命中技能] {hits or '无'}")
    print(f"[学习材料] {label or '未提供'}")
    print(f"[注入块] 共 {len(skills_block)} 字符\n")
    print(skills_block[:1200])
    print("...\n")

    if args.dry_run:
        return 0

    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        return 2

    def emit(ev: dict) -> None:
        t = ev.get("type")
        if t == "tool_start":
            print(f"  → 第 {ev['step']} 步 {ev['tool']} {ev.get('args')}")
        elif t == "step":
            s = ev["step"]
            print(f"    [{'OK ' if s['ok'] else 'ERR'}] {s['tool']} "
                  f"{(s['observation'] or '')[:120]}")

    traj = asyncio.run(run_agent(
        args.question,
        FunctionCallProvider(),
        max_steps=args.max_steps,
        emit=emit,
        skills_index=skills_block,
    ))
    print("\n[答案]\n" + traj.final_answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
