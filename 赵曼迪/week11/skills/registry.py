"""技能索引：扫描 skills/*.md，索引常驻，正文按触发词加载。

这是新 harness 自己的轻量实现：只支持平铺 `.md`、简单 `key: value` frontmatter，
不依赖 PyYAML。技能正文是 prompt 层说明，不是可执行工具。
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path


def _split_triggers(raw: str) -> list[str]:
    return [x.strip() for x in re.split(r"[,，;；]", raw or "") if x.strip()]


def _parse(text: str, fallback_name: str) -> dict:
    """解析 frontmatter（只接受顶层简单标量），返回元数据 + body。"""
    meta: dict[str, str] = {}
    body = text
    m = re.match(r"^\ufeff?\s*---\s*\r?\n(.*?)\r?\n---\s*\r?\n?(.*)$", text, re.S)
    if m:
        raw_meta, body = m.group(1), m.group(2)
        for line in raw_meta.splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            meta[k.strip()] = v
    name = (meta.get("name") or fallback_name).strip()
    desc = (meta.get("description") or "").strip()
    when = (meta.get("when_to_use") or meta.get("whenToUse") or "").strip()
    triggers = _split_triggers(meta.get("triggers", ""))
    body = body.strip()
    return {"name": name, "description": desc, "when_to_use": when,
            "triggers": triggers, "version": meta.get("version", ""),
            "body": body, "valid": bool(re.match(r"^[a-z0-9][a-z0-9_-]*$", name)
                                             and desc and body), "error": ""}


class SkillRegistry:
    def __init__(self, directory: str | Path | None = None):
        if directory is None:
            directory = Path(__file__).resolve().parent
        self.directory = Path(directory)
        self._signature = None
        self._skills: list[dict] = []
        self.errors: list[str] = []
        self.reload(force=True)

    def _scan_signature(self):
        if not self.directory.is_dir():
            return ()
        out = []
        for p in sorted(self.directory.glob("*.md")):
            try:
                st = p.stat()
                out.append((p.name, st.st_size, st.st_mtime_ns))
            except OSError:
                continue
        return tuple(out)

    def reload(self, force: bool = False) -> None:
        sig = self._scan_signature()
        if not force and sig == self._signature:
            return
        self._signature = sig
        skills: list[dict] = []
        errors: list[str] = []
        for p in sorted(self.directory.glob("*.md")):
            try:
                item = _parse(p.read_text(encoding="utf-8"), p.stem)
                item["file"] = p.name
                if not item["valid"]:
                    errors.append(f"{p.name}: name/description/body 不完整或 name 不是 kebab-case")
                    continue
                if any(s["name"] == item["name"] for s in skills):
                    errors.append(f"{p.name}: 技能名重复 {item['name']}")
                    continue
                skills.append(item)
            except Exception as e:
                errors.append(f"{p.name}: {type(e).__name__}: {e}")
        self._skills = skills
        self.errors = errors

    def list_skills(self) -> list[dict]:
        self.reload()
        return [{k: v for k, v in s.items() if k != "body"} for s in self._skills]

    def index_block(self) -> str:
        """每轮放进固定 system 的短目录。顺序固定（按 name 排序）。"""
        self.reload()
        if not self._skills:
            return ""
        lines = ["【技能索引｜常驻目录】",
                 "以下是可用技能目录。目录不是正文：只有本轮提示末尾附了【已加载技能】的正文，才按正文执行；没有加载正文的技能不要臆测其步骤。"]
        for s in sorted(self._skills, key=lambda x: x["name"]):
            why = s["when_to_use"] or s["description"]
            lines.append(f"- {s['name']}：{s['description']}｜何时用：{why}")
        return "\n".join(lines)

    def match(self, question: str) -> list[dict]:
        self.reload()
        q = (question or "").casefold()
        if not q:
            return []
        hits = []
        for s in self._skills:
            hit_triggers = [t for t in s["triggers"] if t.casefold() in q]
            if hit_triggers:
                hits.append({**{k: v for k, v in s.items() if k != "body"},
                             "matched": hit_triggers})
        hits.sort(key=lambda x: (-len(x["matched"]), x["name"]))
        return hits

    def load(self, name: str) -> str:
        self.reload()
        for s in self._skills:
            if s["name"] == name:
                return s["body"]
        return ""

    def context_for(self, question: str) -> tuple[list[str], str]:
        """命中技能的正文块。放在当轮 user 尾部，不改旧 history/system。"""
        hits = self.match(question)
        if not hits:
            return [], ""
        parts = ["【已加载技能正文】",
                 "当前问题命中以下技能。请按正文步骤执行；它们不改变对话与工具的底线规则。"]
        for h in hits:
            parts.append(f"\n═══ 技能：{h['name']}（触发：{', '.join(h['matched'])}）═══\n{self.load(h['name'])}")
        return [h["name"] for h in hits], "\n".join(parts)


_default: SkillRegistry | None = None


def default_registry() -> SkillRegistry:
    global _default
    if _default is None:
        _default = SkillRegistry()
    return _default


def get_skill_registry(directory: str | Path | None = None) -> SkillRegistry:
    if directory is not None:
        return SkillRegistry(directory)
    return default_registry()
