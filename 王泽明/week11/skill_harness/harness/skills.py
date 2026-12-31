"""扫描 skills/ 目录，解析 frontmatter，生成技能目录。"""
import sys
from pathlib import Path

import yaml

SKILLS_DIR = Path("skills")


def load_all():
    """
    扫描 skills/ 下每个子目录的 SKILL.md，返回 name、description 和路径
    """
    skills = []
    for path in sorted(SKILLS_DIR.glob("*/SKILL.md")):  # 遍历所有skill文件夹中的skill.md
        _, meta_text, _ = path.read_text(encoding="utf-8").split("---", 2)
        meta = yaml.safe_load(meta_text)
        skills.append({
            "name": meta["name"],
            "description": " ".join(str(meta["description"]).split()),
            "dir": path.parent,
        })
    return skills


def catalog():
    """
    获取可用skill列表
    """
    return "\n".join(f"- {s['name']}: {s['description']}" for s in load_all())


def load_skill(name):
    """返回某个技能的正文，前面加上该技能目录的绝对路径。"""
    for s in load_all():
        if s["name"] == name:
            path = s["dir"] / "SKILL.md"
            _, _, body = path.read_text(encoding="utf-8").split("---", 2)
            return (
                f"技能目录: {s['dir'].resolve()}\n"
                f"文中 <技能目录> 指的就是这个路径。\n\n"
                f"{body.strip()}"
            )
    return f"没有名为 {name} 的技能，可用: {[s['name'] for s in load_all()]}"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    print(catalog())
