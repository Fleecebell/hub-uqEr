import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ALLOWED_WRITE_DIRS = [PROJECT_ROOT / "workspace"]


def calculator(expression):
    return str(eval(expression))


def read_file(path):
    return Path(path).read_text(encoding="utf-8")


def write_file(path, content, mode="append"):
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p = p.resolve()
    allowed = [d.resolve() for d in ALLOWED_WRITE_DIRS]
    if not any(p.is_relative_to(d) for d in allowed):
        raise PermissionError(
            f"写入被拒绝: {p} 不在白名单内，只允许写入 "
            + "、".join(str(d) for d in allowed)
        )
    p.parent.mkdir(parents=True, exist_ok=True)
    if mode == "overwrite":
        if p.exists():
            p.with_suffix(p.suffix + ".bak").write_text(
                p.read_text(encoding="utf-8"), encoding="utf-8"
            )
        p.write_text(content, encoding="utf-8")
        return f"已覆盖写入 {p}（{len(content)} 字符）"
    prefix = "\n" if p.exists() and p.stat().st_size > 0 else ""
    with p.open("a", encoding="utf-8") as f:
        f.write(prefix + content.rstrip("\n") + "\n")
    return f"已追加到 {p}（{len(content)} 字符）"


def web_search(query, max_results=5):
    url = "https://cn.bing.com/search?" + urllib.parse.urlencode(
        {"q": query, "format": "rss"}
    )
    with urllib.request.urlopen(url, timeout=15) as resp:
        body = resp.read()
    # 解析 RSS，每个 <item> 是一条搜索结果
    root = ET.fromstring(body)
    items = root.findall(".//item")[:max_results]
    # 每条结果格式化为：编号. 标题 / 链接 / 摘要
    lines = []
    for i, item in enumerate(items, 1):
        lines.append(
            f"{i}. {item.findtext('title')}\n{item.findtext('link')}\n{item.findtext('description')}"
        )
    return "\n".join(lines)


TOOL_FUNCTIONS = {
    "calculator": calculator,
    "read_file": read_file,
    "write_file": write_file,
    "web_search": web_search,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算算术表达式",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "表达式"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取文本文件",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "写入 workspace 目录下的文本文件",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "content": {"type": "string", "description": "内容"},
                    "mode": {
                        "type": "string",
                        "enum": ["append", "overwrite"],
                        "description": "append 追加；overwrite 覆盖并备份 .bak",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "联网搜索，返回若干条网页结果的标题、链接和摘要",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                    "max_results": {"type": "integer", "description": "返回条数，默认 5"},
                },
                "required": ["query"],
            },
        },
    },
]
