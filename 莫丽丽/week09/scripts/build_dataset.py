"""从课程合并.zip 中重建项目使用的 30 条历史样本。"""

import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SUFFIX = "/data/processed/dev_docs.jsonl"
# 人工选定以中标金额（而非预算、估算价等）措辞明确的篇章。
SOURCE_IDS = """
2c22ff09 5c0c5577 630bfd71 10ddc565 17ad28d6 218ccace
77efcfbf 37002d4e 0439d899 3d7f317f 42e80a15 912fe7aa
bc3ea403 d1a4e886 fd1846e0 6c3fe90d 0ef3cafe 5a16f13e
e5e2aa08 267066d4 27ae3122 2039274d 79a24e64 5de9829c
391952b8 d18e6d7c 35dcc870 0486113b 69ec437c f1cb7078
""".split()
BREAKS = re.compile(r"[。！？；\r\n]+")


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def pick_amount(row: dict) -> dict:
    amounts = [
        arg for event in row["events"] if event["type"] == "中标"
        for arg in event["args"] if arg["role"] == "中标金额"
    ]
    if len(amounts) != 1:
        raise ValueError(f"课程数据版本与选样规则不匹配：{row['id']}")
    return amounts[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="课程合并.zip")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        paths = [name for name in archive.namelist() if name.endswith(SUFFIX)]
        if len(paths) != 1:
            parser.error(f"课程包内需要恰好一个 {SUFFIX}")
        with archive.open(paths[0]) as source:
            raw = {}
            for line in source:
                if line.strip():
                    row = json.loads(line)
                    prefix = row["id"][:8]
                    if prefix in SOURCE_IDS:
                        if prefix in raw:
                            raise ValueError(f"资料 ID 前缀冲突：{prefix}")
                        raw[prefix] = row

    notices, gold = [], []
    for i, key in enumerate(SOURCE_IDS, 1):
        row = raw[key]
        amount = pick_amount(row)
        start, end = amount["start"], amount["end"]
        text = row["text"]
        if text[start:end] != amount["text"]:
            raise ValueError(f"原文和标注位置不一致：{row['id']}")
        breaks = list(BREAKS.finditer(text))
        excerpt_start = max((m.end() for m in breaks if m.end() <= start), default=0)
        excerpt_end = next((m.end() for m in breaks if m.start() >= end), len(text))
        while text[excerpt_end - 1] in "\r\n":
            excerpt_end -= 1
        doc_id = f"notice-{i:02d}"
        notices.append(
            {
                "doc_id": doc_id, "source_id": row["id"], "title": row["title"],
                "text": text[excerpt_start:excerpt_end], "source_start": excerpt_start,
            }
        )
        gold.append(
            {"doc_id": doc_id, "expected_amount": amount["text"], "amount_source_span": [start, end]}
        )
    write_rows(ROOT / "data" / "notices.jsonl", notices)
    write_rows(ROOT / "data" / "gold.jsonl", gold)
    print(f"已重建 {len(notices)} 条样本及其核对标注。")


if __name__ == "__main__":
    main()
