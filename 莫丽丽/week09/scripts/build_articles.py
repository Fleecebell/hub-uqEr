"""从 Week 7 数据构建完整篇章。运行库和课程标注分别写入。"""
import argparse
import json
from zipfile import ZipFile

from build_dataset import ROOT, SUFFIX, SOURCE_IDS, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    args = parser.parse_args()
    articles, labels = [], []
    seen = set()
    with ZipFile(args.archive) as archive:
        path, = [p for p in archive.namelist() if p.endswith(SUFFIX)]
        with archive.open(path) as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                awards = [e for e in row["events"] if e["type"] == "中标"]
                if not awards:
                    continue
                prefix = row["id"][:8]
                doc = "doc-" + prefix
                if prefix in SOURCE_IDS:
                    doc = f"notice-{SOURCE_IDS.index(prefix) + 1:02d}"
                if doc in seen:
                    raise ValueError(f"重复编号 {doc}")
                seen.add(doc)
                articles.append(dict(doc_id=doc, source_id=row["id"], title=row["title"],
                                     text=row["text"], source_start=0))
                spans = sorted({(a["start"], a["end"], a["text"]) for e in awards
                                for a in e["args"] if a["role"] == "中标金额"})
                if any(row["text"][a:b] != value for a, b, value in spans):
                    raise ValueError(f"标注与原文不符 {doc}")
                labels.append(dict(doc_id=doc, spans=spans))
    write_rows(ROOT / "data/articles.jsonl", articles)
    write_rows(ROOT / "data/article_labels.jsonl", labels)
    print(f"已构建 {len(articles)} 篇完整资料，{sum(bool(r['spans']) for r in labels)} 篇有金额标注。")


if __name__ == "__main__":
    main()
