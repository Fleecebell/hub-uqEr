from pathlib import Path
import json
from calculator import run

CASES = [
    ("计算 0.1 + 0.2", "0.3"),
    ("计算 825 - 379", "446"),
    ("计算 137 * 24", "3288"),
    ("计算 945 / 15", "63"),
    ("计算 42 / 0", "除数不能为零"),
    ("一盒有 137 支铅笔，24 盒共有多少支铅笔？", "3288"),
]

if __name__ == "__main__":
    folder = Path(__file__).parent / "results"
    folder.mkdir(exist_ok=True)
    for i, (question, expected) in enumerate(CASES, 1):
        trace = run(question)
        path = folder / f"case{i}.json"
        path.write_text(json.dumps(trace, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
        print(question, trace["messages"][2], trace["status"], trace["answer"], flush=True)
        if i <= 5:
            assert trace["answer"] == expected and trace["status"] == ("tool_error" if i == 5 else "verified")
        else:
            print("应用题诊断，预期答案", expected, "实际状态", trace["status"])
