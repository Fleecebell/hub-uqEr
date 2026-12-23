from pathlib import Path
import json
from agent import ask, render

questions = ["珠穆朗玛峰位于哪两个国家的边界？",
             "Who developed the Python programming language?",
             "论文 Deep Residual Learning for Image Recognition 的 DOI 是什么？"]
if __name__ == "__main__":
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    for i, question in enumerate(questions, 1):
        trace = ask(question)
        (out / f"case{i}.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
        print(question, trace["events"], render(trace), sep="\n", flush=True)
