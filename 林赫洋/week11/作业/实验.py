r"""用法：复制这一行就能跑，自动打开带问答的手册。
D:\Miniconda3\envs\py312\python.exe -B "D:\AI Program\hub-uqEr\林赫洋\week11\作业\实验.py"
加 --eval 复测，加 --no-open 只启动服务。全程本地运行。
"""
import argparse
from functools import lru_cache
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from threading import Lock
import time
from urllib.request import urlopen
import webbrowser

try:
    import numpy as np
    import yaml
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import accuracy_score, f1_score
except ImportError as exc:
    raise SystemExit(r"请用 D:\Miniconda3\envs\py312\python.exe 实验.py" + f"\n缺少依赖 {exc.name}")

ROOT = Path(__file__).resolve().parent
BOOK = ROOT.parents[1] / "DevBase" / "course-data.zip"
MODEL = ROOT.parents[1] / "week09/作业/models/Qwen2.5-0.5B-Instruct"
SAMPLE = ROOT / "data/手册节选.json"
CACHE = ROOT / "outputs/手册索引.json"
STAMP = str(BOOK.stat().st_mtime_ns) if BOOK.exists() else "sample"
TABS = ["课程讲解", "作业拆解", "读懂脚本", "自测与面试", "资料"]


# 第一层只读文件头。正文在收到来自“问手册”的问题后才加载。
def catalog():
    skills = {}
    for path in ROOT.glob("*/SKILL.md"):
        with path.open(encoding="utf-8-sig") as file:
            if next(file, "").strip() != "---":
                continue
            lines = []
            for line in file:
                if line.strip() == "---":
                    break
                lines.append(line)
        meta = yaml.safe_load("".join(lines))
        skills[meta["metadata"]["entry"]] = (meta["name"], meta["description"], path)
    return skills


def read_skill(path):
    body = path.read_text(encoding="utf-8-sig").split("\n---\n", 1)[1].strip()
    prompt, settings = body.split("```json", 1)
    return prompt.strip(), json.loads(settings.split("```", 1)[0])


def location(route):
    lesson, tab, _ = route.split("/")
    n = int(lesson)
    course = "项目面试" if n == 13 else f"第 {n:02} 课"
    week = f" · week{n-2:02}" if 3 <= n <= 12 else ""
    return course + week + (" · " + TABS[int(tab)] if n < 13 else "")


def scope(query):
    # “第八周”和“第八课”指向不同位置，不能只拿数字搜索。
    query = re.sub(r"请问|我想知道|帮我找一下|手册里|(?:在)?哪(?:一|几)?(?:节课|周|课|节|里|儿)|"
                   r"第几[课周]|讲(?:了|过|到)|怎么找|在哪[？?]?$", " ", query)
    match = re.search(r"week\s*(\d+)|第?\s*(\d+|十[一二]?|[一二三四五六七八九])\s*(周|课)", query, re.I)
    if not match:
        return None, query
    number = match[1] or match[2]
    n = int(number) if number.isdigit() else "零 一 二 三 四 五 六 七 八 九 十 十一 十二".split().index(number)
    if (match[1] or match[3] == "周") and n:
        n += 2
    if n > 12:  # 13 和 14 是项目面试、复习清单，没有对应周次。
        return -1, query
    return n, query[:match.start()] + " " + query[match.end():]


def normalize(text, aliases):
    text = re.sub(r"[\s_-]+", "", text.lower())
    text = re.sub(r"第([一二三四五六七八九十])题",
                  lambda m: f"第{'零一二三四五六七八九十'.index(m[1])}题", text)
    for word, alias in aliases.items():
        text = text.replace(word, alias)
    return text


def terms(question):
    # 英文术语保留完整单词，中文按相邻两个字算覆盖率。
    words = re.sub(r"请问|能不能|帮我|找一下|为什么|什么是|是什么|有哪些|怎么办|怎么|如何|怎样|哪里|哪一节|哪一课|"
                   r"手册|讲解|一下|什么|区别|不同|关系|会不会|能否|可以|需要|应该|要看哪个|到底|知道|"
                   r"分别|负责|意思|的|和|与|了|吗|呢|是|在|有没有|技术|请帮忙|哪个|先|再|完|把|当", " ", question)
    return set(re.findall(r"[a-z]+[0-9]*|\d+", words) + re.findall(r"(?=([\u4e00-\u9fff]{2}))", words))


def pieces(text):
    # 相邻窗口重叠一句，避免答案只剩半句话。
    start = 0
    while start < len(text):
        end = min(start + 205, len(text))
        if len(text) - end < 55:
            end = len(text)
        if end < len(text):
            split = max(text.rfind(c, start + 105, end) for c in "。！？；\n")
            if split >= 0:
                end = split + 1
        yield text[start:end].strip()
        if end == len(text):
            break
        prior = max(text.rfind(c, start + 65, end - 1) for c in "。！？；\n")
        start = prior + 1 if prior >= 0 else end - 45


class Handbook:
    def __init__(self, rows):
        self.sections = {f"{i}/{tab}/{key}": (title, text) for i, tab, key, title, text in rows}
        self.chunks = [(r, part) for r, (_, text) in self.sections.items()
                       for part in pieces(text) if len(part) >= 5]
        self.aliases = None

    def search(self, question, rules):
        aliases = rules["同义写法"]
        if self.aliases != aliases:
            self.index = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, dtype=np.float32)
            self.documents = [normalize(self.sections[r][0] + " " + part, aliases) for r, part in self.chunks]
            self.matrix = self.index.fit_transform(self.documents)
            self.aliases = aliases
        lesson, topic = scope(question)
        query = normalize(topic, aliases)
        if lesson is not None and not re.sub(r"的|作业|内容|学了|讲了|主要讲|怎么做|做|什么|啥|是|[？?]", "", query):
            key = f"{lesson}/1/task"
            return [(key, self.sections[key][1][:175], 1.)] if key in self.sections else []
        subject = re.sub(r"什么是|是什么|是什么意思|[？?。！!]", "", query)
        keys = terms(query)
        if not keys:
            return []
        scores = (self.matrix @ self.index.transform([query]).T).toarray().ravel()
        hits = {}
        required = {k for k in keys if re.fullmatch("[a-z]{2,}[0-9]*", k)}
        numbered = re.findall(r"第\d+题", query)
        required.update(numbered)
        for j in scores.argsort()[::-1]:
            if scores[j] <= 0:
                break
            route, part = self.chunks[j]
            if lesson is not None and int(route.split("/")[0]) != lesson:
                continue
            doc = self.documents[j]
            cover = sum(key in doc for key in keys) / len(keys)
            if cover < rules["最低覆盖率"] or not all(key in doc for key in required):
                continue
            # 标题相同的段落，优先给正文也包含问题用词的那一段。
            body = normalize(part, aliases)
            overlap = sum(key in body for key in keys) / len(keys)
            score = float(scores[j]) * cover * (0.6 + overlap)
            tab = int(route.split("/")[1])
            score *= [1.14, 1.04, 0.87, 1.48, 0.68][tab]
            heading = normalize(self.sections[route][0], aliases)
            if len(subject) >= 2 and subject in heading:
                score *= 2.0
            if route.startswith("13/") and not re.search(r"求职|面试|简历|项目", query):
                score *= 0.45
            if any(n in heading for n in numbered):
                score *= 2
            if "/ref" in route or part.count("|") >= 3:
                score *= 0.50
            if "什么" in query and any(k+"是" in body or k+"：" in body for k in keys):
                score *= 1.5
            if score < rules["最低相关分"]:
                continue
            if route not in hits or score > hits[route][1]:
                hits[route] = part, score
        return sorted([(r, p, s) for r, (p, s) in hits.items()], key=lambda x: -x[2])[:rules["候选数"]]


@lru_cache(maxsize=1)
def local_model():
    if not (MODEL / "model.safetensors").is_file():
        return None
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print(r"请用 D:\Miniconda3\envs\py312\python.exe 实验.py。缺少模型依赖，当前只查原文。")
        return None
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    return tok, model


def rerank(prompt, question, hits, book):
    # 模型只给段落编号打分。链接和答案一律回到原索引取。
    import torch
    tok, model = local_model()
    tags = "ABCD"[:len(hits)]
    context = "\n".join(f"{tag}. {book.sections[r][0]} {part}" for tag, (r, part, _) in zip(tags, hits))
    msgs = [{"role": "system", "content": prompt + "\n只输出最佳段落的一个字母。"},
            {"role": "user", "content": f"资料摘录：\n{context}\n问题：{question}\n哪个段落最能回答？"}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        scores = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1]
    weights = scores[[tok.convert_tokens_to_ids(t) for t in tags]].float().softmax(0).tolist()
    order = sorted(range(len(hits)), key=lambda i: hits[i][2] * (1 + 0.55 * weights[i]), reverse=True)
    return [hits[i] for i in order], ids.shape[1]


class Harness:
    def __init__(self, rows):
        self.skills = catalog()
        self.book = Handbook(rows)

    def ask(self, question, ai=True):
        trace = [f"技能索引 · {len(self.skills)} 项"]
        out = {"trace": trace, "sources": [], "state": "skip"}
        if re.fullmatch(r"(你好|谢谢|hi|hello|您好|在吗|再见)[\s！!。?？]*", question, re.I):
            trace.append("问候 · 未加载正文")
            return out | {"answer": "你好，想查手册里的哪个知识点？"}
        if "问手册" not in self.skills:
            return out | {"answer": "未注册问手册技能，请检查 handbook-qa/SKILL.md。"}
        name, _, path = self.skills["问手册"]
        prompt, rules = read_skill(path)
        trace.append(f"read_skill({name}) · 读取 SKILL.md 正文")
        hits = self.book.search(question, rules)
        trace.append(f"检索 {len(self.book.sections)} 节 · {len(hits)} 处通过覆盖率检查")
        if not hits:
            return out | {"answer": rules["未找到"], "state": "miss"}
        if ai and len(hits) > 1 and local_model() is not None:
            hits, budget = rerank(prompt, question, hits, self.book)
            trace.append(f"本地 Qwen 选段 · 输入 {budget} tokens")
        else:
            trace.append("原文检索 · 未调用模型")
        for route, part, _ in hits[:rules["展示数"]]:
            title, original = self.book.sections[route]
            if part and part in original:
                out["sources"].append({"route": route, "label": location(route), "title": title, "quote": part})
        trace.append(f"已核对 {len(out['sources'])} 条引用的原文与位置")
        return out | {"state": "hit", "answer": out["sources"][0]["quote"]}

# 评测单位是“第一条是否落在预期课程”，未找到与问候分别计为两个标签。
CASES = [
    ("泰语为什么全被判为韩语？", "5"),
    ("取消因果掩码为什么验证损失反而下降？", "6"),
    ("KV cache 保存的是什么？", "7"),
    ("准确率和 Macro-F1 为什么要同时看？", "8"),
    ("BIO 怎样把逐字预测连成字段？", "9"),
    ("双塔为什么能提前编码文档？", "10"),
    ("交叉编码器与双塔有什么区别？", "10"),
    ("模型、工具和 Harness 各负责什么？", "11"),
    ("ReAct 为什么要回填观察？", "11"),
    ("怎样判断问题出在检索还是生成？", "12"),
    ("第八周的作业是什么？", "10"),
    ("什么是过拟合？", "2"),
    ("学习率太大了会怎样？", "4"),
    ("两道客服题能共用一个答案吗？", "10"),
    ("第九题的年份为什么证据不足？", "12"),
    ("SFT 为什么只学回答部分？", "7"),
    ("为什么我在训练集上很好，换了新数据就不行？", "2"),
    ("开卷问答里，检索和生成分别负责什么？", "12"),
    ("把预测为正的样本当分母是在计算什么？", "2"),
    ("模型识别完来信再查席位，哪个工具先运行？", "11"),
    ("第五周微调时如何屏蔽提问段的损失？", "7"),
    ("双塔在哪一课？", "10"),
    ("在哪里讲过交叉熵？", "4"),
    ("北京故宫的开放时间和票价", "miss"),
    ("如何用 BERT 预测明天的天气？", "miss"),
    ("week11 的 Agent 项目如何做？", "miss"),
    ("明天上海的天气预报", "miss"),
    ("如何烤一条法式长棍面包？", "miss"),
    ("第十一周的作业是什么？", "miss"),
    ("你好", "skip"),
]


def evaluate(harness):
    print("范围", "节选" if len(harness.book.sections) == 18 else "本机手册", len(harness.book.sections), "节")
    cases = CASES if len(harness.book.sections) > 18 else CASES[:10] + CASES[-4:]
    gold = [target for _, target in cases]
    harness.ask("模型、工具和 Harness 各负责什么？", False)
    print("问题数", len(cases), "预期标签为课号、miss（没依据）或 skip（不触发）")
    table = []
    for ai in [False, True]:
        if ai and local_model() is None:
            print("无 week09 权重，跳过模型组。")
            break
        if ai:
            harness.ask("模型、工具和 Harness 各负责什么？", True)
        started = time.perf_counter()
        pred, calls = [], 0
        for q, target in cases:
            ans = harness.ask(q, ai)
            src = ans["sources"]
            route = src[0]["route"] if src else ans["state"]
            pred.append(route.split("/")[0])
            calls += any("Qwen" in x for x in ans["trace"])
            print(q, "→", route, "通过" if pred[-1] == target else "预期 " + target)
        seconds = time.perf_counter() - started
        accuracy = accuracy_score(gold, pred)
        macro = f1_score(gold, pred, average="macro", zero_division=0)
        size = sum(p.numel() for p in local_model()[1].parameters()) if ai else 0
        name = "加 Qwen 选段" if ai else "仅检索"
        table.append(f"{name:<12} {size:>12,}  {accuracy:7.4f}  {macro:7.4f}  {seconds:6.2f}s  {calls}")
    print("方法             参数量      准确率   Macro-F1    耗时   模型调用")
    print("\n".join(table))


def sample_page(rows):
    body = "".join(f'<section id="{i}/{j}/{key}"><small>{location(f"{i}/{j}/{key}")}</small>'
                   f'<h2>{html.escape(title)}</h2><p>{html.escape(text)}</p></section>'
                   for i, j, key, title, text in rows)
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1"><title>手册节选</title>'
            '<style>body{margin:5% auto;max-width:840px;padding:1em;font:16px/1.8 system-ui;color:#193936}'
            'section{border-top:1px solid #ddd;padding:26px 0}p{white-space:pre-line}</style>'
            '<body><h1>AI 课程与求职手册 · 节选</h1><p>未发现林赫洋目录下的手册，以下仅含 18 个选段。</p>'
            + body + '</body></html>')


def load_rows():
    if not BOOK.exists():
        return json.loads(SAMPLE.read_text(encoding="utf-8"))
    if CACHE.exists():
        data = json.loads(CACHE.read_text(encoding="utf-8"))
        if data["stamp"] == STAMP:
            return data["rows"]
    return []


def serve(port, open_page):
    address = f"http://127.0.0.1:{port}"
    try:
        with urlopen(address + "/api/health", timeout=1) as resp:
            if json.load(resp).get("service") == "week11":
                print("手册已在运行", address)
                if open_page:
                    webbrowser.open(address)
                return
    except (OSError, ValueError):
        pass
    lock = Lock()
    rows = load_rows()
    runner = Harness(rows) if rows else None
    if BOOK.exists():
        # 复用知识库的课程和互动模板，仍然只在本机给本次实验生成页面。
        from zipfile import ZipFile
        template = BOOK.with_name("course-reader.tpl").read_text(encoding="utf-8")
        with ZipFile(BOOK) as data:
            page = re.sub(r"\{\{data-(lessons|aux|sizes|images)\}\}",
                          lambda m: data.read(m[1] + ".json").decode("utf-8"), template)
    else:
        page = sample_page(rows)
    # 注入作业问答组件，不写回知识库。
    page = page.replace("</body>", '<script src="/ask.js"></script></body>', 1).encode()

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, mime="application/json", status=200):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") != address[7:]:
                return self.send_error(403)
            if self.path == "/":
                self.send(page, "text/html")
            elif self.path == "/ask.js":
                self.send((ROOT / "问手册.js").read_bytes(), "text/javascript")
            elif self.path == "/api/health":
                self.send({"service": "week11", "ready": runner is not None, "sample": not BOOK.exists()})
            else:
                self.send_error(404)

        def do_POST(self):
            nonlocal runner
            if (self.headers.get("Origin") != address or self.headers.get("Host") != address[7:]
                    or self.headers.get_content_type() != "application/json"):
                return self.send_error(403)
            try:
                limit = 5_000_000 if self.path == "/api/index" else 4096
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= limit:
                    raise ValueError("请求大小不合适")
                data = json.loads(self.rfile.read(size))
                with lock:
                    if self.path == "/api/index":
                        if runner is None:
                            if not isinstance(data, list) or not 1 <= len(data) <= 4000:
                                raise ValueError("未读到可定位的手册章节")
                            for i, tab, key, title, text in data:
                                if not (i in range(14) and tab in range(5) and re.fullmatch(r"\w+", key)
                                        and isinstance(title, str) and isinstance(text, str)):
                                    raise ValueError("章节格式错误")
                            runner = Harness(data)
                            CACHE.parent.mkdir(exist_ok=True)
                            CACHE.write_text(json.dumps({"stamp": STAMP, "rows": data}, ensure_ascii=False), encoding="utf-8")
                        return self.send({"sections": len(runner.book.sections)})
                    if self.path != "/api/ask" or not runner:
                        raise ValueError("请刷新手册后重试")
                    q = data["question"]
                    if not isinstance(q, str) or not 1 <= len(q.strip()) <= 240:
                        raise ValueError("请输入 1 到 240 个字的问题")
                    answer = runner.ask(q.strip())
                    print(" → ".join(answer["trace"]), flush=True)
                    self.send(answer)
            except (ValueError, TypeError, KeyError) as err:
                self.send({"error": str(err)}, status=400)
            except Exception:
                import traceback
                traceback.print_exc()
                self.send({"error": "本地处理失败，请查看运行窗口。"}, status=500)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"问手册已就绪 {address}/   保持此窗口打开，按 Ctrl+C 退出。", flush=True)
        if open_page:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true", help="在当前索引上对照实测")
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--port", type=int, default=8111)
    args = parser.parse_args()
    if args.eval:
        records = load_rows()
        if not records:
            print("尚未建立整书索引，先用节选评测。在网页提问一次后可复测完整手册。")
            records = json.loads(SAMPLE.read_text(encoding="utf-8"))
        evaluate(Harness(records))
    else:
        serve(args.port, not args.no_open)
