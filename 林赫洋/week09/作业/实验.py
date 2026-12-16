r"""用法：D:\Miniconda3\envs\py312\python.exe "D:\AI Program\hub-uqEr\林赫洋\week09\作业\实验.py"
默认开启本地网页，加 --eval 复测同批来信，加 --prepare 仅准备指令模型。
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import requests
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:
    sys.exit(r"请用 D:\Miniconda3\envs\py312\python.exe 实验.py" + f"\n缺少依赖：{exc.name}")

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parents[1] / "week03" / "作业"
sys.path.insert(0, str(PREVIOUS))
from eval_langid import load_model, score_batch
from train_langid_cls import MAX_LEN, normalize

PLANNER = ROOT / "models" / "Qwen2.5-0.5B-Instruct"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"
FILES = {"config.json": 659, "tokenizer_config.json": 7305, "tokenizer.json": 7031645,
         "model.safetensors": 988097824}
SHA = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"


def prepare():
    PLANNER.mkdir(parents=True, exist_ok=True)
    for name, size in FILES.items():
        target = PLANNER / name
        if target.is_file() and target.stat().st_size == size:
            continue
        url = f"https://hf-mirror.com/Qwen/Qwen2.5-0.5B-Instruct/resolve/{REV}/{name}?download=true"
        print(f"首次准备 {name}（{size:,} 字节）", flush=True)
        temp = None
        try:
            with requests.get(url, stream=True, timeout=(15, 90)) as resp:
                resp.raise_for_status()
                with tempfile.NamedTemporaryFile(dir=PLANNER, delete=False, suffix=".part") as dest:
                    temp = Path(dest.name)
                    digest = hashlib.sha256()
                    for chunk in resp.iter_content(1024 * 1024):
                        dest.write(chunk)
                        digest.update(chunk)
            if temp.stat().st_size != size or (name == "model.safetensors" and digest.hexdigest() != SHA):
                raise ValueError(f"{name} 下载不完整，请重新运行")
            os.replace(temp, target)
        finally:
            if temp:
                temp.unlink(missing_ok=True)


NAMES = dict(ar="阿拉伯语", en="英语", es="西班牙语", hi="印地语", ja="日语", ko="韩语",
             pt="葡萄牙语", ru="俄语", th="泰语", tr="土耳其语", vi="越南语", zh="中文")
ACTIONS = {"A": "identify_language", "B": "lookup_desk", "C": "finish", "D": "ask_for_context"}
GOALS = {"identify": "Identify the language only.", "route": "Find the reception desk for this message."}
DEFAULT_THRESHOLD = 0.65


class Agent:
    def __init__(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        ckpt = PREVIOUS / "langid_rnn_v12.pt"
        self.rnn, self.vocab, self.labels = load_model(ckpt)
        self.desks = json.loads((ROOT / "data/席位.json").read_text(encoding="utf-8"))
        prepare()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(PLANNER, local_files_only=True)
        self.lm = AutoModelForCausalLM.from_pretrained(
            PLANNER, local_files_only=True,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device).eval()
        self.tokens = {}
        for letter in ACTIONS:
            ids = self.tokenizer.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"动作 {letter} 必须对应一个 token")
            self.tokens[letter] = ids[0]

    def identify(self, text, threshold):
        if not normalize(text):
            return {"status": "empty", "note": "没有可识别的文字，请补充一整句。"}
        probs = score_batch(self.rnn, [text], self.vocab)[0]
        score, idx = probs.max(0)
        label = self.labels[idx.item()]
        return {"status": "ok", "label": label, "language": NAMES[label],
                "score": float(score), "accepted": bool(score >= threshold),
                "used_chars": min(len(normalize(text)), MAX_LEN), "source": "week03 / 字符 RNN"}

    @torch.inference_mode()
    def decide(self, goal, observations, allowed):
        system = (
            "You operate a multilingual reception desk. Choose one next action. "
            "A = identify the language by running the detector on the original message. "
            "B = look up the desk for the detected language. C = finish using the evidence. "
            "D = ask the sender to provide a longer message. "
            "Examples: No detector result yet -> A. Detector returned empty or accepted=false -> D. "
            "Language only, detector accepted=true -> C. Find desk, detector accepted=true -> B. "
            "Desk returned found or unavailable -> C. Output exactly one allowed letter."
        )
        state = json.dumps(observations, ensure_ascii=False, separators=(",", ":"))
        user = f"Goal: {GOALS[goal]}\nTool results (oldest first): {state}\nAllowed: {', '.join(allowed)}. Next action?"
        prompt = self.tokenizer.apply_chat_template(
            [{"role":"system","content":system},{"role":"user","content":user}],
            tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        logits = self.lm(ids, use_cache=False).logits[0, -1]
        best = logits[[self.tokens[a] for a in allowed]].argmax().item()
        return allowed[best]

    def run(self, text, goal, threshold):
        started = time.perf_counter()
        trace, observations = [], []
        detected = desk = None
        allowed = "AD"
        for _ in range(3):
            action = self.decide(goal, observations, allowed)
            tool = ACTIONS[action]
            if action in "CD":
                trace.append({"action": tool})
                break
            if action == "A":
                args = {"text": text}
                detected = self.identify(text, threshold)
                result = detected
                # 只识别时，排班查询超出用户本次授权的任务范围。
                allowed = "BCD" if goal == "route" and detected.get("accepted") else "CD"
            else:
                args = {"label": detected["label"]}
                name = self.desks.get(args["label"])
                desk = {"status": "found" if name else "unavailable", "desk": name,
                        "source": "data/席位.json（模拟排班）"}
                result = desk
                allowed = "CD"
            trace.append({"action":tool, "args":args, "result":result})
            observations.append({"tool":tool, **result})
        label, title = "unknown", "请补充来信"
        if not detected or not detected.get("accepted") or action == "D":
            desc = "请提供更完整的一句原文，再判断适合的接待语种。"
            if detected and detected.get("status") == "empty":
                desc = detected["note"]
        else:
            label = detected["label"]
            title = detected["language"]
            desc = "已根据来信正文识别语种。"
            if goal == "route":
                if not desk:
                    desc = "已识别语种，本次未查询席位。"
                elif desk["desk"]:
                    desc = f"建议交给{desk['desk']}。这是模拟排班，未发送来信。"
                else:
                    desc = "模拟排班中暂无该语种席位，建议人工分配。"
        return {"title":title, "answer":desc, "label":label, "trace":trace,
                "elapsed_ms":round((time.perf_counter()-started)*1000)}


def evaluate(agent):
    rng = random.Random(42)
    data = PREVIOUS / "data/langid"
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    known = read(data / "v12/test.csv")
    samples = []
    for label in sorted(agent.labels):
        samples.extend(rng.sample([r for r in known if r["label"] == label], 4))
    for r in rng.sample(read(data / "test_openset.csv"), 12):
        samples.append({"text":r["text"], "label":"unknown"})
    rng.shuffle(samples)
    gold = [r["label"] for r in samples]
    labels = sorted(set(gold))
    rnn_params = sum(p.numel() for p in agent.rnn.parameters())
    total_params = rnn_params + agent.lm.num_parameters()
    results = []
    # 两组都先预热；计时包括预处理、模型与结果整理。
    agent.run("Hello everyone", "route", DEFAULT_THRESHOLD)
    for method in ("直接用 RNN", "RNN＋阈值", "带工具 Agent"):
        predictions, actions = [], []
        start = time.perf_counter()
        for row in samples:
            if method == "带工具 Agent":
                result = agent.run(row["text"], "route", DEFAULT_THRESHOLD)
                predictions.append(result["label"])
                actions.append([s["action"] for s in result["trace"]])
            else:
                cutoff = 0 if method == "直接用 RNN" else DEFAULT_THRESHOLD
                observation = agent.identify(row["text"], cutoff)
                predictions.append(observation["label"] if observation.get("accepted") else "unknown")
        elapsed = time.perf_counter()-start
        print(method)
        results.append((method, total_params if method == "带工具 Agent" else rnn_params,
                        accuracy_score(gold,predictions),
                        f1_score(gold,predictions,labels=labels,average="macro",zero_division=0),elapsed))
        print(f"未知语种拒识 {sum(p==g=='unknown' for p,g in zip(predictions,gold))}/12；"
              f"已知语种被拒 {sum(p=='unknown' and g!='unknown' for p,g in zip(predictions,gold))}/48")
        if actions:
            from collections import Counter
            for seq, count in Counter(map(tuple,actions)).items():
                print(f"  {' → '.join(seq)}：{count}")
    print("轨迹验收（核对动作、参数、返回值与最后建议）")
    cases = [
        ("只识别", "ขอบคุณที่รอ", "identify", .65, "th", None),
        ("有席位", "ขอบคุณที่รอ", "route", .65, "th", "泰语接待席"),
        ("无席位", "이게 가짜같진 않은데.", "route", .65, "ko", ""),
        ("无文字", "123...", "route", .65, "unknown", None),
        ("未过阈值", "ขอบคุณที่รอ", "route", 1, "unknown", None),
    ]
    passed = 0
    checks = []
    for name, text, goal, threshold, label, expected_desk in cases:
        out = agent.run(text, goal, threshold)
        calls = [s for s in out["trace"] if "result" in s]
        expected = ["identify_language"] + ([] if expected_desk is None else ["lookup_desk"])
        ok = [s["action"] for s in calls] == expected and out["label"] == label
        if ok:
            ok = calls[0]["args"] == {"text":text}
            if expected_desk is not None:
                lookup = calls[1]
                ok = ok and lookup["args"] == {"label":label} and (
                    (lookup["result"]["desk"] or "") == expected_desk and
                    (expected_desk or "暂无") in out["answer"])
            if label == "unknown":
                ok = ok and "补充" in out["title"] and not calls[0]["result"].get("accepted")
        checks.append({"case": name, "passed": ok, "result": out})
        passed += int(ok)
        print(f"  {name}：{'通过' if ok else '失败'}，{out['title']}")
    print(f"轨迹通过 {passed}/{len(cases)}")
    print("方法\t参数量\t准确率\tMacro-F1\t耗时")
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    report = {"seed": 42, "known": 48, "unknown": 12, "threshold": DEFAULT_THRESHOLD,
              "device": agent.device, "cases": checks,
              "metrics": [dict(zip(("method","parameters","accuracy","macro_f1","seconds"), r)) for r in results]}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=outputs, delete=False) as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    os.replace(f.name, outputs / "评测.json")
    for name, params, acc, f1, elapsed in results:
        print(f"{name}\t{params:,}\t{acc:.4f}\t{f1:.4f}\t{elapsed:.2f}s")
    if passed != len(cases):
        raise SystemExit(1)


def serve(agent, port):
    page = (ROOT / "网页.html").read_bytes()
    inference_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_data(self, code, data, content_type="application/json; charset=utf-8"):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.send_data(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/health":
                self.send_data(200, {"service": "week09", "ready": True})
            else:
                self.send_data(404, {"error":"页面不存在"})

        def do_POST(self):
            if self.path != "/api/run":
                return self.send_data(404, {"error":"接口不存在"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError("请求过长或正文为空")
                req = json.loads(self.rfile.read(length))
                if not isinstance(req, dict):
                    raise ValueError("请输入来信")
                text = req.get("text")
                goal = req.get("goal")
                threshold = req.get("threshold", DEFAULT_THRESHOLD)
                if not isinstance(text,str) or not 1 <= len(text.strip()) <= 600:
                    raise ValueError("请输入 1 至 600 个字符的来信")
                if not isinstance(goal,str) or goal not in GOALS:
                    raise ValueError("请选择任务")
                if type(threshold) not in (int,float) or not 0 <= threshold <= 1:
                    raise ValueError("阈值须在 0 至 1 之间")
            except (ValueError, UnicodeError) as exc:
                return self.send_data(400, {"error":str(exc)})
            try:
                with inference_lock:
                    out = agent.run(text.strip(), goal, threshold)
            except Exception:
                import traceback
                traceback.print_exc()
                return self.send_data(500, {"error":"本地推理失败，请检查启动终端并重试。"})
            self.send_data(200, out)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"网页已就绪：http://127.0.0.1:{port}/（Ctrl+C 退出）", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description="多语种来信接待 Agent")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--eval", action="store_true")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    if not args.eval:
        url = f"http://127.0.0.1:{args.port}/"
        try:
            with requests.Session() as local:
                local.trust_env = False
                response = local.get(url + "api/health", timeout=1, allow_redirects=False)
                if response.status_code == 200 and response.json() == {"service": "week09", "ready": True}:
                    print(f"网页已就绪：{url}（本地服务已在运行）")
                    return
        except requests.RequestException:
            pass
        print("正在加载本地模型，看到“网页已就绪”后再提交来信。使用期间请保留此窗口。", flush=True)
    agent = Agent()
    if args.eval:
        evaluate(agent)
    else:
        serve(agent, args.port)


if __name__ == "__main__":
    main()
