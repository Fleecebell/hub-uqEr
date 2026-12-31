"""对 week6/7/8 适配器做小规模实测，帮助选默认后端/组合（不训练、不改权重）。"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from sklearn.metrics import accuracy_score, f1_score


def load_jsonl(path, limit=0):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    return rows[:limit] if limit else rows


def timed(fn):
    t = time.perf_counter(); out = fn(); return out, (time.perf_counter() - t) * 1000


def eval_classifier(n=200):
    from models.week6_classify import get_classifier, LABELS
    rows = json.loads((config.W6_DIR / "week6" / "data" / "val.json").read_text(encoding="utf-8"))
    rows = random.Random(42).sample(rows, min(n, len(rows)))
    m = get_classifier(); t0 = time.perf_counter(); yt = []; yp = []
    for r in rows:
        d = m.classify(r["sentence"])
        yt.append(r["label"]); yp.append(LABELS.index(d["sub_topic"]))
    return {"model": "week6-bert-cls", "sample_n": len(rows), "seconds": round(time.perf_counter()-t0, 2),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 4),
            "notes": "随机种子42，验证集抽样，只做适配器冒烟对照，不等同完整评测。"}


def eval_events(n=25):
    from models.week7_events import EventExtractor
    rows = load_jsonl(config.W7_DIR / "week7" / "data" / "processed" / "dev_extract.jsonl")
    rows = random.Random(42).sample(rows, min(n, len(rows)))
    # gold 是单事件 event；少量可能为空
    def canon(e):
        if not e: return None
        return (e.get("type"), (e.get("trigger") or {}).get("text"),
                tuple(sorted((a.get("role"), a.get("text")) for a in e.get("args", []))))
    out = {}
    for backend in ("crf", "linear"):
        m = EventExtractor(backend); t0 = time.perf_counter(); exact = trig = types = args_exact = 0
        for r in rows:
            d = m.extract(r["text"]); pe = d["events"][0] if d["events"] else None; g = r.get("event")
            cg, cp = canon(g), canon(pe)
            if cg and cp:
                if cp[0] == cg[0]: types += 1
                if cp[:2] == cg[:2]: trig += 1
                if cp[2] == cg[2]: args_exact += 1
            if cg == cp: exact += 1
        out[backend] = {"sample_n": len(rows), "seconds": round(time.perf_counter()-t0,2),
                        "exact_rate": round(exact/len(rows),3), "type_hits": types,
                        "type_trigger_hits": trig, "args_sets_exact": args_exact,
                        "inner_val_span_f1_checkpoint": None}
        try: out[backend]["inner_val_span_f1_checkpoint"] = m.meta.get("inner_val_span_f1")
        except Exception: pass
    return out


def eval_matcher(n_pair=200, n_rank=16, pool_size=8):
    from models.week8_match import get_matcher
    rows = load_jsonl(config.W8_DATA / "validation.jsonl")
    rng = random.Random(42)
    sample = rng.sample(rows, n_pair)
    m = get_matcher(); t0 = time.perf_counter()
    bi_thr = m.bi_threshold; bm_thr = 30.535530841875115
    scores = []
    for r in sample:
        d = m.score_pair(r["sentence1"], r["sentence2"]); scores.append((r["label"], d))
    res = {"sample_n": n_pair, "seconds": round(time.perf_counter()-t0,2), "methods": {},
           "thresholds": {"bi": bi_thr, "bm25_old_record": bm_thr, "cross": 0.5}}
    preds = {"bi": [int(d["bi_score"]>=bi_thr) for _,d in scores],
             "bm25": [int(d["bm25_score"]>=bm_thr) for _,d in scores],
             "cross": [int(d["cross_prob"]>=0.5) for _,d in scores]}
    y = [l for l,d in scores]
    for name,p in preds.items():
        res["methods"][name] = {"accuracy": round(float(accuracy_score(y,p)),4),
                                "f1_weighted": round(float(f1_score(y,p,average="weighted",zero_division=0)),4),
                                "f1_pos": round(float(f1_score(y,p,pos_label=1,average="binary",zero_division=0)),4)}
    # 检索式候选排序：正例 query 的 gold sentence2 + 7 个随机其他候选；看 Top1 / MRR。
    positives = [r for r in rows if r["label"] == 1]
    chosen = rng.sample(positives, min(n_rank, len(positives)))
    others = [r["sentence2"] for r in rows if r["label"] == 0]
    rank_res = {"queries": len(chosen), "pool_size": pool_size, "top1": {}, "mrr": {}}
    details = []
    for r in chosen:
        negs = rng.sample(others, pool_size - 1); candidates = [r["sentence2"]] + negs
        hy = m.rank(r["sentence1"], candidates, top_k=len(candidates), backend="hybrid")["ranking"]
        hy_order = [x["index"] for x in hy]
        vals = {x["index"]: x for x in hy}
        orders = {"hybrid": hy_order}
        for key in ("bi_score", "bm25_score", "cross_prob"):
            orders[key] = sorted(vals, key=lambda i: -vals[i][key])
        details.append({"orders": orders})
    for name in ("hybrid", "cross_prob", "bi_score", "bm25_score"):
        out_name = {"cross_prob": "cross", "bi_score": "bi", "bm25_score": "bm25"}.get(name, name)
        ranks = [d["orders"][name].index(0) + 1 for d in details]
        rank_res["top1"][out_name] = round(sum(1 for r in ranks if r == 1)/max(len(ranks),1),4)
        rank_res["mrr"][out_name] = round(sum(1/r for r in ranks)/max(len(ranks),1),4)
    res["hybrid_ranking"] = rank_res
    res["notes"] = ("阈值沿用旧 checkpoint/旧日志记录，仅验证混合管线能否工作；"
                    "AFQMC 验证集再抽样，非独立泛化结论。")
    return res


def main():
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "classifier": eval_classifier(),
           "events": eval_events(), "matcher": eval_matcher()}
    p = config.ensure_output_dir() / "benchmarks"
    p.mkdir(exist_ok=True)
    (p / "tool_benchmark.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
