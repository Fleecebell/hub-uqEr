# -*- coding: utf-8 -*-
"""
Bi召回曲线探查 + Cross精排曲线探查
在各自验证完Bi和Cross方法后，若Crossf1>Bifi,做该实验，得到返回样本数（样本按分数从高到低取）和找到正确答案的比例，根据生成的结果日志确定候选样本数，
后续可以根据工程实际情况添加阈值
也可以改为：Bi+BM25 两路召回 + Cross 精排：单独 Bi探查，单独bm25探查→找到最优值带入到去重→cross探查
注：这个为探查代码，后续直接用探查的结果做测评
链路：query -> Bi扫描top档位（步长采样），统计各topN召回率，找到满足目标召回的最小N（上限封顶bi_max_candidate）
    -> Bi取出TopN候选送入Cross打分，继续扫描Cross各topK档位召回曲线，找到满足目标召回最小K
target_recall 目标召回率做成可传入参数，按需可调
输出3份文件：
 1. bi_curve_log.json     Bi各top点位召回曲线日志（单query明细 + 全量平均曲线）
 2. pipeline_tune_report.json 最终方案汇总报告（Bi最优N、Cross最优K、指标）
 3. pipeline_badcase.jsonl   全量漏检badcase（当前配置下完全没有命中正样本的query）
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Set, List, Tuple, Any

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import BertTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import load_jsonl
from common.model import build_biencoder, build_crossencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path


@torch.no_grad()
def encode_docs(bi_model, tokenizer, doc_list: List[str], max_len: int, device) -> Tuple[List[str], torch.Tensor]:
    bi_model.eval()
    emb_list = []
    for doc in tqdm(doc_list, desc="文档向量化"):
        enc = tokenizer(
            doc,
            max_length=max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        batch = {k: v.to(device) for k, v in enc.items()}  #遍历生成的字典，并搬到gpu
        vec = bi_model.encode(**batch)
        emb_list.append(vec.cpu())
    doc_emb = torch.cat(emb_list, dim=0)   #把样本中所有的句子2对应的向量竖着垒起来
    return doc_list, doc_emb


@torch.no_grad()
def bi_retrieve_top_all(bi_model, tokenizer, query: str, doc_list: List[str], doc_emb: torch.Tensor,
                        max_top: int, max_len: int, device) -> List[Tuple[str, float]]:
    """一次性取出最多max_top个Bi候选，后续切片取top1/top5..."""
    bi_model.eval()
    enc_q = tokenizer(
        query,
        max_length=max_len,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )
    q_batch = {k: v.to(device) for k, v in enc_q.items()}
    q_emb = bi_model.encode(**q_batch)
    sim = F.cosine_similarity(q_emb, doc_emb.to(device), dim=-1)  #生成一个列表，里面存每一次匹配的余弦夹角
    top_sim, top_idx = torch.topk(sim, k=max_top)  #torch.topk(input, k):从张量里面，取出数值最大的 k(100) 个元素，以及它们对应的下标,默认降序排序
    candidates = [(doc_list[i], float(top_sim[j])) for j, i in enumerate(top_idx.cpu().numpy())]  #生成前 100 个匹配的句子及他们对应的分数
    return candidates


def scan_bi_recall_curve(bi_candidates: List[Tuple[str, float]], gold_set: Set[str],
                         step: int, max_top: int, target_recall: float) -> Tuple[dict, int, float]:
    """
    扫描Bi召回曲线：step步长，计算每个top位置的recall
    返回 curve字典、满足目标recall的最小N、该N对应的recall
    """
    curve = {}
    gold_cnt = len(gold_set)
    if gold_cnt == 0:
        return curve, max_top, 1.0
    hit_acc = 0
    min_n = max_top
    final_recall = 0.0
    # 按步长遍历top档位：1, step, 2*step ... max_top
    check_points = [1] + list(range(step, max_top + 1, step)) #5,10,...,100
    for top_n in check_points:
        top_n = min(top_n, len(bi_candidates))
        pred_docs = [x[0] for x in bi_candidates[:top_n]]
        hit = len(set(pred_docs) & gold_set)
        recall = hit / gold_cnt
        curve[top_n] = round(recall, 4)
        if recall >= target_recall and min_n == max_top:
            min_n = top_n
            final_recall = recall
    return curve, min_n, curve[min_n]  #从头到尾所有步长点位，全部是否找到正确答案,并记录最小达标的步长


@torch.no_grad()
def cross_score_candidates(cross_model, tokenizer, query: str, bi_cand_text: List[str],
                           max_len: int, device) -> List[Tuple[str, float]]:
    """对Bi全部候选跑Cross打分，降序返回"""
    cross_model.eval()
    score_items = []
    for doc in bi_cand_text:
        enc = tokenizer(
            query, doc,
            max_length=max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        batch = {k: v.to(device) for k, v in enc.items()}
        logits = cross_model(**batch)
        prob = torch.softmax(logits, dim=-1)[0, 1].item()  #取[0, 1]索引所在的值，就是labels=1的预测值过softmax
        score_items.append((doc, prob))  #[(句子，分数)，...]
    score_items.sort(key=lambda x: x[1], reverse=True)  #对bi预测的值根据分数降序排序
    return score_items


def scan_cross_recall_curve(cross_scored: List[Tuple[str, float]], gold_set: Set[str],
                            step: int, max_top: int, target_recall: float) -> Tuple[dict, int, float]:
    curve = {}
    gold_cnt = len(gold_set)
    if gold_cnt == 0:
        return curve, max_top, 1.0
    check_points = [1] + list(range(step, max_top + 1, step))
    min_k = max_top
    final_recall = 0.0
    for top_k in check_points:
        top_k = min(top_k, len(cross_scored))
        # 直接原生降序切片，不再做阈值过滤
        pred_docs = [x[0] for x in cross_scored[:top_k]]
        hit = len(set(pred_docs) & gold_set)
        recall = hit / gold_cnt
        curve[top_k] = round(recall, 4)
        if recall >= target_recall and min_k == max_top:
            min_k = top_k
            final_recall = recall
    return curve, min_k, curve[min_k]  #从头到尾所有步长点位，全部是否找到正确答案,并记录最小达标的步长


def calc_pipeline_metrics(pred_docs: List[str], gold_docs: Set[str]) -> Dict[str, float]:
    hit = len(set(pred_docs) & gold_docs)
    pred_cnt = len(pred_docs)
    gold_cnt = len(gold_docs)
    prec = hit / pred_cnt if pred_cnt > 0 else 0.0
    recall = hit / gold_cnt if gold_cnt > 0 else 0.0
    f1 = 2 * prec * recall / (prec + recall) if (prec + recall) > 1e-9 else 0.0
    return {"hit": hit, "precision": prec, "recall": recall, "f1": f1}


def calc_ranking_metrics(ranked_list: List[str], gold_set: Set[str]) -> Dict[str, float]:
    """【新增】MRR、Recall@K、Precision@K 排名指标，rank从1开始"""
    gold_list = list(gold_set)
    if len(gold_list) == 0:
        return {"mrr":0.0}
    rr = 0.0
    for idx, doc in enumerate(ranked_list):
        if doc in gold_set:
            rr = 1.0 / (idx + 1)
            break
    return {"mrr": rr}


def main():
    parser = argparse.ArgumentParser(description="Bi召回曲线探查 + Cross精排曲线探查，按目标召回找最小TopN")
    parser.add_argument("--bi_ckpt", type=str, required=True, help="biencoder_best.pt路径")
    parser.add_argument("--cross_ckpt", type=str, required=True, help="crossencoder_best.pt路径")
    parser.add_argument("--data_path", default=str(Path(__file__).parent / "data/afqmc/validation.jsonl"))
    parser.add_argument("--bert_path", default=str(resolve_model_path(BERT_MODEL_DIR)))

    parser.add_argument("--target_recall", type=float, default=0.95, help="目标召回率，可调，例如0.95")
    parser.add_argument("--bi_step", type=int, default=5, help="Bi曲线扫描步长")
    parser.add_argument("--bi_max_candidate", type=int, default=100, help="Bi候选上限，最多取top100")
    parser.add_argument("--cross_step", type=int, default=5, help="Cross曲线扫描步长")
    parser.add_argument("--cross_max_top", type=int, default=100, help="Cross最大扫描档位")

    parser.add_argument("--bi_max_len", default=64, type=int)
    parser.add_argument("--cross_max_len", default=128, type=int)
    parser.add_argument("--out_dir", default="./outputs/pipeline_output")
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(exist_ok=True)
    bi_curve_file = out_path / "bi_curve_log.json"
    report_file = out_path / "pipeline_tune_report.json"
    badcase_file = out_path / "pipeline_badcase.jsonl"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> 运行设备: {device}, 目标召回率: {args.target_recall}")

    val_rows = load_jsonl(args.data_path)
    q2gold: Dict[str, Set[str]] = {}
    all_docs = set()
    for row in val_rows:
        q = row["sentence1"]
        d = row["sentence2"]
        all_docs.add(d)
        if q not in q2gold:
            q2gold[q] = set()
        if int(row["label"]) == 1:
            q2gold[q].add(d)
    doc_list = list(all_docs)
    valid_queries = {q: g for q, g in q2gold.items() if len(g) > 0}  #把样本中正样本取出（句子1：句子2）
    print(f">>> 有效query数（带正样本）: {len(valid_queries)} | 文档池总数: {len(doc_list)}")

    # 加载Bi模型
    bi_ckpt = torch.load(args.bi_ckpt, map_location=device)
    bi_model = build_biencoder(
        bert_path=args.bert_path,
        pool=bi_ckpt["args"]["pool"],
        num_hidden_layers=bi_ckpt["args"]["num_hidden_layers"]
    ).to(device)
    bi_model.load_state_dict(bi_ckpt["state_dict"])
    bi_model.eval()

    cross_ckpt = torch.load(args.cross_ckpt, map_location=device)
    cross_model = build_crossencoder(
        bert_path=args.bert_path,
        num_hidden_layers=cross_ckpt["args"]["num_hidden_layers"]
    ).to(device)
    cross_model.load_state_dict(cross_ckpt["state_dict"])
    cross_model.eval()

    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    doc_list, doc_emb = encode_docs(bi_model, tokenizer, doc_list, args.bi_max_len, device)

    bi_total_curve = dict()
    q_bi_info = []
    cross_q_info = []
    badcase_writer = open(badcase_file, "w", encoding="utf-8")

    for q, gold_set in tqdm(valid_queries.items(), desc="Query评测"):
        # ========= 阶段1：Bi全量取出max_candidate候选，扫描召回曲线 =========
        bi_all_cand = bi_retrieve_top_all(bi_model, tokenizer, q, doc_list, doc_emb,
                                          args.bi_max_candidate, args.bi_max_len, device)
        bi_curve, bi_min_n, bi_recall_n = scan_bi_recall_curve(
            bi_all_cand, gold_set, args.bi_step, args.bi_max_candidate, args.target_recall
        )
        q_bi_info.append({
            "query": q,
            "gold": list(gold_set),
            "bi_curve": bi_curve,
            "bi_min_n": bi_min_n,
            "bi_recall_at_min_n": bi_recall_n
        })
        # 累加曲线统计，后面算平均
        for topk, rec in bi_curve.items():
            if topk not in bi_total_curve:
                bi_total_curve[topk] = []
            bi_total_curve[topk].append(rec)
        #生成效果：
        #{
        # 1: [0,0,1,0,1,...],   # 所有query在topk=1时各自的recall
        # 5: [0,1,1,0,1,...],
        # 10: [1,1,1,0,1,...],
        # ...
        # }

        # ========= 阶段2：取Bi最小N的候选送入Cross打分，扫描Cross曲线 =========
        bi_selected_cand = bi_all_cand[:bi_min_n]
        bi_selected_text = [x[0] for x in bi_selected_cand]  #x:(备选文本, 相似度分数)
        cross_scored = cross_score_candidates(cross_model, tokenizer, q, bi_selected_text,
                                              args.cross_max_len, device)
        cross_curve, cross_min_k, cross_recall_k = scan_cross_recall_curve(
            cross_scored, gold_set, args.cross_step, args.cross_max_top, args.target_recall
        )
        cross_q_info.append({
            "query": q,
            "gold": list(gold_set),
            "bi_min_n": bi_min_n,
            "cross_curve": cross_curve,
            "cross_min_k": cross_min_k,
            "cross_recall_at_min_k": cross_recall_k
        })
        # 原生降序取top
        pred_text = [x[0] for x in cross_scored[:cross_min_k]]
        metric = calc_pipeline_metrics(pred_text, gold_set)
        rank_metric = calc_ranking_metrics(pred_text, gold_set)
        if metric["hit"] == 0:
            badcase_writer.write(json.dumps({
                "query": q, "gold": list(gold_set), "predict": pred_text,
                "stage": "bi+cross", "bi_top": bi_min_n, "cross_top": cross_min_k,
                "mrr": rank_metric["mrr"]
            }, ensure_ascii=False) + "\n")  #若没有抓到标准答案的，写入坏样本 badcase 文件

    badcase_writer.close()

    # 计算Bi各档位平均召回
    bi_avg_curve = {}
    for k, rec_list in bi_total_curve.items():
        bi_avg_curve[k] = round(sum(rec_list) / len(rec_list), 4)  #得到经过bi后每步长全局的平均召回率
    # 找到全局满足目标召回的最小N，如果都没有达标，取100（平均曲线）
    sorted_bi_k = sorted(bi_avg_curve.keys())
    global_bi_min_n = args.bi_max_candidate
    global_bi_recall = 0.0
    for k in sorted_bi_k:
        if bi_avg_curve[k] >= args.target_recall:
            global_bi_min_n = k
            global_bi_recall = bi_avg_curve[k]
            break

    # 打印Bi曲线汇总
    print("\n===== Bi召回平均曲线（topN -> recall） =====")
    print(f"{'topN':<6}{'avg_recall':<10}")
    for k in sorted_bi_k:
        print(f"{k:<6}{bi_avg_curve[k]:<10.4f}")
    print(f"\nBi全局：满足目标召回 {args.target_recall} 的最小TopN = {global_bi_min_n}，该档位平均recall={global_bi_recall:.4f}")
    if global_bi_recall < args.target_recall:
        print(f"警告：Bi上限{args.bi_max_candidate}仍然没有达到目标召回！")

    # Cross汇总
    cross_avg_curve = {}
    global_cross_min_k = args.cross_max_top
    global_cross_recall = 0.0
    cross_total_curve = {}
    for item in cross_q_info:
        ck = item["cross_curve"]
        #得到经过cross后每步长全局的平均召回率
        for k, rec in ck.items():
            if k not in cross_total_curve:
                cross_total_curve[k] = []
            cross_total_curve[k].append(rec)
    for k, rec_list in cross_total_curve.items():
        cross_avg_curve[k] = round(sum(rec_list) / len(rec_list), 4)
    sorted_cross_k = sorted(cross_avg_curve.keys())
    for k in sorted_cross_k:
        if cross_avg_curve[k] >= args.target_recall:
            global_cross_min_k = k
            global_cross_recall = cross_avg_curve[k]
            break
    print("\n===== Cross精排平均曲线（topK -> recall） =====")
    print(f"{'topK':<6}{'avg_recall':<10}")
    for k in sorted_cross_k:
        print(f"{k:<6}{cross_avg_curve[k]:<10.4f}")
    print(f"\nCross全局：Bi取Top{global_bi_min_n}后，满足目标召回 {args.target_recall} 的最小TopK={global_cross_min_k}，recall={global_cross_recall:.4f}")
    if global_cross_recall < args.target_recall:
        print(f"警告：Cross上限仍然没有达到目标召回！")

    # 保存Bi曲线日志
    bi_log = {
        "run_args": vars(args),
        "per_query": q_bi_info,
        "avg_curve": bi_avg_curve,
        "global_bi_min_n": global_bi_min_n,
        "global_bi_recall": global_bi_recall
    }
    with open(bi_curve_file, "w", encoding="utf-8") as f:
        json.dump(bi_log, f, ensure_ascii=False, indent=2)

    # 总报告
    report = {
        "run_args": vars(args),
        "bi_result": {
            "avg_curve": bi_avg_curve,
            "global_min_n": global_bi_min_n,
            "recall": global_bi_recall
        },
        "cross_result": {
            "avg_curve": cross_avg_curve,
            "global_min_k": global_cross_min_k,
            "recall": global_cross_recall
        }
    }
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n>>> Bi曲线日志保存：{bi_curve_file}")
    print(f">>> 最终报告保存：{report_file}")
    print(f">>> Badcase保存：{badcase_file}")


if __name__ == "__main__":
    main()

"""
python biencoder_crossencoder_pipeline.py --bi_ckpt outputs/checkpoints/biencoder_cosine_tr_best.pt  --cross_ckpt outputs/checkpoints/crossencoder_tr_best.pt
"""