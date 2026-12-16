"""BQ 六组方法统一评估：验证集标定阈值，测试集固定阈值，不保存模型。"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from common.data import load_jsonl
from common.log_utils import _env_info
from common.metrics import binary_metrics
from common.threshold import find_best_threshold, search_threshold

METHODS = ("biencoder_cosine", "biencoder_triplet", "crossencoder",
           "bm25", "edit_distance", "tfidf_svm")
LABELS = ("BiEncoder + Cosine", "BiEncoder + Triplet", "CrossEncoder",
          "BM25", "Edit distance / Jaccard", "TF-IDF + LinearSVC")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def save_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def labels(rows):
    return np.array([row["label"] for row in rows], dtype=int)


def write_evaluation(directory, split, rows, scores, threshold, predictions=None):
    directory.mkdir(parents=True, exist_ok=True)
    scores = np.asarray(scores, dtype=float)
    truth = labels(rows)
    predicted = np.asarray(predictions if predictions is not None else scores >= threshold, dtype=int)
    assert len(scores) == len(rows) == len(predicted) and np.isfinite(scores).all()
    values = binary_metrics(truth, predicted)
    metrics = {"accuracy": values["accuracy"], "f1_weighted": values["f1"],
               "f1_pos": values["f1_pos"], "auc": float(roc_auc_score(truth, scores)),
               "threshold": float(threshold), "n_samples": len(rows),
               "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
               "classification_report": classification_report(truth, predicted, labels=[0, 1],
                                                              output_dict=True, zero_division=0)}
    save_json(directory / f"{split}_metrics.json", metrics)
    save_csv(directory / f"{split}_predictions.csv", [
        {"row_id": i, "label": int(y), "score": float(score), "prediction": int(pred)}
        for i, (y, score, pred) in enumerate(zip(truth, scores, predicted))])
    mistakes = []
    for expected, actual, name in ((0, 1, "FP"), (1, 0, "FN")):
        indices = np.flatnonzero((truth == expected) & (predicted == actual))
        indices = sorted(indices, key=lambda i: abs(scores[i]-threshold), reverse=True)[:10]
        for i in indices:
            mistakes.append({"row_id": int(i), "error_type": name, **rows[i],
                             "score": float(scores[i]), "prediction": int(predicted[i])})
    save_json(directory / f"{split}_badcases.json", mistakes)
    print(f"  {split}: n={len(rows)} Acc={metrics['accuracy']:.4f} "
          f"F1(w)={metrics['f1_weighted']:.4f} F1(pos)={metrics['f1_pos']:.4f}", flush=True)
    return metrics


def evaluate_baseline(method, rows, output):
    train, validation, test = (rows[s] for s in ("train", "validation", "test"))
    truth_val = labels(validation)
    if method == "edit_distance":
        from baseline.edit_distance import char_jaccard, levenshtein_ratio
        variants = {}
        for name, scorer in (("levenshtein", levenshtein_ratio), ("char_jaccard", char_jaccard)):
            print(f"  scoring {name}", flush=True)
            val_scores = [scorer(r["sentence1"], r["sentence2"]) for r in validation]
            threshold = find_best_threshold(val_scores, truth_val)
            test_scores = [scorer(r["sentence1"], r["sentence2"]) for r in test]
            variants[name] = {"threshold": threshold,
                              "validation": write_evaluation(output/name, "validation", validation, val_scores, threshold),
                              "test": write_evaluation(output/name, "test", test, test_scores, threshold)}
        # 与课程脚本一样保留两个变体，但只按验证集结果决定六组主表中的代表。
        primary = max(variants, key=lambda name: variants[name]["validation"]["f1_weighted"])
        return {"threshold_source": "validation", "primary_variant": primary,
                "variants": variants, "validation": variants[primary]["validation"],
                "test": variants[primary]["test"],
                "configuration": {"threshold_grid": "101 points in [0, 1]",
                                  "variant_selection": "highest validation weighted F1"}}

    if method == "bm25":
        from baseline.bm25 import BM25, tokenize
        sentences = sorted({r[key] for r in train for key in ("sentence1", "sentence2")})
        scorer = BM25([tokenize(s) for s in sentences], k1=1.5, b=.75)
        def score_rows(data):
            return [scorer.score(tokenize(r["sentence1"]), tokenize(r["sentence2"])) for r in data]
        val_scores = score_rows(validation)
        test_scores = score_rows(test)
        configuration = {"k1": 1.5, "b": .75, "idf_source": "train only",
                         "unique_training_sentences": len(sentences),
                         "direction": "sentence1 as query, sentence2 as document",
                         "tokens": "characters + adjacent bigrams"}
    else:
        from baseline.tfidf_svm import pair_text
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.svm import LinearSVC
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2,
                                     max_features=300000, sublinear_tf=True)
        features = vectorizer.fit_transform([pair_text(r) for r in train])
        classifier = LinearSVC(C=1., max_iter=5000, dual="auto", random_state=42)
        classifier.fit(features, labels(train))
        val_scores = classifier.decision_function(vectorizer.transform([pair_text(r) for r in validation]))
        test_scores = classifier.decision_function(vectorizer.transform([pair_text(r) for r in test]))
        configuration = {"C": 1., "ngram": [1, 3], "min_df": 2, "max_features": 300000,
                         "n_features": features.shape[1], "fit_source": "train only",
                         "random_state": 42, "n_iter": int(classifier.n_iter_)}
    threshold = search_threshold(val_scores, truth_val)
    return {"threshold_source": "validation", "configuration": configuration,
            "validation": write_evaluation(output, "validation", validation, val_scores, threshold),
            "test": write_evaluation(output, "test", test, test_scores, threshold)}


def evaluate_bert(method, args, rows, output):
    import torch
    from torch.utils.data import DataLoader
    from transformers import BertTokenizer
    from common.data import CrossEncoderDataset, PairDataset
    from common.metrics import eval_biencoder, eval_crossencoder
    from common.model import build_biencoder, build_crossencoder
    checkpoint = args.checkpoint_dir / f"{method}_{args.checkpoint_tag}_best.pt"
    if not checkpoint.exists():
        if not args.train_missing:
            raise FileNotFoundError(f"缺少 {checkpoint}；可用 --train_missing 从预训练 BERT 重新训练")
        folder = "crossencoder" if method == "crossencoder" else "biencoder"
        command = [sys.executable, "-u", str(ROOT/folder/"train.py"), "--bert_path", str(args.bert_path),
                   "--data_dir", str(args.data_dir), "--epochs", "3", "--num_hidden_layers", "4",
                   "--batch_size", "32", "--seed", "42", "--tag", args.checkpoint_tag]
        if folder == "biencoder":
            command += ["--loss", method.removeprefix("biencoder_")]
        save_json(output/"training_command.json", command)
        subprocess.run(command, cwd=ROOT, check=True)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    saved = ckpt["args"]
    training_dir = Path(saved["data_dir"])
    # 旧训练记录保留原路径，迁移到提交包后按数据文件哈希核对训练采样。
    training_log = ROOT/"outputs/logs"/f"{method}_{args.checkpoint_tag}_train.json"
    training_provenance = json.loads(training_log.read_text(encoding="utf-8")) if training_log.exists() else None
    if training_provenance and not training_provenance.get("finished"):
        raise ValueError(f"训练记录尚未完成: {training_log}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    tokenizer = BertTokenizer.from_pretrained(str(args.bert_path), local_files_only=True)
    if method == "crossencoder":
        model = build_crossencoder(str(args.bert_path), num_hidden_layers=saved["num_hidden_layers"])
    else:
        model = build_biencoder(str(args.bert_path), pool=saved.get("pool", "mean"),
                               num_hidden_layers=saved["num_hidden_layers"])
    model.load_state_dict(ckpt["state_dict"])
    del ckpt["state_dict"]
    model = model.to(device)
    result = {"threshold_source": "argmax" if method == "crossencoder" else "training_validation_checkpoint",
              "configuration": saved, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
              "training_record": str(training_log) if training_log.exists() else None,
              "training_reused": training_provenance is not None, "device": str(device),
              "best_epoch": ckpt["epoch"]}
    for split in ("validation", "test"):
        print(f"  {split}: start inference, device={device}", flush=True)
        if method == "crossencoder":
            dataset = CrossEncoderDataset(None, tokenizer, saved.get("max_length", 128), rows=rows[split])
        else:
            dataset = PairDataset(None, tokenizer, saved.get("max_length", 64), rows=rows[split])
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        if method == "crossencoder":
            inferred = eval_crossencoder(model, loader, device)
            logits = np.array(inferred["logits"], dtype=float)
            probabilities = np.exp(logits-logits.max(axis=1, keepdims=True))
            scores = probabilities[:, 1]/probabilities.sum(axis=1)
            result[split] = write_evaluation(output, split, rows[split], scores, .5, logits.argmax(axis=1))
        else:
            threshold = float(ckpt["threshold"])
            inferred = eval_biencoder(model, loader, device, find_threshold=False, threshold=threshold)
            result[split] = write_evaluation(output, split, rows[split], inferred["similarities"], threshold)
        assert inferred["labels"] == labels(rows[split]).tolist()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def summarize(output, state):
    documents = {method: json.loads((output/method/"result.json").read_text(encoding="utf-8"))
                 for method in METHODS if (output/method/"result.json").exists()}
    rows = []
    for method, doc in documents.items():
        for split in ("validation", "test"):
            metrics = doc[split]
            rows.append({"method": method, "split": split, "n_samples": metrics["n_samples"],
                         **{key: metrics[key] for key in ("accuracy", "f1_weighted", "f1_pos", "auc", "threshold")},
                         "threshold_source": doc["threshold_source"], "primary_variant": doc.get("primary_variant", ""),
                         "runtime_s": doc["runtime_s"]})
    save_json(output/"six_methods_summary.json", rows)
    save_csv(output/"six_methods_summary.csv", rows)
    if len(documents) != 6:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [LABELS[METHODS.index(m)] for m in documents]
    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    positions = np.arange(6)
    for ax, split in zip(axes, ("validation", "test")):
        ax.bar(positions-.18, [d[split]["f1_weighted"] for d in documents.values()], .36, label="Weighted F1")
        ax.bar(positions+.18, [d[split]["f1_pos"] for d in documents.values()], .36, label="Positive F1")
        ax.set_xticks(positions, names, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title(f"BQ {split} (8,620 pairs)")
        ax.legend()
    figure.tight_layout()
    figure.savefig(output/"six_methods_comparison.png", dpi=160)
    plt.close(figure)
    figure, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (method, doc) in zip(axes.flat, documents.items()):
        matrix = doc["test"]["confusion_matrix"]
        ax.imshow(matrix, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i][j]), ha="center", va="center", fontsize=13,
                        color="white" if matrix[i][j] > np.max(matrix)*.6 else "black")
        ax.set_xticks([0, 1], ["Different", "Similar"])
        ax.set_yticks([0, 1], ["Different", "Similar"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(LABELS[METHODS.index(method)], fontsize=10)
    figure.tight_layout()
    figure.savefig(output/"test_confusion_matrices.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=ROOT/"data/bq_corpus")
    parser.add_argument("--bert_path", type=Path)
    parser.add_argument("--checkpoint_dir", type=Path, default=ROOT/"outputs/checkpoints")
    parser.add_argument("--checkpoint_tag", default="bq_corpus_10k_20261130")
    parser.add_argument("--output_dir", type=Path, default=ROOT/"outputs/bq_six_methods_20261202")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--train_missing", action="store_true", help="缺少权重时先执行3轮训练")
    args = parser.parse_args()
    args.data_dir = args.data_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    if any(m.startswith("biencoder") or m == "crossencoder" for m in args.methods):
        if args.bert_path is None or not args.bert_path.is_dir():
            parser.error("评估 BERT 方法需要有效的 --bert_path")
        args.bert_path = args.bert_path.resolve()
        os.environ["TEXT_MATCHING_BERT_PATH"] = str(args.bert_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir/"run_state.json"
    if state_path.exists():
        raise FileExistsError(f"结果目录已有运行记录，请换用新的 --output_dir: {args.output_dir}")
    train_path = args.data_dir/"train.jsonl"
    if not train_path.exists():
        candidates = sorted(args.data_dir.glob("train_sample_*.jsonl"))
        if len(candidates) != 1:
            raise ValueError("采样训练文件不唯一")
        train_path = candidates[0]
    data_paths = {"train": train_path, "validation": args.data_dir/"validation.jsonl", "test": args.data_dir/"test.jsonl"}
    data = {key: load_jsonl(path) for key, path in data_paths.items()}
    for split, examples in data.items():
        if not examples or any(type(r["label"]) is not int or r["label"] not in (0, 1) for r in examples):
            raise ValueError(f"{split} 标签必须为0/1，且数据集不能为空")
    manifest = {split: {"path": str(path), "sha256": sha256(path), "n_samples": len(data[split]),
                        "positives": int(labels(data[split]).sum())} for split, path in data_paths.items()}
    save_json(args.output_dir/"dataset_manifest.json", manifest)
    state = {"status": "in_progress", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
             "argv": sys.argv, "environment": _env_info(), "tasks": []}
    save_json(state_path, state)
    for method in args.methods:
        started = time.perf_counter()
        print(f"START {method}", flush=True)
        task = {"method": method, "status": "in_progress", "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        state["tasks"].append(task)
        save_json(state_path, state)
        directory = args.output_dir/method
        directory.mkdir(parents=True, exist_ok=True)
        try:
            if method in ("bm25", "edit_distance", "tfidf_svm"):
                result = evaluate_baseline(method, data, directory)
            else:
                result = evaluate_bert(method, args, data, directory)
            result.update({"method": method, "dataset": "bq_corpus", "data_manifest": manifest,
                           "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                           "runtime_s": round(time.perf_counter()-started, 3)})
            save_json(directory/"result.json", result)
            task.update({"status": "completed", "runtime_s": result["runtime_s"]})
            print(f"DONE {method}, {result['runtime_s']:.1f}s", flush=True)
        except Exception as error:
            task.update({"status": "failed", "error": str(error)})
            state["status"] = "failed"
            save_json(state_path, state)
            raise
        save_json(state_path, state)
    summarize(args.output_dir, state)
    state.update({"status": "completed", "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    save_json(state_path, state)
    print(f"ALL COMPLETED: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
