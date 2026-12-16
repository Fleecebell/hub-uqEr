# -*- coding: utf-8 -*-
"""
一键复现：并行跑三条实验臂 + 汇总（纯 Python，不受 PowerShell 执行策略限制）

为什么不只用 run_homework.ps1：
  Windows 默认执行策略（Restricted / AllSigned）会直接拒绝运行 .ps1，
  学生机器上经常第一步就卡住。这个脚本用 subprocess 起并行训练，跨平台、零策略依赖。

用法（在 code/ 下执行）：
  python week08/run_all.py                      # 三臂并行 + 汇总
  python week08/run_all.py --arms lcqmc          # 只跑一条
  python week08/run_all.py --limit_train 1000    # 缩预算快速验证流程
  python week08/run_all.py --no_report           # 只训练，不汇总

产物：与手动逐条执行完全一致（outputs/logs/homework_<src>_*、outputs/figures/homework_*），
另加一个总控日志 outputs/logs/_homework_master.log。
"""

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # -> code/
LOG_DIR = ROOT / "outputs" / "logs"
MASTER = LOG_DIR / "_homework_master.log"

_lock = threading.Lock()


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with _lock:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(MASTER, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)


def run_arm(arm: str, args, results: dict) -> None:
    cmd = [sys.executable, "-u", "week08/train_transfer.py",
           "--src", arm,
           "--limit_train", str(args.limit_train),
           "--dev_limit", str(args.dev_limit),
           "--epochs", str(args.epochs),
           "--batch_size", str(args.batch_size),
           "--max_length", str(args.max_length),
           "--torch_threads", str(args.threads)]
    t0 = time.time()
    log(f"启动 {arm}: " + " ".join(cmd[1:]))
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT))
        code = proc.returncode
    except Exception as e:                        # 起不来也不能让别的臂白跑
        code = -1
        log(f"{arm} 启动失败：{type(e).__name__}: {e}")
    results[arm] = {"exit": code, "seconds": round(time.time() - t0, 1)}
    log(f"结束 {arm}: exit={code} 用时 {results[arm]['seconds']}s")


def main() -> int:
    ap = argparse.ArgumentParser(description="三臂跨域迁移训练 + 汇总")
    ap.add_argument("--arms", nargs="*", default=["afqmc", "lcqmc", "bq"])
    ap.add_argument("--limit_train", default=6000, type=int)
    ap.add_argument("--dev_limit", default=2000, type=int)
    ap.add_argument("--epochs", default=1, type=int)
    ap.add_argument("--batch_size", default=32, type=int)
    ap.add_argument("--max_length", default=32, type=int)
    ap.add_argument("--threads", default=3, type=int)
    ap.add_argument("--no_report", action="store_true")
    args = ap.parse_args()

    log("================ 作业训练开始: " + (", ".join(args.arms) or "(无)") + " ================")
    log(f"预算: limit_train={args.limit_train} dev_limit={args.dev_limit} "
        f"epochs={args.epochs} batch={args.batch_size} max_len={args.max_length} "
        f"threads={args.threads}")

    results: dict = {}
    threads = [threading.Thread(target=run_arm, args=(arm, args, results), daemon=False)
               for arm in args.arms]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    bad = {k: v for k, v in results.items() if v["exit"] != 0}
    if bad:
        log(f"失败臂：{bad}")
        return 1

    if not args.no_report:
        log("================ 汇总 ================")
        rc = subprocess.run([sys.executable, "week08/report.py"], cwd=str(ROOT)).returncode
        if rc != 0:
            log(f"report.py 退出码 {rc}")
            return rc

    log("================ 全部结束 ================")
    log("提示：AFQMC 臂如需完全干净的阈值，再跑一次 "
        f"python week08/eval_holdout.py --src afqmc --limit_train {args.limit_train}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
