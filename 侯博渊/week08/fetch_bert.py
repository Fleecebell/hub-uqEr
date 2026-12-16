# -*- coding: utf-8 -*-
"""
把 bert-base-chinese 拉到 code/pretrain_models/bert-base-chinese/（离线课堂自备模型）

为什么需要这个脚本：
  本目录（交付包）**不含模型权重**，而 common/model_paths.py 又明确不联网下载。
  作业要在本机跑训练，就必须先有这份权重。课程群给的 pretrain_models/ 不在手边时，
  用这个脚本从镜像站拉一份，落到 resolve_model_path() 会自动命中的位置。

实现上的两个注意点（不是随手写的）：
  1. **断点续传**：400 MB 的文件 Nextcloud/学校网络经常断。先写 `.part`，重跑时用
     Range 从断点继续，完成后才改名，避免留下一个"看起来存在但半截"的权重文件
     （common/model_paths.py 里 _is_model_dir 只检查文件存在，半截文件会让后面报错很怪）。
  2. **TLS**：hf-mirror 对大文件会 302 到 cas-bridge.xethub.hf.co，该域在本机证书链
     校验失败（企业代理/根证书缺失）。这里用 verify=False 只针对下载流，并在下载后
     做结构校验（config / vocab / safetensors 键数）来兜底完整性 —— 不校验就写进模型
     目录才是危险的做法。

使用方式（在 code/ 下执行）：
  python week08/fetch_bert.py
  python week08/fetch_bert.py --verify        # 打开证书校验（证书链正常时用）
  python week08/fetch_bert.py --check-only    # 只校验已有的模型目录

依赖：pip install requests safetensors
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
import urllib3

urllib3.disable_warnings()

# Windows 控制台默认 GBK，直接 print "✓" 会 UnicodeEncodeError；
# 统一把 stdout/stderr 切到 UTF-8（写日志文件也是 UTF-8，保持一致）
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]          # <项目>/code
DEFAULT_DEST = ROOT / "pretrain_models" / "bert-base-chinese"
DEFAULT_ENDPOINT = "https://hf-mirror.com"
REPO = "bert-base-chinese"

# 只拉推理/训练必需的几个文件；不拉 .gitattributes / README / onnx 等
FILES = [
    ("config.json", 700),
    ("vocab.txt", 110_000),
    ("tokenizer_config.json", 100),
    ("tokenizer.json", 270_000),
    ("model.safetensors", 412_000_000),
]


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024


def download_file(url: str, dest: Path, verify: bool) -> None:
    """带断点续传的单文件下载，先写 .part 再原子改名。"""
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and part.exists():
        part.unlink()

    for attempt in range(1, 6):
        have = part.stat().st_size if part.exists() else 0
        # Accept-Encoding: identity 很关键 —— 否则 requests 自动解 gzip，
        # Content-Length 是压缩后的大小，和落盘字节数对不上（config.json 就是 624 vs 324）
        headers = {"Accept-Encoding": "identity"}
        if have:
            headers["Range"] = f"bytes={have}-"

        try:
            with requests.get(url, headers=headers, stream=True, timeout=60,
                              verify=verify, allow_redirects=True) as r:
                if r.status_code == 416:               # 断点正好等于文件末尾
                    part.replace(dest)
                    print(f"  OK {dest.name}  {human(dest.stat().st_size)}", flush=True)
                    return
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")

                total = None
                cr = r.headers.get("Content-Range")
                if cr and "/" in cr:
                    total = int(cr.split("/")[-1])
                elif r.headers.get("Content-Length"):
                    total = int(r.headers["Content-Length"]) + (have if r.status_code == 206 else 0)
                enc = (r.headers.get("Content-Encoding") or "identity").lower()

                mode = "ab" if (r.status_code == 206 and have) else "wb"
                if mode == "wb":
                    have = 0
                t0 = time.time()
                done = have
                next_tick = 0
                with open(part, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - t0 > 5 and done >= next_tick:
                            speed = (done - have) / max(time.time() - t0, 1e-6)
                            pct = f" ({done/total*100:.1f}%)" if total else ""
                            print(f"    {human(done)}{pct}  {human(speed)}/s", flush=True)
                            next_tick = done + 60 * 1024 * 1024

            size = part.stat().st_size
            if total and enc == "identity" and size != total:
                raise RuntimeError(f"大小不符：期望 {total}，实际 {size}")
            part.replace(dest)
            print(f"  OK {dest.name}  {human(dest.stat().st_size)}", flush=True)
            return
        except Exception as e:
            print(f"  [{attempt}/5] {dest.name} 失败：{type(e).__name__}: {str(e)[:160]}",
                  flush=True)
            if attempt == 5:
                raise
            time.sleep(2 * attempt)


def check_model_dir(path: Path) -> bool:
    """结构校验：比"文件存在"更能证明这是能用的一份权重。"""
    ok = True
    cfg = path / "config.json"
    if not cfg.exists():
        print(f"  ✗ 缺 config.json"); ok = False
    else:
        try:
            c = json.loads(cfg.read_text(encoding="utf-8"))
            print(f"  config: {c.get('model_type')} hidden={c.get('hidden_size')} "
                  f"layers={c.get('num_hidden_layers')} vocab={c.get('vocab_size')}")
        except Exception as e:
            print(f"  ✗ config.json 解析失败：{e}"); ok = False

    vocab = path / "vocab.txt"
    if not vocab.exists():
        print("  ✗ 缺 vocab.txt"); ok = False
    else:
        n = sum(1 for _ in vocab.open(encoding="utf-8"))
        print(f"  vocab.txt: {n:,} 行")
        ok = ok and n > 20000

    try:
        from safetensors import safe_open
        with safe_open(path / "model.safetensors", framework="pt") as f:
            keys = list(f.keys())
        print(f"  model.safetensors: {len(keys)} 个张量，"
              f"首键 {keys[0] if keys else '(空)'}")
        ok = ok and len(keys) > 100
    except FileNotFoundError:
        print("  ✗ 缺 model.safetensors")
        ok = False
    except Exception as e:
        print(f"  ✗ safetensors 读取失败：{e}")
        ok = False

    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="下载 bert-base-chinese 到 pretrain_models/")
    ap.add_argument("--dest", default=str(DEFAULT_DEST), type=str)
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT, type=str,
                    help="镜像地址；官方 huggingface.co 在国内通常不通")
    ap.add_argument("--repo", default=REPO, type=str)
    ap.add_argument("--verify", action="store_true",
                    help="开启 TLS 证书校验（默认关闭：镜像的大文件 CDN 证书链本机不认）")
    ap.add_argument("--check-only", action="store_true", help="只校验，不下载")
    ap.add_argument("--force", action="store_true", help="已存在也重新下载")
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    if args.check_only:
        print(f"校验 {dest}")
        return 0 if check_model_dir(dest) else 1

    print(f"目标目录：{dest}")
    print(f"镜像：{args.endpoint}  TLS 校验：{'开' if args.verify else '关'}")
    t0 = time.time()
    for name, _ in FILES:
        target = dest / name
        if target.exists() and not args.force:
            print(f"  跳过（已存在）{name}  {human(target.stat().st_size)}")
            continue
        url = f"{args.endpoint}/{args.repo}/resolve/main/{name}"
        print(f"  下载 {name} ...")
        download_file(url, target, verify=args.verify)

    print(f"\n耗时 {time.time()-t0:.1f}s，开始结构校验：")
    ok = check_model_dir(dest)
    print("\n结果：" + ("✓ 模型目录可用" if ok else "✗ 校验未通过，请重跑"))
    if ok:
        print("  resolve_model_path 会自动命中该目录（code/pretrain_models/bert-base-chinese）。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
