"""
路径与模型配置：所有脚本共用一份，避免把本机路径写死在代码里。

这个文件只解决三件事：

  1. 数据在哪      data/chunks_target500.json（分块）、data/pdf/（原始 PDF 样例）
  2. 索引存哪      outputs/index_<模型名>/
  3. 模型在哪      本地 embedding 权重目录 —— 这一步最容易踩坑，见 find_model_dir()

为什么不能直接写 `Path("data/...")`：
  相对路径是按「你从哪个目录敲命令」解析的。`python build_index.py` 和在
  `common/` 里 import 这个模块时，当前目录可能是两个不同的地方，结果时对时错。
  所以统一用「从本文件位置向上推」的绝对路径（Path(__file__).resolve()），
  换台机器、换一层目录都不用改代码。

依赖：只用标准库。这个文件被所有脚本 import，必须零重量。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# ── 目录布局 ──────────────────────────────────────────────────────────────────
# 本文件在 common/ 下，所以项目根目录是它的上一级。
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
PDF_DIR = DATA_DIR / "pdf"

DEFAULT_CHUNKS_FILE = DATA_DIR / "chunks_target500.json"


# ── Embedding 模型注册表 ──────────────────────────────────────────────────────
# 与课上那个项目（第 10 周投研工作台）保持完全一致的两张「模型卡片」：
#   qwen3      1024 维，质量优先（权重约 1.2 GB）
#   bge-small   512 维，速度优先（权重约 95 MB）
#
# 为什么维度要在这里写死：
#   索引文件里存的向量长度必须和模型输出一致。换了模型却沿用旧索引时，
#   FAISS 会直接报「维度不符」——这是好事，比静默算出垃圾分数强。
#   所以建索引和查索引都要拿这张表校验一次。
EMBEDDING_MODELS: dict[str, dict] = {
    "qwen3": {
        "dir_name": "Qwen3-Embedding-0.6B",
        "hf_id": "Qwen/Qwen3-Embedding-0.6B",
        "dim": 1024,
        # 查询侧要拼的「任务指令」。Qwen3-Embedding 是 instruction-aware 模型，
        # 查询带指令、文档不带（这叫非对称编码），检索质量明显更好。
        "query_instruction": "给定一个中文检索问题，找出能够回答该问题的文档段落",
        "display_name": "Qwen3-Embedding-0.6B (1024 维)",
    },
    "bge-small": {
        "dir_name": "bge-small-zh-v1.5",
        "hf_id": "BAAI/bge-small-zh-v1.5",
        "dim": 512,
        "query_instruction": "为这个句子生成表示以用于检索相关文章：",
        "display_name": "bge-small-zh-v1.5 (512 维)",
    },
}

DEFAULT_MODEL_KEY = "qwen3"


# ── 本地模型目录定位 ──────────────────────────────────────────────────────────

def _is_model_dir(path: Path) -> bool:
    """
    目录里必须有真实权重文件才算「模型目录」。

    只看目录存在是不够的：下载中断会留下一个只有 config.json 的空壳目录，
    之后加载时会抛一个看不懂的 OSError。这里提前认定它不算数，
    好让搜索继续往下找一个能用的。
    """
    if not path.is_dir():
        return False
    if any(path.glob("*.safetensors")):
        return True
    return (path / "pytorch_model.bin").exists()


def find_model_dir(dir_name: str, model_dir: str | Path | None = None) -> Path:
    """
    按优先级找本地 embedding 模型目录，找不到就报错并给出下载命令。

    顺序（前面的优先）：
      1. 命令行显式传的 --model-dir（或函数参数）
      2. 环境变量 EMBED_MODEL_ROOT 指向的根目录下的 <dir_name>
      3. 本包内的 models/<dir_name>（学生把模型复制/软链到这里最省事）
      4. 从本包逐级向上找 pretrain_models/<dir_name>
      5. 再从本包逐级向上找 */pretrain_models/<dir_name>
         —— 兼容「课程根目录下并列若干项目目录、模型集中放在某一层」的目录树

    第 5 步看着啰嗦，实际很有用：把作业目录放在课程根目录下时，模型通常躺在
    <课程根>/pretrain_models/ 或 <课程根>/<某个项目>/pretrain_models/，
    不这样找就得让每个学生手工设一遍环境变量。

    找不到时**不自动联网下载**：课堂网络经常访问不了 HuggingFace，
    静默去下载会卡住几分钟再失败，报错信息还看不出是网络问题。
    宁可立刻告诉你「缺哪个模型、去哪个地址下」。
    """
    candidates: list[Path] = []

    if model_dir:
        candidates.append(Path(model_dir).expanduser())

    env_root = os.getenv("EMBED_MODEL_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root).expanduser() / dir_name)

    candidates.append(ROOT / "models" / dir_name)

    for parent in ROOT.parents:
        candidates.append(parent / "pretrain_models" / dir_name)
        # glob 只扫一层子目录，不会把整棵树翻一遍
        candidates.extend(sorted(parent.glob(f"*/pretrain_models/{dir_name}")))

    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if _is_model_dir(path):
            return path

    cfg = EMBEDDING_MODELS.get(
        next((k for k, v in EMBEDDING_MODELS.items() if v["dir_name"] == dir_name), ""), {}
    )
    hf_id = cfg.get("hf_id", dir_name)
    raise FileNotFoundError(
        f"没找到本地 embedding 模型目录：{dir_name}\n"
        f"找过这些位置：\n  " + "\n  ".join(str(c) for c in candidates) + "\n\n"
        f"任选一种方式放好：\n"
        f"  · 下载到本包的 models/ 下：models/{dir_name}/\n"
        f"  · 或设环境变量指向模型根目录：EMBED_MODEL_ROOT=<含 {dir_name} 的目录>\n"
        f"  · 或运行时指定：--model-dir <模型目录>\n\n"
        f"下载命令（ModelScope，国内可用）：\n"
        f"  modelscope download --model {hf_id} --local_dir models/{dir_name}\n"
    )


def index_dir_for(model_key: str, root: Path | None = None) -> Path:
    """
    索引目录按模型名分开存放。

    为什么不共用一个 outputs/index/：
      换了 embedding 模型就换了向量空间，旧索引对新模型毫无意义。
      分目录存之后，「建错的索引」不会被下一次查询悄悄读走。
    """
    return Path(root or OUTPUT_DIR) / f"index_{model_key}"


# ── LLM 配置（OpenAI 兼容）────────────────────────────────────────────────────
# 统一走环境变量，代码里不出现任何服务商地址之外的私有信息，
# 换官方 DeepSeek / 自建 vLLM / 任意 OpenAI 兼容网关都不用改代码。

class LLMConfigError(RuntimeError):
    """缺少必要配置时抛出，让错误在启动阶段就暴露，而不是在后面变成看不懂的 401。"""


def llm_settings() -> dict:
    """
    读环境变量，返回一份可直接喂给 ChatOpenAI 的配置。

    LLM_API_KEY         必填。也接受 DEEPSEEK_API_KEY（官方习惯）
    LLM_BASE_URL        默认 https://api.deepseek.com
    LLM_MODEL           默认 deepseek-v4-flash
    LLM_EXTRA_HEADERS   可选，JSON 字符串。部分网关需要额外请求头（如路由使用的
                        provider 头）。用环境变量传，不写进代码：
                        交付物里出现内网地址/密钥是最常见的「安全事故」。
    LLM_DISABLE_THINKING 设为 1 时尝试关闭推理模型的思考模式。
                        不关的话，思考 token 会先吃掉一大截，正文容易变空、
                        而且慢好几倍。用法见 rag_chain.build_llm()。
    """
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or ""
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    model = os.getenv("LLM_MODEL", "deepseek-v4-flash")

    extra_headers: dict = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"环境变量 LLM_EXTRA_HEADERS 不是合法 JSON：{e}") from e
        if not isinstance(extra_headers, dict):
            raise LLMConfigError("环境变量 LLM_EXTRA_HEADERS 必须是一个 JSON 对象")

    return {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "extra_headers": extra_headers,
        "disable_thinking": os.getenv("LLM_DISABLE_THINKING", "").strip().lower()
        in {"1", "true", "yes", "on"},
    }
