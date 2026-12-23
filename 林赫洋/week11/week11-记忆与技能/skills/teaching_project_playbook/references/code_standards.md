# 代码规范

---

## 1 脚本头：告诉别人这段代码为什么存在

每个入口脚本开头一段 docstring，四件事：

```python
"""
一行描述这个脚本做什么。

教学重点：
  1. 这个概念在代码里对应哪一段
  2. 哪个超参是这一节真正要理解的

使用方式：
  python script_name.py
  python script_name.py --arg value

依赖与环境变量：
  pip install xxx
  export LLM_API_KEY="sk-xxx"
"""
```

**为什么要写「教学重点」**：读者不是要跑这个脚本，是要从里面学一个概念。
直接告诉他「第 3 步那 20 行才是这节的重点」，比让他读 400 行强得多。

---

## 2 注释：解释为什么，不是念代码

**判据**：删除这条注释，读者会不会少知道一件事？

```python
# 加 1 再赋值            ← 删了不影响理解，是废话
# 共享 embedding 与输出层权重，省参数且提升效果   ← 有信息
# 这里不能用 inplace，会污染上一层还在用的张量     ← 有信息
```

**重点注释**：关键超参为什么取这个值、反直觉的写法、边界与异常处理、与主线概念呼应的那几行。

**不给废话加注释**。一行一个 `x = x + 1` 配一行注释，只会让真正的重点被淹掉。

---

## 3 LLM 调用：统一 OpenAI 兼容 + 环境变量

```python
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),      # 可为 None（用官方默认）
    default_headers=json.loads(os.getenv("LLM_EXTRA_HEADERS") or "{}"),
)

resp = client.chat.completions.create(
    model=os.getenv("LLM_MODEL", "deepseek-chat"),
    messages=messages,
    temperature=0,
)
```

为什么要这样写：

- **不硬编码 Key**：Key 进代码就必然进版本库，一次泄露全组作废。
- **只依赖 OpenAI 兼容协议**：同一份代码能指向官方 API、自建 vLLM、任何中转网关，只改三个环境变量。
- **额外请求头走可选环境变量**：有的网关要求额外 header，写死在代码里就换不了。
- **关思考模式也走环境变量**：推理模型默认会先输出一大段思考，把「只输出类别名」这类 prompt 冲掉。
  统一用 `LLM_DISABLE_THINKING` 控制，不要在每个脚本里各写一套。

### 必须处理的三件事

写代码默认「**API 可能连不上**」：

| 情况 | 处理 |
|---|---|
| 超时 | 设超时 + 有限次重试；重试要换参数，不要原样重试 |
| 非 200 | 把状态码和响应体前 200 字打出来，不要吞掉 |
| 空正文 | 明确报「返回为空」并给出可能原因（常见：`max_tokens` 太小被思考 token 吃掉） |

**断网时给清楚的报错，不要崩，也不要编一个看起来合理的答案。**

---

## 4 Embedding：默认本地推理

| 方案 | 优点 | 代价 |
|---|---|---|
| 本地模型（推荐） | 离线可用、零调用成本、数据不出本机 | 首次下权重、占算力 |
| 云端 API | 不用下权重 | 断网即废、按量计费、数据出本机 |

选本地之后，有两件事必须一起做：

1. **索引按模型分目录存放**，写入/查询前校验维度；不匹配直接报错，不要静默降级成错数据。
2. **换模型后所有相似度阈值重新标定**：分布变了，旧阈值（如 `0.25`）不再适用。
   跑一批「应命中 / 应拒绝」样本，把新分布记进文档。

> 「换 embedding 之后效果变差了」十次里有八次是**没重建索引**或**阈值没重标**，而不是模型变差。

---

## 5 批处理

- 批大小是**性能调优参数**，不是接口限制。显存不够就调小，别去改别的。
- 长文本先看 token 长度，必要时限制最大长度（默认 512），否则建索引会明显变慢。
- **每 100 批打一次进度**。长时间无输出的脚本，用户会以为卡死然后杀掉——而它其实快跑完了。

---

## 6 可选组件：优雅降级

```python
try:
    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder(model_path)
except Exception:
    logger.warning("Reranker 未加载，降级为直接截断 Top-K")
    reranker = None
```

判据：**这个组件挂了，主流程还能不能给出有用的结果？**

- 能 → 降级 + 日志，继续跑。
- 不能 → 启动时就明确报错退出，不要跑到一半才崩。

不要 `try: ... except: pass`。降级一定要有日志，不然用户会以为「这就是它的正常效果」。

---

## 7 库版本兼容：改代码，不动依赖

**以机器上实际安装的版本为准。** 遇到 API 不兼容，在代码层适配，不要降版本或锁死版本。

步骤：`pip show <库>` 确认版本 → 查该版本变更 → 改代码 → **把这一条记进项目的踩坑表**。

常见（版本敏感）雷区：

| 库 | 变化 | 修法 |
|---|---|---|
| transformers 5.x | `BertModel` 默认返回 tuple | `self.bert(..., return_dict=True)` |
| transformers 5.x | `torch_dtype` 废弃 | 改 `dtype=` |
| transformers 5.x | `apply_chat_template` 返回 BatchEncoding | `return_dict=True`，取 `encoding["input_ids"]` |
| PyTorch 2.6 | `torch.load` 默认 `weights_only=True` | 本地可信文件显式传 `weights_only=False` |
| matplotlib 3.9+ | `boxplot(labels=)` 改名 | 改 `tick_labels=` |
| datasets 4.0 | 移除 dataset script | 换 parquet 格式的仓库 |
| sklearn | `f1_score()` 默认 `average="binary"` | **永远显式写** `average="weighted"` 或 `"binary", pos_label=1` |

最后一条的坑特别隐蔽：两列指标名字不同、数值却可能恰好一样，直到某天才发现口径写错了。

---

## 8 日志：别人不在现场时，日志就是唯一的老师

训练/评测类项目必须留可复看的日志：

| 文件 | 内容 |
|---|---|
| `outputs/logs/<method>_train.json` | 参数、每轮 loss/验证/耗时、总耗时、参数量、峰值显存 |
| `outputs/logs/<method>_steps.jsonl` | 每 N 步一行（`--log_every` 可调） |
| `outputs/logs/<method>_console.log` | 完整控制台输出 |

纯评测方法写 `<method>_eval.json` + `<method>_console.log` 就够。

**理由**：学习者课后靠日志看过程，出问题也先翻日志。没有日志的项目，等于只有作者本人能讲。

**写日志的三个纪律**：

1. 写**参数**，不只写结果——不然三个月后你也不知道这数字是哪次跑出来的。
2. 写**溯源字段**（基座模型、数据版本），对比脚本遇到缺字段的产物**拒绝纳入**，不要靠人记得「这文件是旧的」。
3. 别把预算/超参写死在文案里（图标题写「1 epoch」而实际跑 3 epoch）。能读就读。
