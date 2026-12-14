# 计算器 Agent（原 week9 架构的换工具版）

> 把原项目的 **6 个联网行情工具** 换成 **3 个本地计算工具**，
> 其余架构（循环 / 协议 / 轨迹 / 消息规范）**原样保留**。
> 目的：证明「换工具不需要动循环」——这也是原项目的核心结论。

---

## 1. 它是什么

```
你问：把 3.5 公里换成英里，再乘以 2 是多少？
   ↓
模型决定：先调 convert_unit(3.5, km, mi)
工具返回：3.5 km = 2.174799 mi
模型决定：再调 calculate("2.174799*2")
工具返回：= 4.349598
模型收尾：3.5 公里约 2.1748 英里，乘以 2 约 4.3496 英里
```

**没有任何网络请求**（工具层纯本地），只有模型调用需要联网。

---

## 2. 目录结构

```
week9/
├── main.py                      # 命令行入口（两种接法 + --json）
├── selftest.py                  # 离线自检：工具 + 循环（26 项，不联网、不用 Key）
├── requirements.txt
├── README.md
├── 与原版差异说明.md
├── common/
│   ├── llm_client.py            # 与原项目相同（只认环境变量）
│   └── trajectory.py            # 与原项目相同（Step / Trajectory）
├── harness/
│   └── react.py                 # 主循环，结构与原项目一致；只换了系统提示词
├── tools/
│   ├── registry.py              # 3 个工具的 schema + dispatch（永不抛异常）
│   ├── calc.py                  # calculate / percentage（AST 安全求值）
│   ├── units.py                 # convert_unit（长度/质量/温度）
│   └── messages.py              # ok/empty/fail/param 四个消息构造器
└── modes/
    ├── function_call/runner.py  # 接法一：进程内函数
    └── cli/
        ├── runner.py            # 接法二：子进程 + 子命令白名单
        └── toolcli.py           # 可脱离 Agent 单独敲的命令行工具
```

---

## 3. 安装

```powershell
cd D:\AI\week9\week9
python -m pip install -r requirements.txt -i https://mirrors.cloud.tencent.com/pypi/simple --trusted-host mirrors.cloud.tencent.com
```

需要 `openai>=1.40`（其它依赖它自带）。

---

## 4. 三种跑法

### ① 离线自检（不需要 Key，先跑这个）

```powershell
python selftest.py
```

期望最后一行：`全部通过：工具与循环都正常，可以接真实模型了。`

它验证了 26 件事，其中关键几项：
- 表达式求值正确；除零 / 括号不配对 / 危险表达式（`__import__`）都被拦；
- 单位换算正确；跨类别（kg→mi）与未知单位都返回 `exec_error`；
- 用**假 LLM** 驱动循环：两步编排、失败恢复、步数耗尽后的兜底收尾都正常；
- 消息协议正确：`assistant.tool_calls` 整条回填、`tool_call_id` 对得上。

### ② 单独用工具（先确认工具本身没问题）

```powershell
python modes/cli/toolcli.py calc --expression "(12.5+7.5)*3"
python modes/cli/toolcli.py pct --part 45 --whole 200
python modes/cli/toolcli.py convert --value 3.5 --from km --to mi
```

### ③ 让 Agent 跑（需要 Key）

```powershell
$env:LLM_API_KEY = "sk-你的key"

python main.py "计算 (12.5+7.5)*3"
python main.py "把 3.5 公里换成英里，再乘以 2 是多少"
python main.py "45 占 200 的百分之几" --json
python main.py "100 摄氏度是多少华氏度" --mode cli
```

---

## 5. 环境变量（与原来一致）

| 变量 | 必填 | 默认 |
|---|---|---|
| `LLM_API_KEY`（或 `DEEPSEEK_API_KEY`） | ✅ | — |
| `LLM_BASE_URL` | | `https://api.deepseek.com` |
| `LLM_MODEL` | | `deepseek-v4-flash` |
| `LLM_EXTRA_HEADERS` | | 空（JSON 字符串） |

---

## 6. 三个工具

| 工具 | 参数 | 能干什么 |
|---|---|---|
| `calculate` | `expression` | 四则、`//`、`%`、`**`、括号、`sqrt/abs/round/floor/ceil/min/max` |
| `percentage` | `part`, `whole` | 求占比（百分数，分母不能为 0） |
| `convert_unit` | `value`, `from_unit`, `to_unit` | 长度/质量/温度，也认中文单位名 |

**为什么不用 `eval()`**：模型可以被诱导输出任意字符串，`eval` 等于把机器交出去。
这里用 `ast` 解析成语法树，只允许「数字 + 白名单运算符 + 白名单函数」，
并限制指数大小（`|exp| ≤ 64`）和结果绝对值（`≤ 1e15`）。

---

## 7. 加一个新工具要改哪里（3 处）

```
1. 写实现：tools/calc.py 或 tools/units.py 里加一个函数，返回
   {"ok": bool, "content": str, "error_type": str|None, "latency_ms": int, "data": ...}
2. 注册：tools/registry.py 的 TOOL_IMPLS 里加 "名字": 函数
3. 描述：TOOL_SPECS 里加一段 schema（description 是写给模型看的！）
```

如果还要支持 CLI 模式，再改 `modes/cli/toolcli.py`（加子命令）+ `modes/cli/runner.py`（加白名单）。
**`harness/react.py` 一行都不用动**——这就是原项目想证明的事。

---

## 8. 设计要点（和原项目一脉相承）

1. **循环与工具无关**：`react.py` 只认 `openai_tools()` 和 `call()` 两个方法。
2. **工具返回 = 提示词**：`messages.py` 保证带单位、带来源、带"下一步"。
3. **失败是数据不是异常**：`dispatch()` 永不抛异常，统一返回 `error_type`。
4. **步数兜底**：`max_steps` 用尽后会再给一次 `tools=None` 的收尾调用。
5. **CLI 安全边界**：`shlex` 拆参 + 子命令白名单 + 列表传参（不过 shell）。
