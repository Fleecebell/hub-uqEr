"""
统一的 LLM 客户端。

设计原则：
  1. 只依赖 OpenAI 兼容接口，base_url / api_key / model 全部走环境变量，
     这样换服务商（官方 DeepSeek、自建 vLLM、任意兼容网关）不需要改一行代码；
  2. 默认值就是官方地址，交付给学生时开箱即用；
  3. 额外请求头（部分网关需要）通过 LLM_EXTRA_HEADERS 以 JSON 注入，
     不写死在代码里，避免把私有环境信息带进交付物。

环境变量：
  LLM_API_KEY        必填。也接受 DEEPSEEK_API_KEY 作为别名，方便直接复用官方习惯
  LLM_BASE_URL       默认 https://api.deepseek.com
  LLM_MODEL          默认 deepseek-v4-flash
  LLM_EXTRA_HEADERS  可选，JSON 字符串，如 '{"X-Model-Provider-Id":"deepseek"}'
  LLM_DISABLE_THINKING  设为 1 时关闭部分推理模型的思考模式（避免思考 token 吃掉 max_tokens）
"""

import json
import os
from functools import lru_cache  ## 标准库：缓存函数返回值

from openai import OpenAI  ## 第三方库：OpenAI 官方 SDK（DeepSeek 兼容它）


class LLMConfigError(RuntimeError):  #RuntimeError：（运行时错误）类；让main.py调用llm_client.get_client()时遇到问题可以精准匹配呢问题
    """缺少必要配置时抛出，让错误在启动阶段就暴露，而不是在调用的地方变成难懂的 401。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}  #判断传参对应的环境变量去空格转转小写后是否在{"1", "true", "yes", "on"} 里


@lru_cache(maxsize=1)
# `@` 开头的那行叫**装饰器**：它把下面的函数"包"一层再交出来；`@lru_cache(maxsize=1)`：缓存装饰器。这个函数的返回值只缓存 1 份。
# 效果：第一次调 `get_client()` 会真的执行函数体、创建 `OpenAI` 对象，第二次以后，直接返回上次那个对象，函数体一行都不执行。
# 好处：省一次环境变量解析、`OpenAI()` 对象内部带连接池**，复用它能省掉每次重新握手（TLS）的开销、也保证全局只有一个客户端（单例）；坏处：但改了环境变量之后，`get_client()` 不会重新读，改 `LLM_API_KEY` 需要重启进程
def get_client() -> OpenAI:   #-> OpenAI:这个函数的返回值类型是 `OpenAI` 类的实例**。
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")  #先看 `LLM_API_KEY`，没有再退到官方的 `DEEPSEEK_API_KEY`
    if not api_key:
        raise LLMConfigError(
            "未配置 API Key。请设置 LLM_API_KEY（或 DEEPSEEK_API_KEY）环境变量后重试。"
        )

    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")

    # 额外请求头用 JSON 传入而不是硬编码：不同网关的鉴权/路由头各不相同，
    # 写死在代码里会让交付物带上私有环境信息。
    extra_headers = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()  #LLM_EXTRA_HEADERS:可选，JSON 字符串，如 '{"X-Model-Provider-Id":"deepseek"}'
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)  #把 JSON **字符串**变成 Python **字典**
        except json.JSONDecodeError as e:  #只捕"JSON 格式错"这一种
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e  #`raise ... from e`：**异常链**。意思是"因为我捕获的这个 `e`，所以抛出新异常"

    return OpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None)  #实例化一个 LLM 客户端对象。`default_headers` ：每次请求都附带的额外请求头


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")#单独一个函数，不在 `get_client` 里一起读：模型名可能每次调用都不同（比如以后做"多模型对照"），不适合被 `lru_cache` 冻住


def build_extra_body() -> dict:
    """
    构造请求的 extra_body。

    推理模型（如开启思考的 Qwen3 / deepseek 系列）会先输出一大段思考 token；
    max_tokens 给小了会被思考吃光、正文变空。演示场景里关掉更省时省钱。
    """
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}} #`{"chat_template_kwargs": {...}}`：这是 vLLM / 部分推理模型用来控制"是否输出思考过程"的约定字段。


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0):  #`messages` | `list[dict]` | 对话历史：`[{"role":"system","content":"..."}, {"role":"user",...}]` ；list[dict] | None`：要么是列表，要么是 `None`
    """
    单次对话调用。返回 (message, usage)。

    temperature 默认 0：这一讲要演示「同一个问题、同一条轨迹」，
    用默认温度会让演示结果在课堂上飘，学生以为是 bug。
    """
    client = get_client()
    kwargs = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
    } # `kwargs` 是"关键字参数字典"，准备攒起来最后一口气传给 SDK；因为后面有几项是**可选**的（tools / extra_body），所以攒着不直接调用，用字典可以按条件 `kwargs["x"] = ...` 往下塞
    if tools:
        kwargs["tools"] = tools  #添加tools参数值
        kwargs["tool_choice"] = "auto" #告诉模型"你自己决定要不要调工具"。另外两个常见值：`"none"`（禁止调）、`"required"`（必须调）

    extra_body = build_extra_body()
    if extra_body:
        kwargs["extra_body"] = extra_body
    #resp 是服务返回给你的响应对象；`client.chat.completions.create(...)`：SDK 的三级调用链，对应 HTTP`POST {base_url}/chat/completions`。
    resp = client.chat.completions.create(**kwargs) #`**kwargs`：解包，把字典里的每个键值对变成"关键字参数"：`kwargs = {"model": "x"}` 时，`f(**kwargs)` 等价于 `f(model="x")`；
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,   #`resp` 是响应的**对象**（不是字典），所以用 `.` 取属性；
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,  #`getattr(对象, "属性名", 默认值)`：安全取属性，属性不存在就返回默认值。
    }
    return resp.choices[0].message, usage
    # - `resp.choices[0]`：响应里 `choices` 是一个列表（可以一次要多个候选），
    # 取第 0 个；`.message` 就是模型这一轮说的话。
    # - **返回的 `message` 对象里有什么**（harness/react用到）：
    # - `.content`：文本内容（模型说的话）；调工具时可能是 `""` 或 `None`
    # - `.tool_calls`：要不要调工具；不调时是 `None` 或 `[]`，`每个 tool_call` 上有 `.id`（调用编号）、`.function.name`（工具名）、`.function.arguments`（**参数字符串**，注意是字符串不是字典！）
    # - **返回 `usage` 干什么**：`react.py` 把它记进每一步，最后汇总成`traj.total_tokens`，用来算成本。


#1. **所有配置走环境变量**：`LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` / `LLM_EXTRA_HEADERS` /`LLM_DISABLE_THINKING`。
#2. `get_client()` 有 `@lru_cache(maxsize=1)`：整个进程只有一个客户端，改了环境变量要重启才生效。
#3. `chat()` 就三步：攒 `kwargs` → `**kwargs` 调用 SDK → 把 `message` 和 `usage` 拆出来返回。