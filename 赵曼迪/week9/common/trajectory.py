"""
统一的轨迹（trajectory）格式。

为什么多种接入方式（本版是 Function Call / CLI）要共用同一份结构：
  前端只有一套，评测脚本也只有一套。若每种方式各写一份日志格式，
  前端要写三个渲染分支、评测要写三套解析，后面每加一种接入方式就再翻一倍。

"""

from dataclasses import dataclass, field, asdict
from typing import Any

# 工具失败的三种类型。定成有限枚举而不是自由文本：如果今天写 `"超时"`、明天写 `"请求超时"`，前端就要维护一张同义词表，评测也算不清"失败恢复率"。枚举是接口契约。
ERROR_TYPES = ("exec_error", "empty", "timeout")  #`exec_error` ：调用本身出错 ，例：HTTP 503、连接被重置、参数不合法 ；方案：换工具、换参数、或如实说明
#`empty` ：接口正常但没有这个数据 ，例：查 `sh999999` 返回空串 ；方案：换实体/换问法，不要编  
#`timeout` ：超时 ，例：汇率接口 2.3s 接近上限 ；方案：重试一次，不行就换工具 
#计算器版说明：工具是纯本地计算，实际只会出现 `exec_error`（除零、表达式非法、跨类别换算），
#`timeout` 与 `empty` 保留下来只是为了让轨迹格式和原项目完全对位，方便对照着读。

@dataclass
#如果不用@dataclass，需要写：
#class Step:
    # def __init__(self, step, thought="", tool="", args=None, ...):
    #     self.step = step
    #     self.thought = thought
    #     ...
#现在只写字段名和类型，它把"填表"这件事做完
class Step:
    """一次「模型决策 → 工具执行 → 拿到观察」的完整往返。"""
    step: int                                                       #字段声明：名字 `step`，类型 `int`;注意：`dataclass` 里"没有默认值"的字段必须写在"有默认值"的字段前面
    thought: str = ""                                               #模型在这一步之前"说的话"（`message.content`）。可能为空（模型直接就要调工具）
    tool: str = ""                                                  #调用的工具名，比如 `"convert_unit"`
    args: dict[str, Any] = field(default_factory=dict)              #field:dataclasses 提供的一个"字段配置器"，用来告诉 @dataclass：这个字段的默认值不要直接存，而是按我说的方式生成
                                                                    #default_factory: 属于 Python 标准库 dataclasses 中 field() 的一个参数名，创建一个工厂函数：即任何满足“零参数、可调用、返回一个值”的对象
                                                                    #default_factory=dict 传递的是模具，并未传递成品。dataclass 拿到模具，等需要默认值时调用一次 模具()，得到一个新字典
    observation: str = ""                                           #工具返回的消息文本，见tool/messages
    ok: bool = True                                                 #这一步成功没有。**默认 `True`** 反映一个观点："没标失败就是成功"
    error_type: str | None = None                                   #失败类型，取值必须是 `ERROR_TYPES` 里那三个之一，成功时是 `None`
    latency_ms: int = 0                                             #这一步工具执行耗时（毫秒）。注意**不含模型思考时间**
    tokens: dict[str, int] = field(default_factory=dict)            #本轮 token 消耗，形如 `{"prompt": 812, "completion": 57}`

    def to_dict(self) -> dict:
        return asdict(self)    #`asdict(self)`：把 dataclass 实例转成**普通字典**下游要 JSON
    #返回的样子大概：
    #  ```json
    # {"step": 1, "thought": "需要先拿到实时价格", "tool": "get_stock_quote",
    # "args": {"symbol": "600519"}, "observation": "【行情】…", "ok": true,
    # "error_type": null, "latency_ms": 312, "tokens": {"prompt": 812, "completion": 57}}


@dataclass
class Trajectory:
    """一次完整问答的轨迹。"""
    question: str    #`question`：用户原话
    mode: str     # `mode`：哪种接法（本版是 `"function_call"` / `"cli"` / `"no_tools"`），这两个没有默认值，所以必须调用时传（`Trajectory(question=..., mode=...)`）
    steps: list[Step] = field(default_factory=list)  #一个装着 `Step` 的列表，这是整条轨迹的主体：`steps[0]` 是第一步，`steps[-1]` 是最后一步
    final_answer: str = ""   #模型最终给用户的回答（收尾那一轮 `message.content`）
    total_ms: int = 0        #从开始到结束的**墙钟总耗时**
    total_tokens: dict[str, int] = field(default_factory=dict)    #**只记最后一轮**的 usage（真实成本统计应该累加每一轮）

    def add(self, step: Step) -> None:
        self.steps.append(step)
    # - 往列表末尾加一步。**为什么要包一层 `add` 而不是直接 `traj.steps.append(...)`**：
    # 以后想加"超过 20 步就报警"之类的逻辑，只改这里一处。这叫"给数据结构留一个入口"。

    @property   #@property 把这个函数登记成类上的一个 property 对象，读取属性时自动调用 ：例traj是Trajectory类生成的实例，traj.step_count=返回值
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.steps if not s.ok)  #失败的个数

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "mode": self.mode,
            "steps": [s.to_dict() for s in self.steps],  #把每个 `Step` 转成字典，得到 `list[dict]`
            "final_answer": self.final_answer,
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens,
            "step_count": self.step_count,
            "error_count": self.error_count,
        }
    #- **为什么这里不直接 `asdict(self)`**：因为 `asdict` 不知道 `step_count` / `error_count`
    #这两个 `@property`（它们不在字段列表里）。手动写，就能把"算出来的指标"也塞进 JSON。


# 1. `Step` = 一步，`Trajectory` = 一整条（含 `list[Step]`）。
# 2. `field(default_factory=list/dict)` 是**必须**的，写 `= []` 会让所有实例共享同一个容器。
# 3. `@property` 让 `traj.step_count` 像属性一样用，但每次都重新计算。
# 4. `to_dict()` 转普通字典才能 `json.dumps`；两种 `to_dict` 写法不同
#    （`Step` 用 `asdict`，`Trajectory` 手写以带上统计值）。