"""
命令行工具本体：把 registry 里的三个工具做成子命令。

这个文件可以**脱离 Agent 单独使用**，这一点很重要：
学生可以先用终端亲自敲一遍，确认工具真的能算出结果，再去看 Agent 怎么调它。
否则「工具」永远是个黑盒。

用法：
  python modes/cli/toolcli.py calc --expression "(12.5+7.5)*3"
  python modes/cli/toolcli.py pct --part 45 --whole 200
  python modes/cli/toolcli.py convert --value 3.5 --from km --to mi
"""

import argparse
import sys
from pathlib import Path

# 允许直接 `python toolcli.py` 运行（此时没有包上下文，需要手动加路径）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools import registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="toolcli",
        description="计算器工具命令行。Agent 走 CLI 模式时，它拼的就是这里的命令。",
    )
    sub = parser.add_subparsers(dest="command", required=True) #`add_subparsers`：让一个脚本有多种子命令，例：python modes/cli/toolcli.py calc --expression "(12.5+7.5)*3"  /  python modes/cli/toolcli.py convert --value 3.5 --from km --to mi
    #dest="command"`：解析结果里，子命令名存在 `args.command`，`required=True`：必须给一个子命令，否则报错                                                                                                   
    p = sub.add_parser("calc", help="数学表达式求值")   
    p.add_argument("--expression", required=True)   #这里的required=True：代表这个参数必传

    p = sub.add_parser("pct", help="求占比（百分数）")
    p.add_argument("--part", type=float, required=True)
    p.add_argument("--whole", type=float, required=True)

    p = sub.add_parser("convert", help="单位换算")
    p.add_argument("--value", type=float, required=True)
    # 命令行用 --from/--to 更好敲，但 dest 必须写成工具的真参数名
    # （from_unit / to_unit）：CLI 这一层没有 schema 帮我们做参数名映射，
    # 名字对不上就会在 dispatch 时报「参数不匹配」，而且模型会一直原样重试。
    p.add_argument("--from", dest="from_unit", required=True)   #dest="from_unit":命令行上叫 `--from`,但解析出来的属性名必须是 `from_unit`（工具的真参数名）
    p.add_argument("--to", dest="to_unit", required=True)

    args = parser.parse_args()
    params = {k: v for k, v in vars(args).items() if k != "command"}   # `vars(args)`：把 argparse 的结果对象变成**字典**（`{"command": "calc", "expression": "(12.5+7.5)*3"}`）

    # 子命令名 → 工具名。命令行用短名（calc）便于手敲，
    # 但内部仍映射到统一工具名，保证和另一种接入方式叫的一致。
    impl_name = {
        "calc": "calculate",
        "pct": "percentage",
        "convert": "convert_unit",
    }[args.command]   #command里的传参对应的工具名

    result = registry.dispatch(impl_name, params)   #此行及以下：调工具、打印内容。
    print(result.get("content", ""))
    if not result.get("ok"):
        print(f"\n[失败] error_type={result.get('error_type')}", file=sys.stderr)
        print(f"[调试] 工具返回值={result}", file=sys.stderr)   #计算器版的失败原因常藏在 data 里，多打一行方便自查
        return 1   #退出码 1：让父进程知道"这次失败了"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
