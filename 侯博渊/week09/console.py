"""Windows 控制台编码修正。

现象：PowerShell 的控制台代码页是 936(GBK)、而 Python 的输出编码也是 gbk，
两边一旦不一致（或终端按 UTF-8 解码），中文就变成一堆问号。
做法：入口处把控制台代码页与 Python 的标准输出统一成 UTF-8。

这只影响显示，不影响任何业务逻辑；非 Windows 平台直接跳过。
"""

import sys


def ensure_utf8() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:  # 没有控制台（重定向到文件）时忽略
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
