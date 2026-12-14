"""临时测试脚本：验证 get_city_high_company。

直接运行：python test_city.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tools import news


def show(city: str) -> None:
    r = news.get_city_high_company(city)
    print("=" * 60)
    print(f"输入: {city}")
    print(f"ok={r['ok']}  error_type={r['error_type']}  latency={r['latency_ms']}ms")
    if r["data"]:
        print("data:", json.dumps(r["data"], ensure_ascii=False))
    print("content:")
    print(r["content"])


if __name__ == "__main__":
    targets = sys.argv[1:] or ["西安"]
    for c in targets:
        show(c)
