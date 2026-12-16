"""临时脚本：从新浪节点树中提取「地域板块」的省份 -> 行政代码映射。"""

import requests

H = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}
U = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodes"

data = requests.get(U, headers=H, timeout=10).json()

found = []


def walk(node):
    if not isinstance(node, (list, tuple)):
        return
    if len(node) >= 3 and isinstance(node[0], str) and isinstance(node[2], str):
        found.append((node[0], node[2]))
    for child in node:
        if isinstance(child, (list, tuple)):
            walk(child)


walk(data)

region = [(n, c) for n, c in found if c.startswith("diyu_")]
print(f"地域板块 {len(region)} 个：")
for n, c in sorted(region, key=lambda x: x[1]):
    print(f'    "{n}": "{c}",')
