"""临时脚本：在新浪节点树里找地区分类的节点代码。"""

import json

import requests

H = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}
U = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodes"

data = requests.get(U, headers=H, timeout=10).json()

found = []


def walk(node):
    """深度遍历，收集 [名称, ..., 代码] 三元组。"""
    if not isinstance(node, (list, tuple)):
        return
    if len(node) >= 3 and isinstance(node[0], str) and isinstance(node[2], str):
        found.append((node[0], node[2]))
    for child in node:
        if isinstance(child, (list, tuple)):
            walk(child)


walk(data)

print(f"共 {len(found)} 个节点")
print("\n--- 含「地区/地域/板块」关键字的 ---")
for name, code in found:
    if any(k in name for k in ("地区", "地域", "板块", "省", "区域")):
        print(f"  {name}  [{code}]")

print("\n--- 代码形如 sw/area/region 的 ---")
for name, code in found:
    if any(k in code.lower() for k in ("area", "region", "prov", "sw2", "gn_")):
        print(f"  {name}  [{code}]")

print("\n--- 前 30 个节点（看结构） ---")
for name, code in found[:30]:
    print(f"  {name}  [{code}]")

with open("_nodes_dump.txt", "w", encoding="utf-8") as f:
    for name, code in found:
        f.write(f"{name}\t{code}\n")
