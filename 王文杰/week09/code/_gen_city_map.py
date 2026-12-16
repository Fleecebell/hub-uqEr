"""临时脚本：从阿里云 DataV 拉全国行政区划，生成 城市 -> 省份 映射。

只保留「地级市及以上」，剔除区/县（它们不是用户会问的粒度）。
"""

import json
import time

import requests

BASE = "https://geo.datav.aliyun.com/areas_v3/bound/{}.json"
HEADERS = {"User-Agent": "Mozilla/5.0"}

PROVINCE_FIX = {
    "北京市": "北京", "天津市": "天津", "上海市": "上海", "重庆市": "重庆",
    "内蒙古自治区": "内蒙古", "广西壮族自治区": "广西", "西藏自治区": "西藏",
    "宁夏回族自治区": "宁夏", "新疆维吾尔自治区": "新疆",
    "香港特别行政区": "香港", "澳门特别行政区": "澳门", "台湾省": "台湾",
}

# 这些后缀说明是区/县，不是地级市，剔除
DISTRICT_SUFFIX = ("区", "县", "旗")


def norm(name: str) -> str:
    if name in PROVINCE_FIX:
        return PROVINCE_FIX[name]
    for suffix in ("省", "市", "自治区", "特别行政区"):
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)]
    return name


def is_city_level(name: str) -> bool:
    """判断是否为地级市/直辖市级别的名称。"""
    if name.endswith(("自治州", "地区", "盟")):
        return True
    if name.endswith(DISTRICT_SUFFIX):
        return False          # 东城区 / 九龙坡区 / 长海县
    return True


def fetch(adcode: str) -> dict:
    for _ in range(3):
        try:
            r = requests.get(BASE.format(adcode), headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1)
    return {}


def main() -> None:
    provinces = fetch("100000_full").get("features", [])
    mapping: dict[str, str] = {}

    for p in provinces:
        pinfo = p.get("properties") or {}
        pname = norm(pinfo.get("name") or "")
        pcode = str(pinfo.get("adcode") or "")
        if not pname or not pcode:
            continue
        mapping[pname] = pname

        for c in fetch(f"{pcode}_full").get("features", []):
            cname = norm((c.get("properties") or {}).get("name") or "")
            if cname and is_city_level(cname):
                mapping[cname] = pname

    # 直辖市的市辖区不算地级市，但直辖市本身需要能查
    for k in ("北京", "上海", "天津", "重庆"):
        mapping[k] = k

    out = dict(sorted(mapping.items()))
    print(f"映射条数: {len(out)}")
    with open("_city_province.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=0)

    for k in ("宝鸡", "咸阳", "苏州", "无锡", "东莞", "温州", "喀什地区", "延边朝鲜族自治州"):
        print(f"  {k} -> {out.get(k)}")

    # 生成 Python 代码块
    items = list(out.items())
    lines = ["_CITY_TO_PROVINCE = {"]
    for i in range(0, len(items), 4):
        chunk = ", ".join(f'"{k}": "{v}"' for k, v in items[i:i + 4])
        lines.append(f"    {chunk},")
    lines.append("}")
    with open("_city_py.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("已生成 _city_py.txt")


if __name__ == "__main__":
    main()
