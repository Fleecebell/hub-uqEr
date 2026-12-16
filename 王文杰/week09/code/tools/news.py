"""
资讯类工具：新闻搜索、公司简介、汇率换算、公告列表。

这几个工具的价值不在「多一个数据源」，而在它们**和行情工具的形态不一样**：
  - 新闻返回的是长文本，塞进上下文会挤爆窗口 → 要讲「工具返回值的裁剪」；
  - 公司简介要走维基，别名问题严重 → 要讲「实体消歧」；
  - 汇率接口特别慢（实测 2.3s）→ 天然的超时样本；
  - 公告只有标题、读不到正文 → 这是通向下一讲的接缝。
"""

import json
import time
import urllib.parse

from .http_utils import request
from . import messages

EM_SEARCH_URL = "https://search-api-web.eastmoney.com/search/jsonp"
EM_REFERER = {"Referer": "https://so.eastmoney.com/"}
# 新浪行情中心：按「地域板块」+ 市值排序查某省股票。
# 相比东财 push2，新浪这个接口稳定得多，且地域节点用的是国标行政代码，不需要猜。
SINA_NODE_URL = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/"
                 "json_v2.php/Market_Center.getHQNodeData")
SINA_HEADERS = {"Referer": "https://finance.sina.com.cn"}
WIKI_SUMMARY = "https://zh.wikipedia.org/api/rest_v1/page/summary/"
FX_URL = "https://api.frankfurter.app/latest"
CNINFO_QUERY = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_HEADERS = {
    "Referer": "https://www.cninfo.com.cn/",
    "Content-Type": "application/x-www-form-urlencoded",
}

STOCK_MAP = {
    "贵州茅台": ("600519", "sh", "sse"), "茅台": ("600519", "sh", "sse"),
    "五粮液": ("000858", "sz", "szse"),
    "宁德时代": ("300750", "sz", "szse"), "宁德": ("300750", "sz", "szse"),
    "海康威视": ("002415", "sz", "szse"), "海康": ("002415", "sz", "szse"),
    "中国平安": ("601318", "sh", "sse"), "平安": ("601318", "sh", "sse"),
}


def search_news(keyword: str, limit: int = 5) -> dict:
    """
    东方财富新闻搜索。返回标题 + 日期 + 摘要片段。

    只截断到 `limit` 条、每条摘要只保留前 120 字：
    工具返回是进上下文的，不裁剪就会把上下文窗口一次吃光——这是本讲要讲的
    「工具返回值设计」的第一课，比讲抽象原则有用。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    limit = max(1, min(int(limit or 5), 20))

    param = {
        "uid": "", "keyword": keyword, "type": ["cmsArticleWebOld"],
        "client": "web", "clientType": "web", "clientVersion": "curr",
        "param": {"cmsArticleWebOld": {
            "searchScope": "default", "sort": "default",
            "pageIndex": 1, "pageSize": limit,
        }},
    }
    r = request("GET", EM_SEARCH_URL,
                params={"cb": "x", "param": json.dumps(param, ensure_ascii=False)},
                headers=EM_REFERER)
    if not r.ok:
        result.update(error_type=r.error_type, latency_ms=r.latency_ms,
                      content=messages.fail_block(
                          "新闻", f"东方财富新闻搜索接口失败（{r.error_type}）。",
                          next_steps=[
                              "换一个更短、更通用的关键词（如「茅台」而不是整句话）重试",
                              "改用 get_company_profile 拿公司背景",
                              "仍失败就说明暂时查不到新闻，不要编造报道内容",
                          ],
                      ))
        return result

    text = r.data.strip()
    # 返回是 JSONP：x({...})  —— 把外层包住的函数名剥掉
    if text.startswith("x(") and text.endswith(")"):
        text = text[2:-1]

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content="新闻接口返回的不是合法 JSON")
        return result

    items = ((payload.get("result") or {}).get("cmsArticleWebOld") or [])
    if not items:
        result.update(error_type="empty", latency_ms=r.latency_ms,
                      content=messages.empty_block(
                          "新闻", f"与「{keyword}」相关的报道",
                          reasons=["关键词太窄或太长（整句搜索命中率很低）", "该话题近期没有公开报道"],
                          next_steps=[
                              "换成公司简称或事件核心词（如「茅台」「减持」）重试",
                              "换用 get_company_profile 获取公司背景",
                              "如实告诉用户没有找到相关新闻",
                          ],
                      ))
        return result

    rows = []
    for it in items[:limit]:
        rows.append({
            "date": it.get("date", ""),
            "title": (it.get("title") or "").replace("<em>", "").replace("</em>", ""),
            "snippet": (it.get("content") or "").replace("<em>", "").replace("</em>", "")[:120],
            "source": it.get("mediaName", ""),
        })

    lines = [f"- {x['date'][:10]} [{x['source']}] {x['title']}" for x in rows]
    result.update(
        ok=True, data=rows, latency_ms=r.latency_ms,
        content=messages.ok_block(
            "新闻",
            f"「{keyword}」相关报道 {len(rows)} 条",
            lines=lines,
            source="东方财富新闻搜索",
            as_of=messages.now_str(),
            note="只返回标题与摘要，没有正文；不要根据标题推断文章未写出的细节。",
        ),
    )
    return result


# 省份 -> 新浪「地域板块」节点代码。
#
# 这些代码是国标行政区划代码（diyu_<6位>），不是猜的：
#   61 = 陕西，11 = 北京，44 = 广东……  和前两位完全一致。
# 拿这个节点去查 Market_Center.getHQNodeData，服务端只返回该省成分股，
# 再用 sort=mktcap 降序、num=1 就能拿市值最高的一只——单次请求。
PROVINCE_NODE = {
    "北京": "diyu_110000", "天津": "diyu_120000", "河北": "diyu_130000",
    "山西": "diyu_140000", "内蒙古": "diyu_150000", "辽宁": "diyu_210000",
    "吉林": "diyu_220000", "黑龙江": "diyu_230000", "上海": "diyu_310000",
    "江苏": "diyu_320000", "浙江": "diyu_330000", "安徽": "diyu_340000",
    "福建": "diyu_350000", "江西": "diyu_360000", "山东": "diyu_370000",
    "河南": "diyu_410000", "湖北": "diyu_420000", "湖南": "diyu_430000",
    "广东": "diyu_440000", "广西": "diyu_450000", "海南": "diyu_460000",
    "重庆": "diyu_500000", "四川": "diyu_510000", "贵州": "diyu_520000",
    "云南": "diyu_530000", "西藏": "diyu_540000", "陕西": "diyu_610000",
    "甘肃": "diyu_620000", "青海": "diyu_630000", "宁夏": "diyu_640000",
    "新疆": "diyu_650000",
}

# 城市 / 省份 -> 省份。385 条，覆盖全部地级市与直辖市。
# 由阿里云 DataV 行政区划数据生成（剔除区/县，只保留地级市及以上）。
# 这样「宝鸡」「咸阳」「苏州」等任意地级市都能落到所属省份的板块。
_CITY_TO_PROVINCE = {
    "七台河": "黑龙江", "万宁": "海南", "三亚": "海南", "三明": "福建",
    "三沙": "海南", "三门峡": "河南", "上海": "上海", "上饶": "江西",
    "东方": "海南", "东莞": "广东", "东营": "山东", "中卫": "宁夏",
    "中山": "广东", "临夏回族自治州": "甘肃", "临汾": "山西", "临沂": "山东",
    "临沧": "云南", "丹东": "辽宁", "丽水": "浙江", "丽江": "云南",
    "乌兰察布": "内蒙古", "乌海": "内蒙古", "乌鲁木齐": "新疆", "乐山": "四川",
    "九江": "江西", "云南": "云南", "云浮": "广东", "五家渠": "新疆",
    "五指山": "海南", "亳州": "安徽", "仙桃": "湖北", "伊春": "黑龙江",
    "伊犁哈萨克自治州": "新疆", "佛山": "广东", "佳木斯": "黑龙江", "保定": "河北",
    "保山": "云南", "信阳": "河南", "儋州": "海南", "克孜勒苏柯尔克孜自治州": "新疆",
    "克拉玛依": "新疆", "六安": "安徽", "六盘水": "贵州", "兰州": "甘肃",
    "兴安盟": "内蒙古", "内江": "四川", "内蒙古": "内蒙古", "凉山彝族自治州": "四川",
    "包头": "内蒙古", "北京": "北京", "北屯": "新疆", "北海": "广西",
    "十堰": "湖北", "南京": "江苏", "南充": "四川", "南宁": "广西",
    "南平": "福建", "南昌": "江西", "南通": "江苏", "南阳": "河南",
    "博尔塔拉蒙古自治州": "新疆", "厦门": "福建", "双河": "新疆", "双鸭山": "黑龙江",
    "可克达拉": "新疆", "台州": "浙江", "台湾": "台湾", "合肥": "安徽",
    "吉安": "江西", "吉林": "吉林", "吐鲁番": "新疆", "吕梁": "山西",
    "吴忠": "宁夏", "周口": "河南", "呼伦贝尔": "内蒙古", "呼和浩特": "内蒙古",
    "和田地区": "新疆", "咸宁": "湖北", "咸阳": "陕西", "哈密": "新疆",
    "哈尔滨": "黑龙江", "唐山": "河北", "商丘": "河南", "商洛": "陕西",
    "喀什地区": "新疆", "嘉兴": "浙江", "嘉峪关": "甘肃", "四川": "四川",
    "四平": "吉林", "固原": "宁夏", "图木舒克": "新疆", "塔城地区": "新疆",
    "大兴安岭地区": "黑龙江", "大同": "山西", "大庆": "黑龙江", "大理白族自治州": "云南",
    "大连": "辽宁", "天水": "甘肃", "天津": "天津", "天门": "湖北",
    "太原": "山西", "威海": "山东", "娄底": "湖南", "孝感": "湖北",
    "宁夏": "宁夏", "宁德": "福建", "宁波": "浙江", "安庆": "安徽",
    "安康": "陕西", "安徽": "安徽", "安阳": "河南", "安顺": "贵州",
    "定西": "甘肃", "宜宾": "四川", "宜昌": "湖北", "宜春": "江西",
    "宝鸡": "陕西", "宣城": "安徽", "宿州": "安徽", "宿迁": "江苏",
    "山东": "山东", "山南": "西藏", "山西": "山西", "岳阳": "湖南",
    "崇左": "广西", "巴中": "四川", "巴彦淖尔": "内蒙古", "巴音郭楞蒙古自治州": "新疆",
    "常州": "江苏", "常德": "湖南", "平凉": "甘肃", "平顶山": "河南",
    "广东": "广东", "广元": "四川", "广安": "四川", "广州": "广东",
    "广西": "广西", "庆阳": "甘肃", "廊坊": "河北", "延安": "陕西",
    "延边朝鲜族自治州": "吉林", "开封": "河南", "张家口": "河北", "张家界": "湖南",
    "张掖": "甘肃", "徐州": "江苏", "德宏傣族景颇族自治州": "云南", "德州": "山东",
    "德阳": "四川", "忻州": "山西", "怀化": "湖南", "怒江傈僳族自治州": "云南",
    "恩施土家族苗族自治州": "湖北", "惠州": "广东", "成都": "四川", "扬州": "江苏",
    "承德": "河北", "抚州": "江西", "抚顺": "辽宁", "拉萨": "西藏",
    "揭阳": "广东", "攀枝花": "四川", "文山壮族苗族自治州": "云南", "文昌": "海南",
    "新乡": "河南", "新余": "江西", "新疆": "新疆", "无锡": "江苏",
    "日喀则": "西藏", "日照": "山东", "昆明": "云南", "昆玉": "新疆",
    "昌吉回族自治州": "新疆", "昌都": "西藏", "昭通": "云南", "晋中": "山西",
    "晋城": "山西", "普洱": "云南", "景德镇": "江西", "曲靖": "云南",
    "朔州": "山西", "朝阳": "辽宁", "本溪": "辽宁", "来宾": "广西",
    "杭州": "浙江", "松原": "吉林", "林芝": "西藏", "果洛藏族自治州": "青海",
    "枣庄": "山东", "柳州": "广西", "株洲": "湖南", "桂林": "广西",
    "梅州": "广东", "梧州": "广西", "楚雄彝族自治州": "云南", "榆林": "陕西",
    "武威": "甘肃", "武汉": "湖北", "毕节": "贵州", "永州": "湖南",
    "汉中": "陕西", "汕头": "广东", "汕尾": "广东", "江苏": "江苏",
    "江西": "江西", "江门": "广东", "池州": "安徽", "沈阳": "辽宁",
    "沧州": "河北", "河北": "河北", "河南": "河南", "河池": "广西",
    "河源": "广东", "泉州": "福建", "泰安": "山东", "泰州": "江苏",
    "泸州": "四川", "洛阳": "河南", "济南": "山东", "济宁": "山东",
    "济源": "河南", "浙江": "浙江", "海东": "青海", "海北藏族自治州": "青海",
    "海南": "海南", "海南藏族自治州": "青海", "海口": "海南", "海西蒙古族藏族自治州": "青海",
    "淄博": "山东", "淮北": "安徽", "淮南": "安徽", "淮安": "江苏",
    "深圳": "广东", "清远": "广东", "温州": "浙江", "渭南": "陕西",
    "湖北": "湖北", "湖南": "湖南", "湖州": "浙江", "湘潭": "湖南",
    "湘西土家族苗族自治州": "湖南", "湛江": "广东", "滁州": "安徽", "滨州": "山东",
    "漯河": "河南", "漳州": "福建", "潍坊": "山东", "潜江": "湖北",
    "潮州": "广东", "澳门": "澳门", "濮阳": "河南", "烟台": "山东",
    "焦作": "河南", "牡丹江": "黑龙江", "玉林": "广西", "玉树藏族自治州": "青海",
    "玉溪": "云南", "珠海": "广东", "琼海": "海南", "甘南藏族自治州": "甘肃",
    "甘孜藏族自治州": "四川", "甘肃": "甘肃", "白城": "吉林", "白山": "吉林",
    "白银": "甘肃", "百色": "广西", "益阳": "湖南", "盐城": "江苏",
    "盘锦": "辽宁", "眉山": "四川", "石嘴山": "宁夏", "石家庄": "河北",
    "石河子": "新疆", "福州": "福建", "福建": "福建", "秦皇岛": "河北",
    "红河哈尼族彝族自治州": "云南", "绍兴": "浙江", "绥化": "黑龙江", "绵阳": "四川",
    "聊城": "山东", "肇庆": "广东", "胡杨河": "新疆", "自贡": "四川",
    "舟山": "浙江", "芜湖": "安徽", "苏州": "江苏", "茂名": "广东",
    "荆州": "湖北", "荆门": "湖北", "莆田": "福建", "菏泽": "山东",
    "萍乡": "江西", "营口": "辽宁", "葫芦岛": "辽宁", "蚌埠": "安徽",
    "衡水": "河北", "衡阳": "湖南", "衢州": "浙江", "襄阳": "湖北",
    "西双版纳傣族自治州": "云南", "西宁": "青海", "西安": "陕西", "西藏": "西藏",
    "许昌": "河南", "贵州": "贵州", "贵港": "广西", "贵阳": "贵州",
    "贺州": "广西", "资阳": "四川", "赣州": "江西", "赤峰": "内蒙古",
    "辽宁": "辽宁", "辽源": "吉林", "辽阳": "辽宁", "达州": "四川",
    "运城": "山西", "连云港": "江苏", "迪庆藏族自治州": "云南", "通化": "吉林",
    "通辽": "内蒙古", "遂宁": "四川", "遵义": "贵州", "邢台": "河北",
    "那曲": "西藏", "邯郸": "河北", "邵阳": "湖南", "郑州": "河南",
    "郴州": "湖南", "鄂尔多斯": "内蒙古", "鄂州": "湖北", "酒泉": "甘肃",
    "重庆": "重庆", "金华": "浙江", "金昌": "甘肃", "钦州": "广西",
    "铁岭": "辽宁", "铁门关": "新疆", "铜仁": "贵州", "铜川": "陕西",
    "铜陵": "安徽", "银川": "宁夏", "锡林郭勒盟": "内蒙古", "锦州": "辽宁",
    "镇江": "江苏", "长春": "吉林", "长沙": "湖南", "长治": "山西",
    "阜新": "辽宁", "阜阳": "安徽", "防城港": "广西", "阳江": "广东",
    "阳泉": "山西", "阿克苏地区": "新疆", "阿勒泰地区": "新疆", "阿坝藏族羌族自治州": "四川",
    "阿拉善盟": "内蒙古", "阿拉尔": "新疆", "阿里地区": "西藏", "陇南": "甘肃",
    "陕西": "陕西", "随州": "湖北", "雅安": "四川", "青岛": "山东",
    "青海": "青海", "鞍山": "辽宁", "韶关": "广东", "香港": "香港",
    "马鞍山": "安徽", "驻马店": "河南", "鸡西": "黑龙江", "鹤壁": "河南",
    "鹤岗": "黑龙江", "鹰潭": "江西", "黄冈": "湖北", "黄南藏族自治州": "青海",
    "黄山": "安徽", "黄石": "湖北", "黑河": "黑龙江", "黑龙江": "黑龙江",
    "黔东南苗族侗族自治州": "贵州", "黔南布依族苗族自治州": "贵州",
    "黔西南布依族苗族自治州": "贵州", "齐齐哈尔": "黑龙江", "龙岩": "福建",
}


def _resolve_province(name: str) -> dict | None:
    """
    城市/省份名 -> {"province": 省, "node": 新浪地域节点代码}。

    两级查找：先按地级市查所属省份，再按省份查节点。
    这样「宝鸡」「咸阳」「苏州」都能落到本省，而不是直接报「不支持」。
    """
    province = _CITY_TO_PROVINCE.get(name)
    if province is None:
        for suffix in ("市", "省", "自治区", "特别行政区"):
            if name.endswith(suffix) and len(name) > len(suffix):
                province = _CITY_TO_PROVINCE.get(name[: -len(suffix)])
                if province:
                    break
    if province is None:
        return None
    node = PROVINCE_NODE.get(province)
    if node is None:
        return None
    return {"province": province, "node": node}


def get_city_high_company(city: str) -> dict:
    """
    按城市查市值最高的 A 股公司。

    数据源：新浪行情中心「地域板块」节点，`sort=mktcap&asc=0&num=1`
    直接拿到该省市值第一的股票——**单次请求**，不翻页、不扫全市场。

    地域只到省级，所以「宝鸡」实际查的是陕西省，content 里会写明这个口径。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    raw = (city or "").strip()
    if not raw:
        result.update(error_type="exec_error",
                      content=messages.param_block(
                          "get_city_high_company", "city", "城市名或省份名", city,
                          example="city=宝鸡"))
        return result

    name = raw[:-1] if raw.endswith("市") and len(raw) > 2 else raw
    resolved = _resolve_province(name)
    if resolved is None:
        result.update(
            error_type="empty",
            content=messages.empty_block(
                "市值", f"「{raw}」对应的省份",
                reasons=["输入的不是可识别的地级市或省级行政区名称",
                         "县级市、街道、乡镇不在行政区划表里", "名称拼写错误"],
                next_steps=["改用标准地名重试，如 宝鸡/西安/陕西/北京",
                            "如果用户问的是县级单位，先说明本工具只能到地级市口径",
                            "如实说明查不到该地区的数据，不要猜测"]))
        return result

    province = resolved["province"]
    node = resolved["node"]
    t0 = time.perf_counter()
    hit, err = _top_in_region(node)
    latency = int((time.perf_counter() - t0) * 1000)

    if err:
        result.update(error_type=err, latency_ms=latency,
                      content=messages.fail_block(
                          "市值", f"{province}板块行情接口失败（{err}）。",
                          next_steps=["只重试一次；仍失败就如实说取不到",
                                      "不要用记忆里的排名代替",
                                      "可改用 get_stock_quote 单独查某只股票"]))
        return result

    if hit is None:
        result.update(error_type="empty", latency_ms=latency,
                      content=messages.empty_block(
                          "市值", f"{province}的上市公司",
                          reasons=["该省当前没有 A 股标的", "地域节点已变更"],
                          next_steps=["换一个城市或省份重试", "如实说明查不到"]))
        return result

    mv_yi = hit["market_value"] / 1e8
    # 城市与省份不同名时必须说清是省口径，否则会答成「宝鸡最大 = 某西安公司」
    scope_note = (f"口径提示：按「{province}」全境筛选，不严格等于「{name}」市区内的排名。"
                  if name != province else f"口径提示：按「{province}」筛选。")
    result.update(
        ok=True, latency_ms=latency,
        data={**hit, "city": raw, "province": province},
        content=messages.ok_block(
            "市值",
            f"{province}市值最高的 A 股公司是 {hit['name']}（{hit['code']}），"
            f"总市值 {messages.num(mv_yi)} 亿元",
            items=[f"所属行业 {hit['industry']}", f"提问地区 {raw}"],
            source="新浪财经行情中心·地域板块（按总市值降序）",
            as_of=messages.now_str(),
            note=scope_note))
    return result


def _top_in_region(node: str) -> tuple[dict | None, str | None]:
    """
    取一个地域节点内市值最高的股票。单次请求。

    `node=diyu_610000` 让服务端只返回该省股票，`sort=mktcap&asc=0` 按总市值降序，
    `num=1` 只取第一条 —— 所以返回的第一条就是该省市值最大的一家。
    """
    r = request("GET", SINA_NODE_URL, params={
        "page": 1, "num": 1,
        "sort": "mktcap", "asc": 0,
        "node": node,
        "symbol": "", "_s_r_a": "page",
    }, headers=SINA_HEADERS, timeout=8.0)

    if not r.ok:
        return None, r.error_type

    try:
        rows = json.loads(r.data)
    except json.JSONDecodeError:
        return None, "exec_error"

    if not rows or not isinstance(rows, list):
        return None, None

    x = rows[0]
    try:
        # 新浪的 mktcap 单位是「万元」，换算成元
        mv = float(x.get("mktcap") or 0) * 1e4
    except (TypeError, ValueError):
        return None, None

    return {"code": x.get("symbol") or x.get("code"), "name": x.get("name"),
            "market_value": mv, "price": x.get("trade"),
            "industry": "未提供（新浪地域板块不含行业字段）"}, None

    url = WIKI_SUMMARY + urllib.parse.quote(query_name)
    r = request("GET", url)
    if not r.ok:
        # 三种失败要分开说，否则模型和学生会把「限频」当成「没这家公司」：
        #   404  -> 条目不存在（empty，属于「查不到」）
        #   429  -> 被限频（exec_error，属于「接口坏了」，下一步是换工具或稍后重试）
        #   其他 -> 网络/服务问题
        if "404" in (r.error or ""):
            result.update(
                error_type="empty", latency_ms=r.latency_ms,
                content=messages.empty_block(
                    "简介", f"「{query_name}」的公司简介",
                    reasons=["维基百科没有这个条目", "公司名与条目名不一致（简称/全称/曾用名）"],
                    next_steps=[
                        "改用完整公司名称重试（如「贵州茅台」而不是「茅台」）",
                        "改用 get_stock_quote 确认标的是否存在",
                        "如实告诉用户没有该公司的公开简介",
                    ],
                ))
        elif "429" in (r.error or ""):
            result.update(
                error_type="exec_error", latency_ms=r.latency_ms,
                content=messages.fail_block(
                    "简介",
                    "维基百科接口限频（HTTP 429），当前请求被拒绝——这不代表公司不存在。",
                    next_steps=[
                        "改用 search_news 获取公司背景信息",
                        "稍后重试一次；不要连续重复调用同一接口",
                        "不要凭记忆编造公司简介",
                    ],
                ))
        else:
            result.update(
                error_type="exec_error", latency_ms=r.latency_ms,
                content=messages.fail_block(
                    "简介", f"维基百科接口暂不可用（{r.error}）。",
                    next_steps=[
                        "改用 search_news 获取公司背景",
                        "稍后重试一次",
                    ],
                ))
        return result

    try:
        payload = json.loads(r.data)
    except json.JSONDecodeError:
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content="简介接口返回的不是合法 JSON")
        return result

    extract = (payload.get("extract") or "").strip()
    if not extract:
        result.update(error_type="empty", latency_ms=r.latency_ms,
                      content=messages.empty_block(
                          "简介", f"「{query_name}」的正文摘要",
                          reasons=["该条目只有标题没有正文", "条目名匹配到了同名的其他页面"],
                          next_steps=["换用完整公司名称重试", "改用 search_news 获取背景"],
                      ))
        return result

    result.update(
        ok=True, latency_ms=r.latency_ms,
        data={"title": payload.get("title"), "extract": extract,
              "url": (payload.get("content_urls") or {}).get("desktop", {}).get("page")},
        content=messages.ok_block(
            "简介",
            f"{payload.get('title')}",
            items=[extract[:400] + ("…" if len(extract) > 400 else "")],
            source="维基百科（公开百科）",
            as_of="条目内容随时间可能被编辑",
            note="这是百科摘要，不是公司官方表述；引用时请注明来源，不要当作财报数据。",
        ),
    )
    return result


def get_company_profile(company: str) -> dict:
    """
    公司简介（维基百科摘要）。

    别名问题在这里最明显：模型常传「茅台」「宁德」，而维基的条目名是「贵州茅台」
    「宁德时代」。所以先做一次别名归一，归一不了就直接查——查不到就如实说查不到，
    不要猜。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    name = (company or "").strip()
    if not name:
        result.update(error_type="exec_error",
                      content=messages.param_block(
                          "get_company_profile", "company", "公司名称", company,
                          example="company=贵州茅台"))
        return result

    alias = {"茅台": "贵州茅台", "宁德": "宁德时代", "海康": "海康威视", "平安": "中国平安"}
    query_name = alias.get(name, name)

    url = WIKI_SUMMARY + urllib.parse.quote(query_name)
    r = request("GET", url)
    if not r.ok:
        # 三种失败要分开说，否则模型和学生会把「限频」当成「没这家公司」：
        #   404  -> 条目不存在（empty，属于「查不到」）
        #   429  -> 被限频（exec_error，属于「接口坏了」，下一步是换工具或稍后重试）
        #   其他 -> 网络/服务问题
        if "404" in (r.error or ""):
            result.update(
                error_type="empty", latency_ms=r.latency_ms,
                content=messages.empty_block(
                    "简介", f"「{query_name}」的公司简介",
                    reasons=["维基百科没有这个条目", "公司名与条目名不一致（简称/全称/曾用名）"],
                    next_steps=[
                        "改用完整公司名称重试（如「贵州茅台」而不是「茅台」）",
                        "改用 get_stock_quote 确认标的是否存在",
                        "如实告诉用户没有该公司的公开简介",
                    ],
                ))
        elif "429" in (r.error or ""):
            result.update(
                error_type="exec_error", latency_ms=r.latency_ms,
                content=messages.fail_block(
                    "简介",
                    "维基百科接口限频（HTTP 429），当前请求被拒绝——这不代表公司不存在。",
                    next_steps=[
                        "改用 search_news 获取公司背景信息",
                        "稍后重试一次；不要连续重复调用同一接口",
                        "不要凭记忆编造公司简介",
                    ],
                ))
        else:
            result.update(
                error_type="exec_error", latency_ms=r.latency_ms,
                content=messages.fail_block(
                    "简介", f"维基百科接口暂不可用（{r.error}）。",
                    next_steps=[
                        "改用 search_news 获取公司背景",
                        "稍后重试一次",
                    ],
                ))
        return result

    try:
        payload = json.loads(r.data)
    except json.JSONDecodeError:
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content="简介接口返回的不是合法 JSON")
        return result

    extract = (payload.get("extract") or "").strip()
    if not extract:
        result.update(error_type="empty", latency_ms=r.latency_ms,
                      content=messages.empty_block(
                          "简介", f"「{query_name}」的正文摘要",
                          reasons=["该条目只有标题没有正文", "条目名匹配到了同名的其他页面"],
                          next_steps=["换用完整公司名称重试", "改用 search_news 获取背景"],
                      ))
        return result

    result.update(
        ok=True, latency_ms=r.latency_ms,
        data={"title": payload.get("title"), "extract": extract,
              "url": (payload.get("content_urls") or {}).get("desktop", {}).get("page")},
        content=messages.ok_block(
            "简介",
            f"{payload.get('title')}",
            items=[extract[:400] + ("…" if len(extract) > 400 else "")],
            source="维基百科（公开百科）",
            as_of="条目内容随时间可能被编辑",
            note="这是百科摘要，不是公司官方表述；引用时请注明来源，不要当作财报数据。",
        ),
    )
    return result


def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    """
    汇率换算（Frankfurter，欧洲央行数据，无需 Key）。

    实测 2.3 秒，是整组工具里最慢的。这不是缺陷而是素材：
    课上把超时压到 1.5s，就能稳定演示「超时」这一种失败态。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    try:
        amt = float(amount)
    except (TypeError, ValueError):
        result.update(error_type="exec_error",
                      content=messages.param_block(
                          "convert_currency", "amount", "大于 0 的数字", amount,
                          example="amount=1456"))
        return result
    if amt <= 0:
        result.update(error_type="exec_error",
                      content=messages.param_block(
                          "convert_currency", "amount", "大于 0 的数字", amount,
                          example="amount=1456"))
        return result

    src = (from_currency or "").upper().strip()
    dst = (to_currency or "").upper().strip()
    if len(src) != 3 or len(dst) != 3:
        result.update(error_type="exec_error",
                      content=messages.param_block(
                          "convert_currency", "from_currency / to_currency",
                          "3 位大写货币代码", f"{src!r} / {dst!r}",
                          example="from_currency=CNY, to_currency=USD"))
        return result
    if src == dst:
        result.update(ok=True, latency_ms=0, data={"amount": amt, "rate": 1.0, "result": amt},
                      content=messages.ok_block(
                          "汇率", f"{messages.num(amt)} {src} = {messages.num(amt)} {dst}（同币种，无需换算）",
                          source="未调用接口", as_of=messages.now_str()))
        return result

    # 关键：这里**不传 amount**。Frankfurter 在带 amount 时会直接把 rates 换成
    # 「已换算后的金额」而不是汇率（实测传 amount=100 时 rates.USD=15.0145，
    # 那是 100 CNY 的结果而不是汇率 0.150145），若再乘一次 amount 就会错 100 倍。
    # 统一按「取 1 单位的汇率、自己乘」来处理，语义最清楚。
    r = request("GET", FX_URL, params={"from": src, "to": dst}, timeout=4.0)
    if not r.ok:
        result.update(error_type=r.error_type, latency_ms=r.latency_ms,
                      content=messages.fail_block(
                          "汇率", f"汇率接口调用失败（{r.error_type}，该接口本身较慢）。",
                          next_steps=[
                              "只重试一次；仍失败就别再试了",
                              "如实告诉用户无法完成换算，并给出人民币原值",
                              "不要用一个记忆里的汇率自行换算",
                          ],
                      ))
        return result

    try:
        payload = json.loads(r.data)
    except json.JSONDecodeError:
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content="汇率接口返回的不是合法 JSON")
        return result

    rate = (payload.get("rates") or {}).get(dst)
    if rate is None:
        result.update(error_type="empty", latency_ms=r.latency_ms,
                      content=messages.empty_block(
                          "汇率", f"{src} → {dst} 的汇率",
                          reasons=["该货币对不在欧洲央行参考汇率列表中", "货币代码拼写错误"],
                          next_steps=[
                              "确认两个货币代码都是 3 位字母（如 CNY、USD、EUR、JPY）",
                              "换个目标货币重试",
                              "如实说明无法换算",
                          ],
                      ))
        return result

    converted = round(amt * rate, 4)
    result.update(
        ok=True, latency_ms=r.latency_ms,
        data={"amount": amt, "from": src, "to": dst, "rate": rate,
              "result": converted, "date": payload.get("date")},
        content=messages.ok_block(
            "汇率", f"{messages.num(amt)} {src} ≈ {messages.num(converted)} {dst}",
            items=[f"汇率 1 {src} = {rate} {dst}"],
            source="Frankfurter（欧洲央行参考汇率）",
            as_of=str(payload.get("date") or "未知"),
            note="这是参考汇率，实际结汇以银行牌价为准；回答里要说明这一点。",
        ),
    )
    return result


def list_announcements(company: str, limit: int = 5) -> dict:
    """
    巨潮资讯网公告列表（只给标题 + 日期 + 链接）。

    这个工具是本讲的最后一个钩子：它能告诉你「贵州茅台 2025 年年度报告存在」，
    但读不到正文——正文是 PDF。下一讲就从这一步接上去讲文档解析。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    name = (company or "").strip()
    if not name:
        result.update(error_type="exec_error",
                      content=messages.param_block(
                          "list_announcements", "company", "公司名称", company,
                          example="company=贵州茅台"))
        return result

    hit = STOCK_MAP.get(name)
    code, plate, column = hit if hit else ("", "sh", "sse")
    limit = max(1, min(int(limit or 5), 20))

    data = {
        "pageNum": 1, "pageSize": limit, "column": column, "tabName": "fulltext",
        "plate": plate, "stock": "", "searchkey": f"{name}年度报告",
        "category": "category_ndbg_szsh",
        "seDate": "2021-01-01~2026-12-31",
        "isHLtitle": "true",
    }
    r = request("POST", CNINFO_QUERY, data=data, headers=CNINFO_HEADERS)
    if not r.ok:
        result.update(error_type=r.error_type, latency_ms=r.latency_ms,
                      content=messages.fail_block(
                          "公告", f"巨潮资讯网公告接口失败（{r.error_type}）。",
                          next_steps=[
                              "公司名改用完整名称重试（如「贵州茅台」而不是「茅台」）",
                              "改用 get_stock_quote 确认标的存在",
                              "仍失败就说明暂时取不到公告列表",
                          ],
                      ))
        return result

    try:
        payload = json.loads(r.data)
    except json.JSONDecodeError:
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content="公告接口返回的不是合法 JSON")
        return result

    items = payload.get("announcements") or []
    if not items:
        result.update(error_type="empty", latency_ms=r.latency_ms,
                      content=messages.empty_block(
                          "公告", f"「{name}」的年报公告",
                          reasons=["公司名与巨潮登记的简称不一致", "该时间段内没有年报类公告"],
                          next_steps=[
                              "改用完整公司名称或股票代码重试",
                              "如实告诉用户没有查到公告记录",
                          ],
                      ))
        return result

    # 过滤掉摘要与英文版：这三类标题混在一起时，模型很容易把「摘要」当成全文去引用
    def is_full_report(title: str) -> bool:
        return ("年度报告" in title) and ("摘要" not in title) and ("英文" not in title)

    full = [x for x in items if is_full_report((x.get("announcementTitle") or ""))]
    picked = full or items  # 一份全报都没有时才退回原始列表，避免直接空手而归

    rows = []
    for it in picked[:limit]:
        title = (it.get("announcementTitle") or "").replace("<em>", "").replace("</em>", "")
        ts = it.get("announcementTime")
        # 巨潮给的是毫秒时间戳，直接展示会变成一串看不懂的数字
        date_str = ""
        if isinstance(ts, (int, float)):
            from datetime import datetime, timezone, timedelta
            date_str = datetime.fromtimestamp(ts / 1000, tz=timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
        elif ts:
            date_str = str(ts)
        rows.append({
            "title": title,
            "date": date_str,
            "adjunct_url": it.get("adjunctUrl"),
        })

    lines = [f"- {x['title']}（{x['date']}）" for x in rows]
    result.update(
        ok=True, data=rows, latency_ms=r.latency_ms,
        content=messages.ok_block(
            "公告",
            f"「{name}」相关年报公告 {len(rows)} 条",
            lines=lines,
            source="巨潮资讯网（证监会指定披露平台）",
            as_of=messages.now_str(),
            note=("只有标题与披露日期，读不到公告正文。正文是 PDF，"
                  "需要文档解析能力才能读；不要把标题当正文内容来回答。"),
        ),
    )
    return result
