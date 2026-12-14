"""
weather_agent.py — 天气查询后端（三种方式共享的业务逻辑）

教学重点：
  1. 同样是"纯业务逻辑"，与 rag_backend 平级，被三种方式复用
  2. 内部由「串行调用」改为 **Agent 模式的 loop**：
       观察状态 → 决定下一个工具 → 执行 → 记录观察 → 再决定
     而不是写死 geocode → forecast → format 三步
  3. 工具失败不抛异常，而是作为"观察结果"回流给策略，
     由策略决定重试还是收尾 —— 这正是 Agent loop 与流水线的本质区别

使用方式（作为模块）：
  from src.weather_agent import get_weather
  print(get_weather("宁德"))

  # 想看到每一步决策：
  from src.weather_agent import get_weather_trace
  text, trace = get_weather_trace("宁德")

  # 想换成 LLM 来决策下一步（需要自己提供 planner）：
  agent = WeatherAgent(planner=my_llm_planner)
  print(agent.run("宁德"))

依赖：
  pip install httpx
  Open-Meteo API 完全免费，无需注册
"""

from __future__ import annotations

import httpx

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

# Open-Meteo 天气代码 → 中文描述映射
WEATHER_CODE_MAP = {
    0: "晴天",
    1: "大致晴朗",
    2: "局部多云",
    3: "阴天",
    45: "雾",
    48: "冻雾",
    51: "小毛毛雨",
    53: "中毛毛雨",
    55: "大毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    80: "小阵雨",
    81: "中阵雨",
    82: "大阵雨",
    95: "雷暴",
    96: "雷暴伴小冰雹",
    99: "雷暴伴大冰雹",
}


class WeatherAgent:
    """把「查城市 → 取坐标 → 查天气 → 格式化」变成一个可循环的 Agent。

    三个工具（tools）：
        geocode   城市名 → 经纬度（内含地名消歧）
        forecast  经纬度 → 当前天气 + 3 天预报
        finalize  根据已有状态输出最终文本（终止动作）

    一次 loop = 看一眼状态（observation）→ 选一个工具（decision）
              → 执行（action）→ 把结果写回状态（observation）。

    默认策略是规则式的（缺什么补什么），也可以传入 planner 交给 LLM 决策。
    """

    TOOLS = ("geocode", "forecast", "finalize")

    def __init__(self, timeout: float = 10.0, max_steps: int = 6, planner=None) -> None:
        self.timeout = timeout
        self.max_steps = max_steps
        # planner(state, tools) -> 工具名；为 None 时用内置规则策略
        self.planner = planner

    # ------------------------------------------------------------------ #
    # 工具：输入 state，返回 observation（不抛异常）
    # ------------------------------------------------------------------ #
    def _tool_geocode(self, state: dict) -> dict:
        """城市名 → 经纬度。内含「宁德 vs 宁德市」这类地名消歧。"""
        city = state["city"]

        def _query(name: str):
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(
                    GEOCODING_URL,
                    params={
                        "name": name,
                        "count": 10,
                        "language": "zh",
                        "format": "json",
                    },
                )
                resp.raise_for_status()
                return resp.json().get("results") or []

        try:
            results = _query(city)
            retried = False
            # 中国地名常有歧义：裸"宁德"会命中西藏那曲市的一个村（PPL），
            # 而宁德时代总部所在的福建宁德是地级市"宁德市"（PPLA2）。
            # 策略：命中全为低级行政点、且用户没带"市/县/区"后缀时，补"市"重查。
            is_low_admin = (
                all(
                    str(r.get("feature_code", "")).startswith("PPL")
                    and not str(r.get("feature_code", "")).startswith("PPLA")
                    for r in results
                )
                if results
                else True
            )
            has_suffix = any(city.endswith(s) for s in ("市", "县", "区", "镇"))
            if is_low_admin and not has_suffix:
                retry = _query(city + "市")
                if retry:
                    results, retried = retry, True
        except httpx.HTTPError as e:
            return {"ok": False, "error": f"地名解析失败：{e}"}

        if not results:
            return {
                "ok": False,
                "error": f"未找到城市 '{city}'，请尝试其他写法（如'宁德市'改'宁德'）",
            }

        # 在候选里优先取行政级别更高的（PPLA/ADM），其次取有人口数据的
        def _rank(r):
            fc = str(r.get("feature_code", ""))
            admin_priority = 1 if fc.startswith("PPLA") or fc.startswith("ADM") else 0
            return (admin_priority, r.get("population") or 0)

        loc = max(results, key=_rank)
        state["coords"] = {
            "lat": loc["latitude"],
            "lon": loc["longitude"],
            "name": loc.get("name", city),
            "country": loc.get("country", ""),
            "admin1": loc.get("admin1", ""),
        }
        note = f"命中 {state['coords']['name']}" + ("（补'市'重查）" if retried else "")
        return {"ok": True, "note": note}

    def _tool_forecast(self, state: dict) -> dict:
        """经纬度 → 当前天气 + 未来 3 天。"""
        c = state.get("coords")
        if not c:
            return {"ok": False, "error": "缺少坐标，无法查询天气"}

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(
                    WEATHER_URL,
                    params={
                        "latitude": c["lat"],
                        "longitude": c["lon"],
                        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
                        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,weather_code",
                        "timezone": "Asia/Shanghai",
                        "forecast_days": 3,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
        except (httpx.HTTPError, ValueError) as e:
            return {"ok": False, "error": f"天气数据获取失败：{e}"}

        if "current" not in data or "daily" not in data:
            return {"ok": False, "error": "天气数据格式异常（缺少 current/daily）"}

        state["weather"] = data
        return {"ok": True, "note": "取到当前天气与 3 天预报"}

    def _tool_finalize(self, state: dict) -> dict:
        """渲染最终文本。这是终止动作。"""
        state["done"] = True
        return {"ok": True, "note": "输出结果"}

    def _call_tool(self, name: str, state: dict) -> dict:
        return {
            "geocode": self._tool_geocode,
            "forecast": self._tool_forecast,
            "finalize": self._tool_finalize,
        }[name](state)

    # ------------------------------------------------------------------ #
    # 策略：根据当前状态决定下一步做什么
    # ------------------------------------------------------------------ #
    def _default_policy(self, state: dict) -> str:
        """规则式策略：缺坐标查地名，缺天气查天气，都有就收尾。

        失败时允许一次重试；连续失败则直接收尾（把错误写进输出）。
        """
        if state.get("coords") is None:
            if state["failures"].get("geocode", 0) < 2:
                return "geocode"
            return "finalize"
        if state.get("weather") is None:
            if state["failures"].get("forecast", 0) < 2:
                return "forecast"
            return "finalize"
        return "finalize"

    def _decide(self, state: dict) -> str:
        if self.planner is not None:
            name = self.planner(state, self.TOOLS)
            if name in self.TOOLS:
                return name
        return self._default_policy(state)

    # ------------------------------------------------------------------ #
    # 主循环
    # ------------------------------------------------------------------ #
    def run_with_trace(self, city: str) -> tuple[str, list[dict]]:
        """跑 Agent loop，返回 (最终文本, 每一步的轨迹)。"""
        state = {
            "city": city,
            "coords": None,
            "weather": None,
            "failures": {},
            "done": False,
            "last_error": None,
        }
        trace: list[dict] = []

        for step in range(1, self.max_steps + 1):
            name = self._decide(state)
            obs = self._call_tool(name, state)

            if not obs["ok"]:
                state["failures"][name] = state["failures"].get(name, 0) + 1
                state["last_error"] = obs.get("error")

            trace.append(
                {
                    "step": step,
                    "action": name,
                    "ok": obs["ok"],
                    "observation": obs.get("note") or obs.get("error"),
                }
            )
            if state["done"]:
                break

        return self._render(state, len(trace)), trace

    def run(self, city: str) -> str:
        text, _ = self.run_with_trace(city)
        return text

    # ------------------------------------------------------------------ #
    # 渲染：把状态变成给人/给 LLM 看的文本
    # ------------------------------------------------------------------ #
    def _render(self, state: dict, steps: int) -> str:
        if state.get("weather") is None:
            err = state.get("last_error") or "未知错误"
            return f"天气查询失败：{err}（共执行 {steps} 步）"

        c = state["coords"]
        data = state["weather"]
        cur = data["current"]
        daily = data["daily"]

        weather_desc = WEATHER_CODE_MAP.get(
            cur.get("weather_code"), f"代码{cur.get('weather_code')}"
        )
        location_str = f"{c['country']} {c['admin1']} {c['name']}".strip()

        lines = [
            f"【{location_str}】天气报告",
            f"坐标：{c['lat']:.2f}°N, {c['lon']:.2f}°E",
            "",
            f"当前天气：{weather_desc}",
            f"  温度：{cur.get('temperature_2m')}°C",
            f"  相对湿度：{cur.get('relative_humidity_2m')}%",
            f"  风速：{cur.get('wind_speed_10m')} km/h",
            "",
            "未来3天预报：",
        ]
        times = daily.get("time") or []
        for i in range(min(3, len(times))):
            day_desc = WEATHER_CODE_MAP.get(daily["weather_code"][i], "")
            lines.append(
                f"  {times[i]}：{day_desc}，"
                f"{daily['temperature_2m_max'][i]}°C / {daily['temperature_2m_min'][i]}°C，"
                f"降水 {daily['precipitation_sum'][i]} mm"
            )
        return "\n".join(lines)


def get_weather(city: str) -> str:
    """
    查询指定城市的当前天气及未来3天预报。

    Args:
        city: 城市名称，支持中文，例如 "宁德"、"北京"、"上海"

    Returns:
        包含温度、湿度、风速、天气状况和3天预报的文字描述；
        查询失败时返回可读的错误说明，不抛异常
    """
    return WeatherAgent().run(city)


def get_weather_trace(city: str) -> tuple[str, list[dict]]:
    """同 get_weather，但额外返回 Agent 每一步的决策轨迹（便于教学/排错）。"""
    return WeatherAgent().run_with_trace(city)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--city", required=True)
    parser.add_argument("--trace", action="store_true", help="打印 Agent 决策轨迹")
    args = parser.parse_args()

    if args.trace:
        text, steps = get_weather_trace(args.city)
        print(text)
        print("\n--- Agent 轨迹 ---")
        for s in steps:
            print(
                f"  step{s['step']}: {s['action']:<8} "
                f"{'✓' if s['ok'] else '✗'} {s['observation']}"
            )
    else:
        print(get_weather(args.city))
