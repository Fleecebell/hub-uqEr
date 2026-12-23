第十周作业｜联网搜索 Agent
Zhechen Tu · 2026-12-18

目标与范围
输入自然语言问题，使用本地 Ollama 的 qwen2.5:1.5b 生成工具名和关键词，
通过中英文维基百科检索词条，或通过 Crossref 检索论文元数据，最后给出带编号的回答。
适用于百科与论文查找，覆盖范围限于上述来源，无法保证实时新闻或全网覆盖。

复现
本机使用 Python 3.11，Python 代码只依赖标准库。安装 Ollama 后下载模型
  ollama pull qwen2.5:1.5b
启动 Ollama 桌面程序或在单独终端运行 ollama serve。进入 week10 后执行
  python3 agent.py "珠穆朗玛峰位于哪两个国家的边界？"
  python3 agent.py "Who developed the Python programming language?" --trace
  python3 agent.py "论文 Deep Residual Learning for Image Recognition 的 DOI 是什么？"
  python3 demo.py
  python3 -m unittest -v
demo.py 会实时查询并更新 results/case1.json 至 case3.json。每份记录含时间、模型计划、
实际使用的工具、命中数、模型回答、检索摘要与链接。实时数据和模型输出可能变化。
单元测试使用替身注入错误场景，可离线运行。results/tests.txt 保存本次测试输出。

实现
1. 模型输出 JSON 计划。主程序限制工具名、输入和查询长度。一般问题若误选论文库，
   按语言改用百科。明确询问 DOI 的问题优先走 Crossref。
2. 主程序对检索词做 URL 编码，只向预设接口发起查询。无命中或请求出错时，
   尝试原问题或另一语种，去除重复请求，最多三次。最多保留四条结果。
3. 模型读取编号和摘要后给出回答与来源编号。URL 由程序从页面 ID 或 DOI 构造。
   题名与检索词完全匹配的 DOI 请求直接展示文献元数据。编号越界、空回答或数字
   未在来源出现时降级展示首条摘录。无可用来源时提示检索失败。
4. 本地模型不可用时仍可尝试原文搜索和摘录。检索词或原问题会发送给搜索服务。
   引用校验只检查格式与数字片段，无法证明语义正确。需要核实的细节请查看原文。

实测观察
珠峰问题中，模型先选了论文库，程序切换为中文百科，查到中国和尼泊尔两侧的区域。
回答包含多余的地区名称。Python 问题由英文百科条目得到 Guido van Rossum。
论文查询从 Crossref 得到 DOI 10.1109/cvpr.2016.90。三例只演示工具链路。
测试覆盖证据回传、异常引用和数字、超时切换、空结果、本地模型离线及输入校验。

数据与署名
results 中的百科摘要来自各链接所列 Wikipedia 条目及贡献者，经过截断。
查看各页面历史可查作者，相关文本按 CC BY-SA 4.0 分享。
https://creativecommons.org/licenses/by-sa/4.0/
文献记录来自 Crossref，详见 case3 的 DOI 链接。代码与复核由 Codex 协助完成。
