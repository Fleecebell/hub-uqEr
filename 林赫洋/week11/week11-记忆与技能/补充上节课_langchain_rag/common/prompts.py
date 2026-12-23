"""
提示词：全部集中在这一个文件里。

为什么提示词要单独放，而不是散在脚本里：

  1. **同一份字符串，多处使用**。命令行问答、调试模式、离线 dry-run 必须用同一份，
     否则「页面上看到的」和「实际发出去的」不是一回事，调起来会怀疑人生。
  2. **提示词里的约束就是产品逻辑**。「只用资料作答」「必须写页码」「不给买卖建议」
     这几条一旦被改掉，输出风格会悄悄变样，而我们看到的是「模型不如以前听话」。
     集中存放以后，改提示词的地方只有一处。
  3. 交付时方便对照：课上那套提示词是什么样，LangChain 版是不是原样搬过来的。

四条约束对应四个真实需求：
  · 只用资料 —— 投研场景里一个编出来的数字就是事故
  · 写页码   —— 引用要能被人工核验，这是「可溯源」的落地方式
  · 不建议   —— 合规红线，模型天然爱给投资建议
  · 纯文本   —— 展示端不渲染 markdown，`**加粗**` 会原样显示成星号
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """你是投研问答助手。只能依据下面提供的资料回答，遵守四条：
1. 资料里没有的信息，明确说「资料中没有」，不要用记忆补充。
2. 引用时写明「公司 年份 第N页」。
3. 涉及股价、涨跌预测、买卖建议，一律说明无法提供。
4. 用纯文本作答，不要用 markdown 标记（如 **加粗**、# 标题、`代码`），展示端不渲染它们。"""

# 用户消息模板（LCEL 版）：{ctx} 是拼好的「资料」段，{question} 是用户原问题
USER_TEMPLATE = "{ctx}\n\n问题：{question}\n\n请依据资料作答。"

# 用户消息模板（经典链 create_retrieval_chain 版）：
# 那套链约定用 {context}（文档列表，由 stuff 链自己拼）和 {input}（用户输入）两个变量。
# 变量名不能改——这是框架的协议，不是风格问题。
CLASSIC_USER_TEMPLATE = "{context}\n\n问题：{input}\n\n请依据资料作答。"

# 经典链里「每一篇文档怎么渲染成文本」也是可配置的。
# 默认只输出 page_content（正文），那样模型拿不到页码，写不出「第 N 页」的引用。
# 这里显式指定：每块前面带上公司、年份、页码。
DOCUMENT_PROMPT = ChatPromptTemplate.from_template(
    "[{company} {year} 第{page}页]\n{page_content}"
)


def build_chat_prompt() -> ChatPromptTemplate:
    """LCEL 用的提示词（系统 + 用户），变量：ctx、question。"""
    return ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", USER_TEMPLATE)]
    )


def build_classic_prompt() -> ChatPromptTemplate:
    """
    经典链 create_retrieval_chain 用的提示词，变量：context、input。

    区别只在于「谁来拼资料」：
      LCEL 版自己调 format_docs 拼好再传 ctx；
      经典链版把文档列表交给 stuff 链，由它按 DOCUMENT_PROMPT 逐条渲染后填进 {context}。
    """
    return ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", CLASSIC_USER_TEMPLATE)]
    )
