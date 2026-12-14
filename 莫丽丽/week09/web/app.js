"use strict";
const byId = id => document.getElementById(id);
const engine = byId("engine"), mode = byId("mode"), input = byId("question");
const log = byId("log"), scrollArea = byId("scroll");
let settings = {}, traces = [], history = [], busy = false;

function element(tag, text, parent, className = "") {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    parent.append(node);
    return node;
}

const examples = [
    ["核对一条消息", "中国中铁重大工程合计中标 548.6 亿元，对吗？"],
    ["查正文金额", "notice-09 的中标价是多少？请引用原句。"],
    ["比较两个项目", "比较 notice-01 和 notice-02 的中标金额，相差多少元？"],
    ["从候选中选择", "请列出中国铁建的中标资料，我再选一条。"]
];
for (const [label, question] of examples) {
    const button = element("button", "", byId("examples"));
    element("b", label, button);
    button.append(question);
    button.onclick = () => { input.value = question; input.focus(); };
}

function update() {
    const hints = [];
    if (engine.value === "rules") hints.push("规则演示支持示例问题，也可输入“搜索 关键词”或资料编号。");
    else if (!settings.model) hints.push("请在 PyCharm 配置 LLM_API_KEY 并重启。");
    else hints.push("模型会收到问题、近期对话和工具返回的资料。");
    if (mode.value !== "function_call" && !settings.mcp) hints.push("当前解释器需要安装 MCP 依赖。");
    if (mode.value === "remote" && !settings.remote) hints.push("请配置 AWARD_MCP_URL。");
    byId("hint").textContent = hints.join(" ");
    for (const id of ["send","reset","engine","mode","question"]) byId(id).disabled = busy;
    byId("save").disabled = !traces.length;
    byId("welcome").hidden = log.childElementCount > 0;
    byId("send").textContent = busy ? "核查中" : "发送";
    scrollArea.scrollTop = traces.length || log.childElementCount ? scrollArea.scrollHeight : 0;
}
engine.onchange = mode.onchange = update;
fetch("/api/settings").then(r => r.json()).then(data => {
    settings = data;
    engine.value = data.model ? "model" : "rules";
    mode.value = data.mcp ? "mcp" : "function_call";
    byId("count").textContent = data.count + " 篇中标资料 · 4 个工具";
    update();
}).catch(() => { byId("hint").textContent = "无法读取服务设置，请刷新。"; });

byId("reset").onclick = () => {
    traces = []; history = []; log.replaceChildren(); input.value = ""; update(); input.focus();
};
byId("save").onclick = () => {
    const blob = new Blob([JSON.stringify(traces, null, 2)], {type:"application/json"});
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "award-chat-" + Date.now() + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
input.onkeydown = event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault(); input.form.requestSubmit();
    }
};
input.form.onsubmit = async event => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question || busy) return;
    busy = true; input.value = "";
    element("div", question, log, "message user");
    const box = element("article", "正在核查…", log, "message");
    update();
    try {
        const response = await fetch("/api/chat", {
            method:"POST", headers:{"Content-Type":"application/json"},
            body:JSON.stringify({question, engine:engine.value, mode:mode.value, history:history.slice(-12)})
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "服务请求失败");
        traces.push(result);
        history.push({role:"user",content:question},{role:"assistant",content:result.final_answer});
        box.replaceChildren();
        const source = result.connection ? "MCP / " + result.connection.transport : "本地函数";
        element("div", [result.model || "离线规则", source, result.steps.length + " 次调用", result.elapsed_ms + " ms"].join(" · "), box, "meta");
        element("div",result.final_answer,box);
        if (result.audit.unsupported.length) {
            element("div","以下金额在本轮问题和工具结果中找不到对应数值，请复核：" + result.audit.unsupported.join("、"),box,"error");
        }
        for (const step of result.steps) {
            const details = element("details","",box);
            element("summary",step.tool + "  ·  " + step.observation.status + "  ·  " + step.latency_ms + " ms",details);
            element("pre",JSON.stringify(step,null,2),details);
            for (const hit of step.observation.hits || []) {
                const button = element("button","核对 " + hit.doc_id,details);
                button.onclick = () => { input.value = "请核对 " + hit.doc_id + " 的中标金额"; input.focus(); };
            }
        }
    } catch (error) {
        box.textContent = error.message; box.classList.add("error"); input.value = question;
    } finally {
        busy = false; update(); input.focus();
    }
};
