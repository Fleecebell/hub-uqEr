(() => {
  "use strict";

  const TOOL_META = {
    web_search: { label: "联网搜索", icon: "search", amber: false },
    open_url: { label: "网页阅读", icon: "doc", amber: false },
    query_kg: { label: "年报图谱", icon: "graph", amber: true },
  };
  const PROVIDER_LABELS = {
    auto: "自动降级",
    so360: "360 搜索",
    bing: "Bing RSS",
    bing_html: "Bing 网页",
    tavily: "Tavily API",
  };
  const TOOL_SHORT = {
    web_search: "360 → Bing 多源自动降级",
    open_url: "正文清洗 · PDF · focus",
    query_kg: "5 家公司 · 4 类查询",
  };

  const dom = {
    topbar: document.querySelector(".topbar"),
    chipModel: document.getElementById("chipModel"),
    chipSearch: document.getElementById("chipSearch"),
    chipGraph: document.getElementById("chipGraph"),
    newChat: document.getElementById("newChat"),
    newChatMobile: document.getElementById("newChatMobile"),
    toolList: document.getElementById("toolList"),
    banner: document.getElementById("banner"),
    chat: document.getElementById("chat"),
    chatInner: document.getElementById("chatInner"),
    emptyState: document.getElementById("emptyState"),
    examples: document.getElementById("examples"),
    input: document.getElementById("input"),
    btnSearch: document.getElementById("btnSearch"),
    btnAgent: document.getElementById("btnAgent"),
    composerHint: document.getElementById("composerHint"),
    toast: document.getElementById("toast"),
  };

  const state = {
    online: false,
    llmReady: false,
    busy: false,
    runKind: "",
    meta: null,
    sessionId: newSessionId(),
    controller: null,
    stickToBottom: true,
    examplesHead: document.querySelector(".examples-head"),
  };

  let toastTimer = null;

  // ---------------------------------------------------------------- 基础工具
  function newSessionId() {
    if (window.crypto && crypto.randomUUID) {
      return crypto.randomUUID().replace(/-/g, "").slice(0, 16);
    }
    return (Date.now().toString(36) + Math.random().toString(36).slice(2, 10)).slice(0, 16);
  }

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[ch]));
  }

  function safeHttpUrl(raw) {
    const s = String(raw ?? "").trim();
    if (!/^https?:\/\//i.test(s)) return "";
    try {
      const u = new URL(s);
      return (u.protocol === "http:" || u.protocol === "https:") ? u.href : "";
    } catch (e) {
      return "";
    }
  }

  function iconSvg(name) {
    return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><use href="#icon-${name}"></use></svg>`;
  }

  function formatSeconds(ms) {
    return `${(Number(ms || 0) / 1000).toFixed(1)}s`;
  }

  function domainFromUrl(url) {
    try {
      return new URL(url).hostname.replace(/^www\./, "");
    } catch (e) {
      return "";
    }
  }

  function setChip(element, level, text) {
    if (!element) return;
    element.classList.remove("ok", "bad", "warn");
    if (level) element.classList.add(level);
    const span = element.querySelector("span");
    if (span) span.textContent = text;
  }

  function showToast(message) {
    dom.toast.textContent = message;
    dom.toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => dom.toast.classList.remove("show"), 2200);
  }

  function spinner() {
    const s = document.createElement("span");
    s.className = "spinner";
    return s;
  }

  // ---------------------------------------------------------------- 初始化
  function init() {
    dom.newChat.addEventListener("click", newChat);
    if (dom.newChatMobile) dom.newChatMobile.addEventListener("click", newChat);
    dom.input.addEventListener("input", autoGrow);
    dom.input.addEventListener("keydown", onInputKey);
    dom.btnAgent.addEventListener("click", () => submitQuestion("agent"));
    dom.btnSearch.addEventListener("click", () => submitQuestion("search"));
    dom.chat.addEventListener("scroll", () => {
      state.stickToBottom = dom.chat.scrollHeight - dom.chat.scrollTop - dom.chat.clientHeight < 140;
    });
    dom.chatInner.addEventListener("click", onChatClick);
    updateComposerState();
    loadMeta();
  }

  async function loadMeta() {
    try {
      const res = await fetch("/api/meta", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const meta = await res.json();
      state.meta = meta;
      state.online = true;
      state.llmReady = Boolean(meta.llm_configured);
      applyMeta(meta);
    } catch (err) {
      state.online = false;
      state.llmReady = false;
      setChip(dom.chipModel, "bad", "模型 · 无法连接");
      setChip(dom.chipSearch, "bad", "搜索 · 无法连接");
      setChip(dom.chipGraph, "bad", "图谱 · 无法连接");
      showBannerError(`无法连接本机服务：${err.message || err}。请确认已执行 python main.py serve。`);
      updateComposerState();
    }
  }

  function applyMeta(meta) {
    setChip(dom.chipModel, meta.llm_configured ? "ok" : "bad",
      meta.llm_configured ? `模型 · ${meta.llm_model || "已配置"}` : "模型 · 未配置");
    if (dom.chipModel) {
      dom.chipModel.title = meta.llm_configured
        ? `正在使用：${meta.llm_model}  (${meta.llm_base_url || ""})`
        : "未配置模型 API Key；仅可使用搜索自检";
    }
    const provider = meta.search_provider || "auto";
    setChip(dom.chipSearch, "ok", `搜索 · ${provider === "auto" ? "自动" : (PROVIDER_LABELS[provider] || provider)}`);
    dom.chipSearch.title = meta.search_label || "联网搜索";

    const graph = meta.graph || {};
    if (graph.nodes && graph.edges) {
      setChip(dom.chipGraph, "ok", `图谱 · ${graph.nodes} 节点 / ${graph.edges} 边`);
      dom.chipGraph.title = "本地年报图谱：中电科系 5 家上市公司 2023–2025 年";
    } else {
      setChip(dom.chipGraph, "warn", "图谱 · 未就绪");
    }

    dom.banner.hidden = Boolean(meta.llm_configured);
    if (meta.search_provider) {
      dom.chipSearch.title = `搜索配置：${meta.search_label || provider}`;
    }
    renderToolList(meta);
    renderExamples(meta.examples || []);
    updateComposerState();
  }

  function renderToolList(meta) {
    dom.toolList.replaceChildren();
    const tools = Array.isArray(meta.tools) ? meta.tools : [];
    const graph = meta.graph || {};
    const rows = tools.length ? tools : [
      { name: "web_search", description: "联网搜索" },
      { name: "open_url", description: "网页阅读" },
      { name: "query_kg", description: "年报图谱" },
    ];
    rows.forEach((tool) => {
      const spec = TOOL_META[tool.name] || { label: tool.name, icon: "spark", amber: false };
      const row = document.createElement("div");
      row.className = "tool-row";
      if (tool.description) row.title = tool.description;
      const ico = document.createElement("span");
      ico.className = "tool-ico" + (spec.amber ? " amber" : "");
      ico.innerHTML = iconSvg(spec.icon);
      const text = document.createElement("div");
      const title = document.createElement("b");
      title.textContent = spec.label;
      const small = document.createElement("small");
      if (tool.name === "query_kg" && graph.nodes && graph.edges) {
        small.textContent = `${TOOL_SHORT.query_kg} · ${graph.nodes} 节点`;
      } else {
        small.textContent = TOOL_SHORT[tool.name] || "模型可选工具";
      }
      text.append(title, small);
      row.append(ico, text);
      dom.toolList.appendChild(row);
    });
  }

  function renderExamples(examples) {
    dom.examples.replaceChildren();
    if (!examples.length) {
      if (state.examplesHead) state.examplesHead.hidden = true;
      return;
    }
    if (state.examplesHead) state.examplesHead.hidden = false;
    examples.forEach((item) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "example-btn";
      button.title = "点击填入问题，再选择「开始研究」或「仅搜索」";
      const cat = document.createElement("span");
      const isGraph = (item.category || "").includes("图谱");
      cat.className = "ex-cat" + (isGraph ? " teal" : "");
      cat.textContent = item.category || "示例";
      const q = document.createElement("span");
      q.className = "ex-q";
      q.textContent = item.q || "";
      if (item.note) {
        const note = document.createElement("small");
        note.textContent = item.note;
        q.appendChild(note);
      }
      button.append(cat, q);
      button.addEventListener("click", () => {
        dom.input.value = item.q || "";
        autoGrow();
        dom.input.focus();
        showToast("已填入问题，选择「开始研究」或「仅搜索」");
      });
      dom.examples.appendChild(button);
    });
  }

  function showBannerError(message) {
    dom.banner.hidden = false;
    dom.banner.replaceChildren();
    const icon = document.createElement("div");
    icon.className = "warn-ico";
    icon.textContent = "!";
    const text = document.createElement("div");
    const strong = document.createElement("strong");
    strong.textContent = "服务连接失败。";
    text.append(strong, document.createTextNode(message));
    dom.banner.append(icon, text);
  }

  // ---------------------------------------------------------------- 输入与状态
  function updateComposerState() {
    const available = state.online && !state.busy;
    dom.btnAgent.disabled = !(available && state.llmReady);
    dom.btnSearch.disabled = !available;
    dom.newChat.disabled = !state.online || state.busy;
    if (dom.newChatMobile) dom.newChatMobile.disabled = !state.online || state.busy;
    if (!state.online) {
      dom.input.placeholder = "服务未连接，请先启动本机服务";
    } else if (!state.llmReady) {
      dom.input.placeholder = "仅搜索模式：输入关键词后按 Enter";
    } else if (window.matchMedia && window.matchMedia("(max-width: 600px)").matches) {
      dom.input.placeholder = "问一个需要联网核实的问题…";
    } else {
      dom.input.placeholder = "问一个需要联网核实的问题…（Enter 发送，Shift+Enter 换行）";
    }
    dom.composerHint.textContent = state.llmReady
      ? "会先搜索，再打开原文核对 · 引用编号可点击"
      : "当前仅启用联网搜索自检 · 配置模型后可使用 Agent 问答";
  }

  function setBusy(busy, kind = "") {
    state.busy = busy;
    state.runKind = kind;
    updateComposerState();
    const label = dom.btnAgent.querySelector(".btn-label");
    if (label) label.textContent = busy && kind === "agent" ? "研究中…" : "开始研究";
    dom.btnSearch.textContent = busy && kind === "search" ? "搜索中…" : "仅搜索";
  }

  function autoGrow() {
    dom.input.style.height = "auto";
    dom.input.style.height = `${Math.min(dom.input.scrollHeight, 150)}px`;
  }

  function onInputKey(event) {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      submitQuestion();
    }
  }

  function submitQuestion(forceMode) {
    if (state.busy || !state.online) return;
    const question = dom.input.value.trim();
    if (!question) {
      dom.input.focus();
      return;
    }
    let mode = forceMode;
    if (!mode) mode = state.llmReady ? "agent" : "search";
    if (mode === "agent" && !state.llmReady) return;
    dom.input.value = "";
    autoGrow();
    if (mode === "agent") startAgent(question);
    else startSearch(question);
  }

  function newChat() {
    if (state.busy) return;
    const oldId = state.sessionId;
    state.sessionId = newSessionId();
    state.stickToBottom = true;
    dom.chatInner.querySelectorAll(".msg").forEach((node) => node.remove());
    dom.emptyState.hidden = false;
    dom.chat.scrollTop = 0;
    dom.input.value = "";
    autoGrow();
    dom.input.focus();
    // 旧会话已无 UI 引用，顺手释放服务端内存；失败不影响新对话。
    fetch("/api/session/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: oldId }),
    }).catch(() => {});
  }

  // ---------------------------------------------------------------- 发送和流式事件
  function startAgent(question) {
    if (state.busy || !state.llmReady) return;
    addUserMessage(question);
    const card = createAssistantCard("agent");
    state.stickToBottom = true;
    scrollToBottom(true);
    const controller = new AbortController();
    state.controller = controller;
    setBusy(true, "agent");
    let finalReceived = false;

    (async () => {
      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json", "Accept": "text/event-stream" },
          body: JSON.stringify({
            question,
            conversation_id: state.sessionId,
          }),
          signal: controller.signal,
        });
        if (!res.ok) {
          const text = await res.text().catch(() => "");
          throw new Error(text || `HTTP ${res.status}`);
        }
        const ctype = res.headers.get("content-type") || "";
        if (!ctype.includes("text/event-stream")) {
          const text = await res.text().catch(() => "");
          throw new Error(text || "服务返回的不是事件流。");
        }
        await consumeSSE(res, (event) => {
          if (event.conversation_id) state.sessionId = event.conversation_id;
          handleAgentEvent(card, event);
          if (event.type === "final") finalReceived = true;
          if (event.type === "error") card.failed = true;
        });
        if (!finalReceived && !card.failed && !card.completed) {
          showAssistantError(card, "连接结束，但没有收到完整回答。请重试。");
          setCardStatus(card, "连接中断", false);
        }
      } catch (err) {
        if (err && err.name === "AbortError") return;
        showAssistantError(card, `请求失败：${err && err.message ? err.message : err}`);
        setCardStatus(card, "请求失败", false);
      } finally {
        if (state.controller === controller) state.controller = null;
        setBusy(false);
        dom.input.focus();
      }
    })();
  }

  function startSearch(question) {
    if (state.busy) return;
    addUserMessage(question);
    const card = createAssistantCard("search");
    state.stickToBottom = true;
    scrollToBottom(true);
    setBusy(true, "search");

    (async () => {
      try {
        const res = await fetch("/api/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: question, max_results: 5 }),
        });
        if (!res.ok) {
          const text = await res.text().catch(() => "");
          throw new Error(text || `HTTP ${res.status}`);
        }
        const payload = await res.json();
        if (!payload.ok) {
          const isError = payload.error_type !== "empty";
          showAssistantError(card, payload.content || "联网搜索没有返回结果。",
            isError ? "error" : "empty");
          setCardStatus(card, isError ? "搜索出错" : "未找到结果", false);
          return;
        }
        const data = payload.data || {};
        const results = normalizeSources(data.results || []);
        const provider = PROVIDER_LABELS[data.provider] || data.provider || "搜索源";
        const highlight = document.createElement("div");
        highlight.className = "search-highlight";
        highlight.textContent = `找到 ${results.length} 条结果`;
        const strong = document.createElement("strong");
        strong.textContent = `找到 ${results.length} 条结果`;
        highlight.replaceChildren(strong);
        highlight.appendChild(document.createTextNode(` · 搜索源：${provider}`));
        const queryLine = document.createElement("div");
        queryLine.className = "search-query";
        queryLine.textContent = question;
        highlight.appendChild(queryLine);
        card.answerEl.replaceChildren(highlight);
        const hint = document.createElement("div");
        hint.className = "tool-hint";
        hint.textContent = state.llmReady
          ? "当前是直接搜索自检，结果未经模型总结。点击「开始研究」可以让 Agent 打开原文、核对并综合回答。"
          : "这是直接搜索自检，未经过模型总结。配置 API Key 后，「开始研究」会自动打开原文并生成带引用的回答。";
        card.answerEl.appendChild(hint);
        if (results.length) {
          renderSourceCards(card.sourcesEl, results, "检索结果");
        }
        setCardStatus(card, `完成 · ${formatSeconds(payload.latency_ms)}`, false);
        card.completed = true;
        scrollToBottom();
      } catch (err) {
        showAssistantError(card, `搜索请求失败：${err && err.message ? err.message : err}`);
        setCardStatus(card, "搜索出错", false);
      } finally {
        setBusy(false);
        dom.input.focus();
      }
    })();
  }

  async function consumeSSE(response, onEvent) {
    if (!response.body) throw new Error("浏览器不支持流式响应。");
    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) !== -1) {
        const raw = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        dispatchSSEEvent(raw, onEvent);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) dispatchSSEEvent(buffer, onEvent);
  }

  function dispatchSSEEvent(raw, onEvent) {
    const dataLines = raw.split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart());
    if (!dataLines.length) return;
    const payload = dataLines.join("\n").trim();
    if (!payload) return;
    try {
      onEvent(JSON.parse(payload));
    } catch (err) {
      console.error("SSE 解析失败", err, payload);
    }
  }

  // ---------------------------------------------------------------- 消息渲染
  function scrollToBottom(force = false) {
    if (!force && !state.stickToBottom) return;
    requestAnimationFrame(() => {
      dom.chat.scrollTop = dom.chat.scrollHeight;
    });
  }

  function addUserMessage(text) {
    dom.emptyState.hidden = true;
    const msg = document.createElement("div");
    msg.className = "msg user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = "你";
    msg.append(bubble, avatar);
    dom.chatInner.appendChild(msg);
    scrollToBottom(true);
  }

  function createAssistantCard(mode) {
    const root = document.createElement("div");
    root.className = "msg assistant";
    root.innerHTML = `
      <div class="avatar"></div>
      <div class="bubble">
        <div class="msg-head">
          <span class="model-name"></span>
          <span class="status"></span>
          <span class="head-actions"><button class="copy-btn" type="button" hidden>复制</button></span>
        </div>
        <div class="answer"></div>
        <div class="note-slot"></div>
        <div class="trace-wrap" hidden>
          <details class="trace-box" open>
            <summary>执行过程 <span class="trace-count">0 步</span></summary>
            <div class="steps"></div>
          </details>
        </div>
        <div class="sources" hidden></div>
      </div>`;

    const card = {
      mode,
      root,
      bubble: root.querySelector(".bubble"),
      avatar: root.querySelector(".avatar"),
      modelName: root.querySelector(".model-name"),
      statusEl: root.querySelector(".status"),
      answerEl: root.querySelector(".answer"),
      noteSlot: root.querySelector(".note-slot"),
      copyBtn: root.querySelector(".copy-btn"),
      traceWrap: root.querySelector(".trace-wrap"),
      traceBox: root.querySelector(".trace-box"),
      traceCount: root.querySelector(".trace-count"),
      stepsEl: root.querySelector(".steps"),
      sourcesEl: root.querySelector(".sources"),
      steps: new Map(),
      rawAnswer: "",
      completed: false,
      failed: false,
    };
    if (mode === "search") {
      card.avatar.textContent = "搜";
      card.modelName.textContent = "联网搜索 · 工具自检";
      card.traceWrap.remove();
      setCardStatus(card, "正在查看搜索结果…", true);
    } else {
      card.avatar.textContent = "潮";
      card.modelName.textContent = "观潮 Agent";
      setCardStatus(card, "正在理解问题与规划检索…", true);
    }
    const thinking = document.createElement("div");
    thinking.className = "thinking";
    thinking.append(spinner(), document.createTextNode(mode === "search" ? "正在联网搜索…" : "正在理解问题并规划检索…"));
    card.answerEl.appendChild(thinking);
    card.copyBtn.addEventListener("click", async () => {
      if (!card.rawAnswer) return;
      const ok = await copyText(card.rawAnswer);
      showToast(ok ? "已复制回答" : "复制失败，请手动选择文字");
    });
    dom.chatInner.appendChild(root);
    scrollToBottom(true);
    return card;
  }

  function setCardStatus(card, text, loading) {
    card.statusEl.replaceChildren();
    if (loading) card.statusEl.appendChild(spinner());
    card.statusEl.appendChild(document.createTextNode(text));
  }

  function ensureStepCard(card, step) {
    if (card.steps.has(step.step)) return card.steps.get(step.step);
    const meta = TOOL_META[step.tool] || { label: step.tool || "工具", icon: "spark", amber: false };
    const box = document.createElement("div");
    box.className = "step-card";
    box.dataset.step = String(step.step);

    const head = document.createElement("div");
    head.className = "step-head";
    const ico = document.createElement("span");
    ico.className = "step-tool-ico" + (meta.amber ? " amber" : "");
    ico.innerHTML = iconSvg(meta.icon);
    const name = document.createElement("span");
    name.className = "toolname";
    name.textContent = meta.label;
    if (step.tool) name.title = step.tool;
    const arg = document.createElement("span");
    arg.className = "arg";
    arg.textContent = argsPreview(step.tool, step.args || {});
    const status = document.createElement("span");
    status.className = "step-status";
    status.textContent = "执行中…";
    head.append(ico, name, arg, status);

    const thought = document.createElement("div");
    thought.className = "step-thought";
    if (step.thought) thought.textContent = step.thought;
    else thought.hidden = true;

    const detail = document.createElement("div");
    detail.className = "step-body";
    const pending = document.createElement("div");
    pending.className = "step-pending";
    pending.append(spinner(), document.createTextNode("等待工具返回…"));
    detail.appendChild(pending);

    box.append(head, thought, detail);
    card.stepsEl.appendChild(box);
    card.traceWrap.hidden = false;
    const rec = { box, arg, status, thought, detail, pending };
    card.steps.set(step.step, rec);
    card.traceCount.textContent = `${card.steps.size} 步`;
    return rec;
  }

  function updateStepCard(card, step) {
    const rec = ensureStepCard(card, step);
    rec.arg.textContent = argsPreview(step.tool, step.args || {});
    rec.box.classList.toggle("failed", step.ok === false);
    rec.status.textContent = step.ok
      ? `${step.latency_ms || 0}ms · 成功`
      : `${step.error_type || "执行失败"} · ${step.latency_ms || 0}ms`;
    if (step.thought) {
      rec.thought.hidden = false;
      rec.thought.textContent = step.thought;
    } else {
      rec.thought.hidden = true;
    }
    if (rec.pending) {
      rec.pending.remove();
      rec.pending = null;
    }
    rec.detail.replaceChildren();
    const details = document.createElement("details");
    details.className = "step-detail";
    const summary = document.createElement("summary");
    const n = (step.observation || "").length;
    summary.textContent = `查看工具返回（${n} 字符）`;
    const pre = document.createElement("pre");
    pre.textContent = step.observation || "（无输出）";
    details.append(summary, pre);
    rec.detail.appendChild(details);
  }

  function handleAgentEvent(card, event) {
    if (!card || !card.root.isConnected) return;
    switch (event.type) {
      case "start":
        setCardStatus(card, "正在规划检索…", true);
        break;
      case "tool_start": {
        const thinking = card.answerEl.querySelector(".thinking");
        if (thinking) {
          thinking.replaceChildren(
            spinner(),
            document.createTextNode("正在检索并核对证据…")
          );
        }
        ensureStepCard(card, {
          step: event.step,
          tool: event.tool,
          args: event.args || {},
          thought: event.thought || "",
        });
        setCardStatus(card, "正在调用工具…", true);
        scrollToBottom();
        break;
      }
      case "step":
        updateStepCard(card, event.step || {});
        setCardStatus(card, "正在整理证据…", true);
        scrollToBottom();
        break;
      case "final":
        renderFinal(card, event);
        break;
      case "error":
        showAssistantError(card, event.message || "模型调用失败。");
        setCardStatus(card, "出错了", false);
        card.failed = true;
        break;
      default:
        break;
    }
  }

  function renderFinal(card, event) {
    const steps = Array.isArray(event.steps) ? event.steps : [];
    if (steps.length) {
      card.traceWrap.hidden = false;
      steps.forEach((step) => {
        if (!card.steps.has(step.step)) updateStepCard(card, step);
        else updateStepCard(card, step);
      });
    }
    const answer = event.answer || "（没有返回内容）";
    card.rawAnswer = answer;
    card.answerEl.innerHTML = renderMarkdown(answer);
    card.copyBtn.hidden = false;
    renderCitationNote(card, event);
    const sources = normalizeSources(event.sources || []);
    if (sources.length) renderSourceCards(card.sourcesEl, sources, "参考来源");
    else {
      card.sourcesEl.hidden = true;
      card.sourcesEl.replaceChildren();
    }
    const count = steps.length;
    setCardStatus(card, `完成 · ${count} 步 · ${formatSeconds(event.total_ms)}`, false);
    card.completed = true;
    scrollToBottom();
  }

  function renderCitationNote(card, event) {
    card.noteSlot.replaceChildren();
    const invalid = Array.isArray(event.invalid_citations) ? event.invalid_citations : [];
    const sources = Array.isArray(event.sources) ? event.sources : [];
    const cited = Array.isArray(event.cited_ids) ? event.cited_ids : [];
    let message = "";
    if (invalid.length) {
      message = `引用编号校验：回答中出现了不存在的来源 ${invalid.map((x) => `[${x}]`).join("、")}，请核对原文。`;
    } else if (sources.length && !cited.length) {
      message = "引用编号校验：模型没有在正文中标注来源编号，请结合下方来源自行核对。";
    }
    if (!message) return;
    const note = document.createElement("div");
    note.className = "warning-note";
    note.textContent = message;
    card.noteSlot.appendChild(note);
  }

  function showAssistantError(card, message, kind = "error") {
    if (!card) return;
    const box = document.createElement("div");
    box.className = kind === "empty" ? "search-highlight" : "error-box";
    box.textContent = message || "发生错误。";
    card.answerEl.replaceChildren(box);
    const btn = card.copyBtn;
    if (btn) btn.hidden = true;
    card.failed = true;
  }

  // ---------------------------------------------------------------- 来源与复制
  function normalizeSources(list) {
    return (Array.isArray(list) ? list : []).map((item) => {
      const id = item.id || item.source_id || "";
      const url = item.url || "";
      return {
        id,
        title: item.title || "",
        url,
        domain: item.domain || item.source || domainFromUrl(url),
        snippet: item.snippet || "",
        published: item.published || item.date || "",
        opened: Boolean(item.opened),
      };
    });
  }

  function renderSourceCards(container, sources, title) {
    container.replaceChildren();
    if (!sources.length) {
      container.hidden = true;
      return;
    }
    container.hidden = false;
    const heading = document.createElement("div");
    heading.className = "sources-title";
    heading.textContent = title || "参考来源";
    container.appendChild(heading);

    sources.forEach((src) => {
      const href = safeHttpUrl(src.url);
      const card = document.createElement(href ? "a" : "div");
      card.className = "source-card";
      card.dataset.sourceId = src.id;
      if (href) {
        card.href = href;
        card.target = "_blank";
        card.rel = "noopener noreferrer";
        card.title = "打开原网页";
      }
      const top = document.createElement("div");
      top.className = "source-top";
      const sid = document.createElement("span");
      sid.className = "source-sid";
      sid.textContent = src.id || "来源";
      const domain = document.createElement("span");
      domain.className = "source-domain";
      domain.textContent = src.domain || "外部网页";
      const date = document.createElement("span");
      date.className = "source-date";
      date.textContent = src.published || "";
      const badge = document.createElement("span");
      badge.className = "source-badge" + (src.opened ? "" : " unopened");
      badge.textContent = src.opened ? "已读原文" : "搜索结果";
      top.append(sid, domain);
      if (src.published) top.appendChild(date);
      top.appendChild(badge);
      const titleEl = document.createElement("div");
      titleEl.className = "source-title";
      titleEl.textContent = src.title || src.url || "未命名来源";
      card.append(top, titleEl);
      if (src.snippet) {
        const snippet = document.createElement("div");
        snippet.className = "source-snippet";
        snippet.textContent = src.snippet;
        card.appendChild(snippet);
      }
      container.appendChild(card);
    });
  }

  function onChatClick(event) {
    const cite = event.target.closest(".cite");
    if (cite) {
      event.preventDefault();
      const message = cite.closest(".msg");
      const id = (cite.dataset.cite || "").toUpperCase();
      const target = message
        ? message.querySelector(`.source-card[data-source-id="${id}"]`)
        : null;
      if (!target) {
        showToast(`本回答没有 ${id} 的来源卡片`);
        return;
      }
      target.scrollIntoView({ behavior: "smooth", block: "center" });
      target.classList.remove("flash");
      void target.offsetWidth;
      target.classList.add("flash");
    }
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (e) {
      // 某些浏览器在非安全上下文禁用剪贴板，走下面的降级方案
    }
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      return ok;
    } catch (e) {
      return false;
    }
  }

  function argsPreview(tool, args) {
    if (!args) return "";
    if (tool === "web_search") {
      return `「${args.query || ""}」${args.site ? ` · site:${args.site}` : ""}`;
    }
    if (tool === "open_url") {
      return `${args.url || ""}${args.focus ? ` · focus=${args.focus}` : ""}`;
    }
    if (tool === "query_kg") {
      const parts = [args.op, args.company, args.party, args.group];
      if (Array.isArray(args.years) && args.years.length) parts.push(args.years.join(","));
      return parts.filter(Boolean).join(" · ");
    }
    try { return JSON.stringify(args); } catch (e) { return ""; }
  }

  // ---------------------------------------------------------------- Markdown 渲染
  function inlineMarkdown(escaped) {
    let s = String(escaped || "");
    const codeSpans = [];
    s = s.replace(/`([^`\n]+)`/g, (_, code) => {
      codeSpans.push(code);
      return `\u0001C${codeSpans.length - 1}\u0001`;
    });
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
      const safe = safeHttpUrl(url.replace(/&amp;/g, "&"));
      if (!safe) return label;
      return `<a href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });
    s = s.replace(/\[([SKL]\d+)\]/g, (_, id) =>
      `<button type="button" class="cite" data-cite="${id.toUpperCase()}">${id.toUpperCase()}</button>`);
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\u0001C(\d+)\u0001/g, (_, idx) => `<code>${codeSpans[Number(idx)] || ""}</code>`);
    return s;
  }

  function isTableSeparator(line) {
    const raw = String(line || "").trim().replace(/^\|/, "").replace(/\|$/, "");
    if (!raw.includes("-")) return false;
    const cells = raw.split("|");
    return cells.length > 0 && cells.every((cell) => /^\s*:?-{3,}:?\s*$/.test(cell));
  }

  function splitTableRow(line) {
    let raw = String(line || "").trim();
    if (raw.startsWith("|")) raw = raw.slice(1);
    if (raw.endsWith("|")) raw = raw.slice(0, -1);
    return raw.split("|").map((cell) => cell.trim());
  }

  function isBlockStart(lines, index) {
    const line = lines[index] || "";
    const trimmed = line.trim();
    if (!trimmed) return true;
    if (/^\u0000F\d+\u0000$/.test(trimmed)) return true;
    if (/^(#{1,6})\s+/.test(line)) return true;
    if (/^&gt;\s?/.test(trimmed)) return true;
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) return true;
    if (/^\s*[-*+]\s+/.test(line)) return true;
    if (/^\s*\d+[.)、]\s+/.test(line)) return true;
    if (line.includes("|") && index + 1 < lines.length && isTableSeparator(lines[index + 1])) {
      return true;
    }
    return false;
  }

  function renderMarkdown(markdown) {
    let source = String(markdown || "").replace(/\r\n?/g, "\n");
    const fences = [];
    source = source.replace(/```[^\n]*\n?([\s\S]*?)```/g, (_, code) => {
      fences.push(code.replace(/\n$/, ""));
      return `\n\u0000F${fences.length - 1}\u0000\n`;
    });
    const lines = escapeHtml(source).split("\n");
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) { i += 1; continue; }

      const fence = trimmed.match(/^\u0000F(\d+)\u0000$/);
      if (fence) {
        out.push(`<pre><code>${escapeHtml(fences[Number(fence[1])] || "")}</code></pre>`);
        i += 1;
        continue;
      }

      const heading = line.match(/^(#{1,6})\s+(.+)$/);
      if (heading) {
        const level = Math.min(heading[1].length + 1, 6);
        out.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`);
        i += 1;
        continue;
      }

      if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
        out.push("<hr>");
        i += 1;
        continue;
      }

      if (line.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
        const headers = splitTableRow(line);
        const widths = headers.length;
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
          rows.push(splitTableRow(lines[i]));
          i += 1;
        }
        const head = headers.map((cell) => `<th>${inlineMarkdown(cell)}</th>`).join("");
        const body = rows.map((cells) => {
          const padded = Array.from({ length: widths }, (_, idx) => cells[idx] || "");
          return `<tr>${padded.map((cell) => `<td>${inlineMarkdown(cell)}</td>`).join("")}</tr>`;
        }).join("");
        out.push(`<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`);
        continue;
      }

      if (/^&gt;\s?/.test(trimmed)) {
        const parts = [];
        while (i < lines.length && /^&gt;\s?/.test(lines[i].trim())) {
          parts.push(lines[i].trim().replace(/^&gt;\s?/, ""));
          i += 1;
        }
        out.push(`<blockquote>${inlineMarkdown(parts.join("<br>"))}</blockquote>`);
        continue;
      }

      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*[-*+]\s+/, ""));
          i += 1;
        }
        out.push(`<ul>${items.map((item) => `<li>${inlineMarkdown(item)}</li>`).join("")}</ul>`);
        continue;
      }

      if (/^\s*\d+[.)、]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+[.)、]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*\d+[.)、]\s+/, ""));
          i += 1;
        }
        out.push(`<ol>${items.map((item) => `<li>${inlineMarkdown(item)}</li>`).join("")}</ol>`);
        continue;
      }

      const paragraph = [line];
      i += 1;
      while (i < lines.length && !isBlockStart(lines, i) && lines[i].trim()) {
        paragraph.push(lines[i]);
        i += 1;
      }
      out.push(`<p>${inlineMarkdown(paragraph.join("<br>"))}</p>`);
    }
    return out.join("");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
