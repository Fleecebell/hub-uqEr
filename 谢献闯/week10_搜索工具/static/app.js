/* ============================================================
   DeepSearch 前端
   - SSE 流式渲染
   - 原生 JS 的安全 Markdown 渲染（先转义，再处理格式）
   - 对话保存在 localStorage，刷新后仍可回看
   ============================================================ */

(() => {
  "use strict";

  const STORAGE_KEY = "deepsearch.conversations.v1";
  const MAX_HISTORY_MESSAGES = 8;
  const MAX_CONVERSATIONS = 20;

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const elements = {
    sidebar: $("#sidebar"),
    sidebarBackdrop: $("#sidebarBackdrop"),
    mobileMenuBtn: $("#mobileMenuBtn"),
    newChatBtn: $("#newChatBtn"),
    chatList: $("#chatList"),
    welcome: $("#welcome"),
    exampleGrid: $("#exampleGrid"),
    chatScroll: $("#chatScroll"),
    messages: $("#messages"),
    chatForm: $("#chatForm"),
    messageInput: $("#messageInput"),
    sendBtn: $("#sendBtn"),
    charCount: $("#charCount"),
    modelLabel: $("#modelLabel"),
    todayChip: $("#todayChip"),
    toast: $("#toast"),
  };

  let conversations = [];
  let activeId = null;
  let isStreaming = false;
  let abortController = null;
  let health = { key_configured: false };
  let answerFrame = null;
  let currentRun = null;

  /* ------------------------------------------------------------
     Utilities
     ------------------------------------------------------------ */

  const escapeHtml = (value) =>
    String(value ?? "").replace(/[&<>"']/g, (char) => {
      return {
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      }[char];
    });

  const uid = () =>
    (window.crypto && typeof window.crypto.randomUUID === "function"
      ? window.crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2)}`);

  const safeHttpUrl = (value) => {
    try {
      const url = new URL(value);
      return url.protocol === "http:" || url.protocol === "https:" ? url.href : "#";
    } catch {
      return "#";
    }
  };

  const domainOf = (value) => {
    try {
      return new URL(value).hostname.replace(/^www\./, "");
    } catch {
      return "网页";
    }
  };

  const formatTime = (timestamp) => {
    try {
      return new Date(timestamp).toLocaleTimeString("zh-CN", {
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return "";
    }
  };

  const formatDuration = (ms) => {
    if (!Number.isFinite(Number(ms))) return "";
    const value = Number(ms);
    if (value < 1000) return `${value}ms`;
    return `${(value / 1000).toFixed(1)}s`;
  };

  const truncate = (value, limit) => {
    const text = String(value || "").replace(/\s+/g, " ").trim();
    return text.length > limit ? `${text.slice(0, limit)}…` : text;
  };

  const plainPreview = (markdown) =>
    truncate(
      String(markdown || "")
        .replace(/[`*_>#|]/g, " ")
        .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
        .replace(/\[(?:S\d+|来源\d*)\]/gi, " ")
        .replace(/\s+/g, " "),
      54
    );

  let toastTimer = null;
  function toast(message, duration = 2600) {
    if (!elements.toast) return;
    elements.toast.textContent = message;
    elements.toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => elements.toast.classList.remove("show"), duration);
  }

  function openSidebar() {
    elements.sidebar.classList.add("open");
    elements.sidebarBackdrop.classList.add("show");
  }

  function closeSidebar() {
    elements.sidebar.classList.remove("open");
    elements.sidebarBackdrop.classList.remove("show");
  }

  /* ------------------------------------------------------------
     Safe Markdown rendering
     Everything is HTML-escaped first; only whitelisted formatting
     is then turned back into markup.
     ------------------------------------------------------------ */

  function renderInline(text) {
    let html = escapeHtml(text);

    const codeSpans = [];
    html = html.replace(/`([^`]+)`/g, (_, code) => {
      codeSpans.push(`<code>${code}</code>`);
      return `\u0000${codeSpans.length - 1}\u0000`;
    });

    html = html.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      (_, label, url) =>
        `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`
    );

    html = html.replace(/[\[【]\s*S(\d+)\s*[\]】]/g, (_, number) => {
      return `<button type="button" class="citation" data-citation="S${number}" title="查看来源 S${number}">S${number}</button>`;
    });

    html = html
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/~~([^~]+)~~/g, "<del>$1</del>");

    html = html.replace(/\u0000(\d+)\u0000/g, (_, index) => codeSpans[Number(index)] || "");

    return html;
  }

  function splitTableRow(line) {
    return line
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => cell.trim());
  }

  function isTableDivider(line) {
    return /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(line);
  }

  function isTableStart(lines, index) {
    return (
      index + 1 < lines.length &&
      lines[index].includes("|") &&
      isTableDivider(lines[index + 1])
    );
  }

  function isBlockStart(lines, index) {
    const line = lines[index] || "";
    if (!line.trim()) return true;
    if (/^#{1,4}\s+/.test(line)) return true;
    if (/^\s*(?:[-*+]|\d+[.)])\s+/.test(line)) return true;
    if (/^\s*>\s?/.test(line)) return true;
    if (/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(line)) return true;
    if (isTableStart(lines, index)) return true;
    return false;
  }

  function renderBlocks(text) {
    const lines = text.replace(/^\n+|\n+$/g, "").split("\n");
    let html = "";
    let index = 0;

    while (index < lines.length) {
      const line = lines[index];

      if (!line.trim()) {
        index += 1;
        continue;
      }

      if (isTableStart(lines, index)) {
        const headers = splitTableRow(lines[index]);
        index += 2;
        const rows = [];
        while (index < lines.length && lines[index].trim() && lines[index].includes("|")) {
          rows.push(splitTableRow(lines[index]));
          index += 1;
        }
        const headCells = headers.map((cell) => `<th>${renderInline(cell)}</th>`).join("");
        const bodyRows = rows
          .map((row) => {
            const cells = headers
              .map((_, cellIndex) => `<td>${renderInline(row[cellIndex] || "")}</td>`)
              .join("");
            return `<tr>${cells}</tr>`;
          })
          .join("");
        html += `<div class="table-wrap"><table><thead><tr>${headCells}</tr></thead><tbody>${bodyRows}</tbody></table></div>`;
        continue;
      }

      const heading = line.match(/^(#{1,4})\s+(.+)$/);
      if (heading) {
        const level = heading[1].length;
        html += `<h${level}>${renderInline(heading[2].replace(/\s+#+\s*$/, ""))}</h${level}>`;
        index += 1;
        continue;
      }

      if (/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(line)) {
        html += "<hr>";
        index += 1;
        continue;
      }

      if (/^\s*>\s?/.test(line)) {
        const quoted = [];
        while (index < lines.length && /^\s*>\s?/.test(lines[index])) {
          quoted.push(lines[index].replace(/^\s*>\s?/, ""));
          index += 1;
        }
        html += `<blockquote>${quoted.map(renderInline).join("<br>")}</blockquote>`;
        continue;
      }

      const unordered = line.match(/^\s*[-*+]\s+(.+)$/);
      const ordered = line.match(/^\s*\d+[.)]\s+(.+)$/);
      if (unordered || ordered) {
        const tag = unordered ? "ul" : "ol";
        const items = [];
        const matcher = unordered ? /^\s*[-*+]\s+(.+)$/ : /^\s*\d+[.)]\s+(.+)$/;
        while (index < lines.length) {
          const match = lines[index].match(matcher);
          if (!match) break;
          items.push(`<li>${renderInline(match[1])}</li>`);
          index += 1;
        }
        html += `<${tag}>${items.join("")}</${tag}>`;
        continue;
      }

      const paragraph = [line.trim()];
      index += 1;
      while (index < lines.length && lines[index].trim() && !isBlockStart(lines, index)) {
        paragraph.push(lines[index].trim());
        index += 1;
      }
      html += `<p>${paragraph.map(renderInline).join("<br>")}</p>`;
    }

    return html;
  }

  function renderMarkdown(text) {
    const source = String(text || "").replace(/\r\n?/g, "\n");
    if (!source.trim()) return "";
    const segments = source.split("```");
    let html = "";

    segments.forEach((segment, index) => {
      if (index % 2 === 1) {
        let language = "";
        let code = segment;
        const newline = segment.indexOf("\n");
        if (newline !== -1) {
          const candidate = segment.slice(0, newline).trim();
          if (/^[A-Za-z0-9_+#.-]{1,24}$/.test(candidate)) {
            language = candidate;
            code = segment.slice(newline + 1);
          }
        }
        html += `<pre><code${language ? ` data-lang="${escapeHtml(language)}"` : ""}>${escapeHtml(
          code.replace(/\n$/, "")
        )}</code></pre>`;
      } else {
        html += renderBlocks(segment);
      }
    });

    return html;
  }

  /* ------------------------------------------------------------
     Conversations / storage
     ------------------------------------------------------------ */

  function loadStore() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const data = JSON.parse(raw);
      if (!data || !Array.isArray(data.conversations)) return;
      conversations = data.conversations
        .filter((conversation) => conversation && Array.isArray(conversation.messages))
        .map((conversation) => ({
          id: conversation.id || uid(),
          title: conversation.title || "新对话",
          createdAt: conversation.createdAt || Date.now(),
          updatedAt: conversation.updatedAt || Date.now(),
          messages: conversation.messages.map((message) => ({
            ...message,
            ts: message.ts || Date.now(),
          })),
        }))
        .slice(-MAX_CONVERSATIONS);
      if (data.activeId && conversations.some((conversation) => conversation.id === data.activeId)) {
        activeId = data.activeId;
      }
    } catch (error) {
      console.warn("读取本地对话失败", error);
      conversations = [];
    }
  }

  function persist() {
    try {
      const storeItems = conversations
        .filter((conversation) => conversation.messages.length > 0)
        .slice(-MAX_CONVERSATIONS)
        .map((conversation) => ({
          id: conversation.id,
          title: conversation.title,
          createdAt: conversation.createdAt,
          updatedAt: conversation.updatedAt,
          messages: conversation.messages,
        }));
      if (activeId && storeItems.some((conversation) => conversation.id === activeId)) {
        localStorage.setItem(
          STORAGE_KEY,
          JSON.stringify({ conversations: storeItems, activeId })
        );
      } else {
        localStorage.setItem(STORAGE_KEY, JSON.stringify({ conversations: storeItems }));
      }
    } catch (error) {
      console.warn("保存本地对话失败", error);
    }
  }

  function createConversation() {
    const conversation = {
      id: uid(),
      title: "新对话",
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: [],
    };
    conversations.push(conversation);
    activeId = conversation.id;
    return conversation;
  }

  function currentConversation() {
    let conversation = conversations.find((item) => item.id === activeId);
    if (!conversation) {
      conversation = createConversation();
      activeId = conversation.id;
    }
    return conversation;
  }

  function renderChatList() {
    const visible = conversations
      .filter((conversation) => conversation.messages.length > 0)
      .slice()
      .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));

    if (!visible.length) {
      elements.chatList.innerHTML =
        '<div class="chat-empty">还没有对话记录。<br>从右侧挑一个问题开始吧。</div>';
      return;
    }

    elements.chatList.innerHTML = visible
      .map((conversation) => {
        const lastAssistant = [...conversation.messages]
          .reverse()
          .find((message) => message.role === "assistant");
        const lastUser = [...conversation.messages]
          .reverse()
          .find((message) => message.role === "user");
        const preview = lastAssistant
          ? plainPreview(lastAssistant.content)
          : lastUser
          ? `你：${truncate(lastUser.content, 44)}`
          : "";
        return `
          <div class="chat-item ${conversation.id === activeId ? "active" : ""}" data-chat-id="${conversation.id}">
            <button class="chat-open" type="button" aria-label="打开对话：${escapeHtml(conversation.title)}">
              <svg><use href="#i-chat"></use></svg>
              <span class="chat-item-body">
                <span class="chat-item-title">${escapeHtml(conversation.title)}</span>
                <span class="chat-item-preview">${escapeHtml(preview)}</span>
              </span>
            </button>
            <button class="chat-delete" type="button" data-delete-chat="${conversation.id}" aria-label="删除对话">
              <svg><use href="#i-trash"></use></svg>
            </button>
          </div>`;
      })
      .join("");
  }

  function selectConversation(id) {
    if (isStreaming) {
      toast("请先停止当前回答，再切换对话。");
      return;
    }
    if (id === activeId) {
      closeSidebar();
      return;
    }
    if (!conversations.some((conversation) => conversation.id === id)) return;
    activeId = id;
    closeSidebar();
    renderConversation();
    renderChatList();
    persist();
  }

  function deleteConversation(id) {
    if (isStreaming) {
      toast("请先停止当前回答，再删除对话。");
      return;
    }
    const target = conversations.find((conversation) => conversation.id === id);
    if (!target) return;
    if (!window.confirm(`删除对话“${truncate(target.title, 26)}”？此操作不可恢复。`)) return;
    conversations = conversations.filter((conversation) => conversation.id !== id);
    if (activeId === id) {
      const next = conversations
        .filter((conversation) => conversation.messages.length > 0)
        .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))[0];
      activeId = next ? next.id : null;
      const conversation = next || createConversation();
      activeId = conversation.id;
      renderConversation();
    }
    renderChatList();
    persist();
  }

  /* ------------------------------------------------------------
     Message rendering
     ------------------------------------------------------------ */

  function showWelcome(show) {
    elements.welcome.classList.toggle("hidden", !show);
  }

  function renderConversation() {
    const conversation = currentConversation();
    elements.messages.innerHTML = "";
    showWelcome(conversation.messages.length === 0);
    conversation.messages.forEach((message) => {
      appendMessage(message);
    });
    if (conversation.messages.length) {
      requestAnimationFrame(() => scrollToBottom(true));
    }
  }

  function appendMessage(message) {
    if (message.role === "user") {
      const node = document.createElement("div");
      node.className = "msg-user message";
      const bubble = document.createElement("div");
      bubble.className = "msg-user-bubble";
      bubble.textContent = message.content;
      node.appendChild(bubble);
      elements.messages.appendChild(node);
      scrollToBottom();
      return node;
    }

    const root = document.createElement("article");
    root.className = "message msg-assistant";
    root.innerHTML = `
      <div class="assistant-avatar" aria-hidden="true">
        <svg><use href="#i-spark"></use></svg>
      </div>
      <div class="assistant-body">
        <div class="assistant-meta">
          <span class="assistant-name">DeepSearch</span>
          <span class="assistant-model">${escapeHtml(health.model || "DeepSeek-V4.1-Flash")}</span>
          <span class="assistant-time">${escapeHtml(formatTime(message.ts))}</span>
        </div>
        <div class="live-status" data-role="live" hidden>
          <span class="status-dots"><i></i><i></i><i></i></span>
          <span data-role="live-text"></span>
        </div>
        <details class="trace" data-role="trace" hidden open>
          <summary>
            <span class="trace-signal"><svg><use href="#i-search"></use></svg></span>
            <span class="trace-title">检索过程</span>
            <span class="trace-state" data-role="trace-state">进行中</span>
            <span class="trace-steps" data-role="trace-steps"></span>
            <svg class="trace-chevron"><use href="#i-chevron"></use></svg>
          </summary>
          <div class="trace-body">
            <ol class="trace-list" data-role="trace-list"></ol>
          </div>
        </details>
        <div class="answer-pending" data-role="pending">
          <span class="pending-bars"><i></i><i></i><i></i></span>
          <span>正在全网检索与核对</span>
        </div>
        <div class="answer markdown" data-role="answer"></div>
        <div class="assistant-error" data-role="error" hidden>
          <svg><use href="#i-shield"></use></svg>
          <span data-role="error-text"></span>
        </div>
        <div class="message-actions" data-role="actions" hidden>
          <button class="mini-action" type="button" data-action="copy">
            <svg><use href="#i-copy"></use></svg><span>复制回答</span>
          </button>
        </div>
        <div class="sources-wrap" data-role="sources" hidden>
          <div class="sources-head">
            <span class="sources-head-title"><svg><use href="#i-book"></use></svg> 参考来源</span>
            <span class="sources-count" data-role="sources-count">0</span>
            <span class="sources-note">点击原文核对</span>
          </div>
          <div class="sources-grid" data-role="sources-grid"></div>
        </div>
        <div class="usage-line" data-role="usage" hidden></div>
      </div>`;

    const els = {
      root,
      live: $('[data-role="live"]', root),
      liveText: $('[data-role="live-text"]', root),
      trace: $('[data-role="trace"]', root),
      traceState: $('[data-role="trace-state"]', root),
      traceSteps: $('[data-role="trace-steps"]', root),
      traceList: $('[data-role="trace-list"]', root),
      pending: $('[data-role="pending"]', root),
      answer: $('[data-role="answer"]', root),
      error: $('[data-role="error"]', root),
      errorText: $('[data-role="error-text"]', root),
      actions: $('[data-role="actions"]', root),
      sources: $('[data-role="sources"]', root),
      sourcesCount: $('[data-role="sources-count"]', root),
      sourcesGrid: $('[data-role="sources-grid"]', root),
      usage: $('[data-role="usage"]', root),
    };
    root._els = els;

    root.addEventListener("click", (event) => {
      const citation = event.target.closest(".citation");
      if (citation) {
        highlightSource(root, citation.dataset.citation);
        return;
      }
      const copyButton = event.target.closest('[data-action="copy"]');
      if (copyButton) {
        copyAnswer(root);
      }
    });

    elements.messages.appendChild(root);
    updateAssistant(message, els);
    scrollToBottom();
    return root;
  }

  function updateAssistant(message, els) {
    const root = els.root;
    root.classList.toggle("done", Boolean(message.done));
    root.classList.toggle("streaming", Boolean(message.streaming));

    const answer = message.content || "";
    if (els.answer.innerHTML !== renderMarkdown(answer)) {
      els.answer.innerHTML = renderMarkdown(answer);
    }
    els.answer.classList.toggle("has-content", Boolean(answer.trim()));

    const showPending = !message.done && !answer.trim() && !message.error;
    els.pending.hidden = !showPending;
    els.live.hidden = !message.status || message.done;
    if (message.status) {
      els.liveText.textContent = message.status;
    }

    if (message.trace && message.trace.length) {
      renderTrace(message, els);
    } else {
      els.trace.hidden = true;
    }

    if (message.error) {
      els.error.hidden = false;
      els.errorText.textContent = message.error;
    } else {
      els.error.hidden = true;
    }

    if (message.done) {
      els.actions.hidden = false;
      if (message.sources && message.sources.length) {
        renderSources(message, els);
      } else {
        els.sources.hidden = true;
      }
      if (message.stats) {
        renderUsage(message, els);
      }
    } else {
      els.actions.hidden = true;
      els.sources.hidden = true;
      els.usage.hidden = true;
    }
  }

  function renderTrace(message, els) {
    const trace = message.trace || [];
    els.trace.hidden = trace.length === 0;
    if (!trace.length) return;

    const searches = trace.filter((item) => item.name === "web_search").length;
    const reads = trace.filter((item) => item.name === "open_url").length;
    const parts = [];
    if (searches) parts.push(`${searches} 次搜索`);
    if (reads) parts.push(`${reads} 次阅读`);
    els.traceSteps.textContent = parts.join(" · ");
    els.traceState.textContent = message.done
      ? message.error || message.stopped
        ? "已停止"
        : "已完成"
      : "进行中";

    els.traceList.innerHTML = trace
      .map((item) => {
        const statusClass =
          item.ok === null || item.ok === undefined
            ? "pending"
            : item.ok
            ? ""
            : "error";
        let icon = "i-search";
        let label = "联网搜索";
        if (item.name === "open_url") {
          icon = "i-book";
          label = "阅读网页";
        } else if (item.name !== "web_search") {
          icon = "i-spark";
          label = "调用工具";
        }
        const arg =
          item.name === "open_url"
            ? item.arguments && item.arguments.url
            : item.arguments && item.arguments.query;
        return `
          <li class="trace-item ${statusClass}">
            <span class="trace-item-icon"><svg><use href="#${icon}"></use></svg></span>
            <div class="trace-item-content">
              <div class="trace-item-head">
                <span class="trace-tool">${escapeHtml(label)}</span>
                <span class="trace-arg">${escapeHtml(truncate(arg || "（无参数）", 150))}</span>
              </div>
              <div class="trace-result">${escapeHtml(
                item.summary ||
                  (statusClass === "pending" ? "正在执行…" : statusClass === "error" ? "工具调用失败" : "")
              )}</div>
            </div>
          </li>`;
      })
      .join("");
  }

  function sourceCardHtml(source) {
    const url = safeHttpUrl(source.url);
    const dateText = source.published
      ? String(source.published).slice(0, 10)
      : source.provider || "网页";
    return `
      <a class="source-card" data-source-id="${escapeHtml(source.id)}" href="${escapeHtml(
        url
      )}" target="_blank" rel="noopener noreferrer">
        <span class="source-card-top">
          <span class="source-id">${escapeHtml(source.id)}</span>
          <span class="source-domain">${escapeHtml(domainOf(source.url))}</span>
          ${source.read ? '<span class="source-read">已读原文</span>' : ""}
        </span>
        <span class="source-card-title">${escapeHtml(source.title || "未命名来源")}</span>
        <span class="source-card-snippet">${escapeHtml(source.snippet || "点击打开原始网页查看。")}</span>
        <span class="source-card-meta">
          <svg><use href="#i-clock"></use></svg>
          ${escapeHtml(dateText)}
        </span>
        <svg class="external-mark"><use href="#i-external"></use></svg>
      </a>`;
  }

  function renderSources(message, els) {
    const sources = message.sources || [];
    els.sources.hidden = sources.length === 0;
    els.sourcesCount.textContent = String(sources.length);
    els.sourcesGrid.innerHTML = sources.map(sourceCardHtml).join("");
  }

  function renderUsage(message, els) {
    if (!message.stats) {
      els.usage.hidden = true;
      return;
    }
    const stats = message.stats;
    const parts = [];
    if (stats.elapsed_ms) {
      parts.push(
        `<span><svg><use href="#i-clock"></use></svg> 用时 ${escapeHtml(formatDuration(stats.elapsed_ms))}</span>`
      );
    }
    if (Number(stats.searches)) {
      parts.push(`<span>检索 ${Number(stats.searches)} 次</span>`);
    }
    if (Number(stats.fetches)) {
      parts.push(`<span>阅读 ${Number(stats.fetches)} 页</span>`);
    }
    const tokens = Number(stats.prompt_tokens || 0) + Number(stats.completion_tokens || 0);
    if (tokens > 0) {
      parts.push(`<span>${tokens.toLocaleString("zh-CN")} tokens</span>`);
    }
    if (!parts.length) {
      els.usage.hidden = true;
      return;
    }
    els.usage.hidden = false;
    els.usage.innerHTML = parts.join("");
  }

  function highlightSource(root, sourceId) {
    const card = $(`.source-card[data-source-id="${sourceId}"]`, root);
    if (!card) {
      toast(`本轮回答中找不到来源 ${sourceId}，可能已被截断。`);
      return;
    }
    $$(".source-card.highlight", root).forEach((item) => item.classList.remove("highlight"));
    card.classList.add("highlight");
    card.scrollIntoView({ behavior: "smooth", block: "center" });
    setTimeout(() => card.classList.remove("highlight"), 2200);
  }

  async function copyAnswer(root) {
    const answer = $('[data-role="answer"]', root);
    if (!answer) return;
    const text = answer.innerText.trim();
    if (!text) return;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const textarea = document.createElement("textarea");
        textarea.value = text;
        textarea.style.position = "fixed";
        textarea.style.opacity = "0";
        document.body.appendChild(textarea);
        textarea.select();
        document.execCommand("copy");
        textarea.remove();
      }
      toast("回答已复制");
    } catch {
      toast("复制失败，请手动选择文字复制。");
    }
  }

  /* ------------------------------------------------------------
     Streaming / Agent run
     ------------------------------------------------------------ */

  function scrollToBottom(force = false) {
    const container = elements.chatScroll;
    if (!container) return;
    const nearBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 220;
    if (force || nearBottom) {
      container.scrollTop = container.scrollHeight;
    }
  }

  function setStreaming(value) {
    isStreaming = value;
    if (value) {
      elements.sendBtn.classList.add("streaming");
      elements.sendBtn.disabled = false;
      elements.sendBtn.setAttribute("aria-label", "停止生成");
      elements.sendBtn.title = "停止生成";
    } else {
      elements.sendBtn.classList.remove("streaming");
      elements.sendBtn.setAttribute("aria-label", "发送");
      elements.sendBtn.title = "发送";
      updateSendButton();
    }
    if (!value) {
      abortController = null;
      currentRun = null;
    }
  }

  function updateSendButton() {
    if (isStreaming) {
      elements.sendBtn.disabled = false;
      return;
    }
    const hasText = Boolean(elements.messageInput.value.trim());
    elements.sendBtn.disabled = !hasText || !health.key_configured;
  }

  function resizeTextarea() {
    const textarea = elements.messageInput;
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 180)}px`;
    elements.charCount.textContent = String(textarea.value.length);
  }

  function buildHistory(conversation) {
    return conversation.messages
      .filter(
        (message) =>
          (message.role === "user" || message.role === "assistant") &&
          message.content &&
          !message.error
      )
      .slice(-MAX_HISTORY_MESSAGES)
      .map((message) => ({ role: message.role, content: message.content }));
  }

  function mergeSources(message, incoming) {
    if (!Array.isArray(incoming) || !incoming.length) return;
    if (!Array.isArray(message.sources)) message.sources = [];
    incoming.forEach((source) => {
      if (!source || !source.id) return;
      const index = message.sources.findIndex((item) => item.id === source.id);
      if (index >= 0) {
        message.sources[index] = { ...message.sources[index], ...source };
      } else {
        message.sources.push(source);
      }
    });
  }

  function scheduleAssistantUpdate(run) {
    if (!run || !run.els || !run.message) return;
    if (answerFrame) return;
    answerFrame = requestAnimationFrame(() => {
      answerFrame = null;
      if (!run.els) return;
      updateAssistant(run.message, run.els);
      scrollToBottom();
    });
  }

  function handleAgentEvent(event, run) {
    const { message, els } = run;
    if (!event || !event.type) return;

    if (event.type === "status") {
      message.status = event.text || "";
      updateAssistant(message, els);
      scrollToBottom();
      return;
    }

    if (event.type === "tool_call") {
      if (!Array.isArray(message.trace)) message.trace = [];
      message.trace.push({
        id: event.id,
        name: event.name,
        arguments: event.arguments || {},
        summary: "",
        ok: null,
      });
      updateAssistant(message, els);
      scrollToBottom();
      return;
    }

    if (event.type === "tool_result") {
      const item = [...(message.trace || [])]
        .reverse()
        .find((traceItem) => traceItem.id === event.id && traceItem.ok === null);
      if (item) {
        item.ok = Boolean(event.ok);
        item.summary = event.summary || "";
      }
      mergeSources(message, event.sources);
      updateAssistant(message, els);
      scrollToBottom();
      return;
    }

    if (event.type === "delta") {
      message.content = (message.content || "") + (event.text || "");
      message.status = "";
      scheduleAssistantUpdate(run);
      return;
    }

    if (event.type === "done") {
      message.done = true;
      message.streaming = false;
      message.status = "";
      message.stats = event.stats || message.stats || null;
      if (Array.isArray(event.sources)) {
        message.sources = event.sources;
      } else if (!Array.isArray(message.sources)) {
        message.sources = [];
      }
      if (!message.content && event.answer) {
        message.content = event.answer;
      }
      updateAssistant(message, els);
      scrollToBottom();
      return;
    }

    if (event.type === "error") {
      message.error = event.message || "生成失败，请稍后重试。";
      message.status = "";
      message.done = true;
      message.streaming = false;
      updateAssistant(message, els);
    }
  }

  function parseSseBuffer(buffer, onEvent) {
    const normalized = buffer.replace(/\r\n/g, "\n");
    let separatorIndex;
    let rest = normalized;
    while ((separatorIndex = rest.indexOf("\n\n")) !== -1) {
      const block = rest.slice(0, separatorIndex);
      rest = rest.slice(separatorIndex + 2);
      for (const line of block.split("\n")) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("data:")) continue;
        const data = trimmed.slice(5).trim();
        if (!data) continue;
        try {
          onEvent(JSON.parse(data));
        } catch (error) {
          console.warn("无法解析 SSE 事件", error, data.slice(0, 200));
        }
      }
    }
    return rest;
  }

  async function sendMessage(rawText) {
    const text = String(rawText || "").trim();
    if (isStreaming) return;
    if (!text) return;
    if (!health.key_configured) {
      toast("服务端未配置 API Key，请检查 .env 后重启。");
      return;
    }

    const conversation = currentConversation();
    const history = buildHistory(conversation);
    const userMessage = { role: "user", content: text, ts: Date.now() };
    conversation.messages.push(userMessage);
    conversation.updatedAt = Date.now();
    if (conversation.title === "新对话" || !conversation.title) {
      conversation.title = truncate(text.replace(/\s+/g, " "), 30);
    }

    showWelcome(false);
    appendMessage(userMessage);
    elements.messageInput.value = "";
    resizeTextarea();
    renderChatList();
    persist();

    const message = {
      role: "assistant",
      content: "",
      sources: [],
      trace: [],
      stats: null,
      status: "理解问题，判断是否需要联网检索…",
      ts: Date.now(),
      done: false,
      streaming: true,
      error: null,
    };
    conversation.messages.push(message);
    const root = appendMessage(message);
    const run = { conversation, message, els: root._els };
    currentRun = run;

    setStreaming(true);
    abortController = new AbortController();

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, history }),
        signal: abortController.signal,
      });

      if (!response.ok) {
        let errorMessage = `请求失败（HTTP ${response.status}）`;
        try {
          const data = await response.json();
          if (data && data.error) errorMessage = data.error;
        } catch {
          /* ignore parse error */
        }
        throw new Error(errorMessage);
      }
      if (!response.body) {
        throw new Error("浏览器不支持流式响应。");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        buffer = parseSseBuffer(buffer, (event) => handleAgentEvent(event, run));
        scrollToBottom();
      }
      buffer += decoder.decode();
      parseSseBuffer(buffer + "\n\n", (event) => handleAgentEvent(event, run));

      if (!message.done) {
        message.error = "连接意外中断，回答可能不完整。请重试。";
        message.done = true;
        message.status = "";
        updateAssistant(message, root._els);
      }
    } catch (error) {
      if (error && error.name === "AbortError") {
        if (!message.done) {
          message.done = true;
          message.stopped = true;
          message.status = "";
          message.content = message.content || "";
          updateAssistant(message, root._els);
        }
      } else {
        message.error = error && error.message ? error.message : "请求失败，请稍后重试。";
        message.done = true;
        message.status = "";
        updateAssistant(message, root._els);
      }
    } finally {
      message.streaming = false;
      message.done = true;
      message.status = "";
      conversation.updatedAt = Date.now();
      updateAssistant(message, root._els);
      persist();
      renderChatList();
      setStreaming(false);
      updateSendButton();
      if (elements.messageInput && window.matchMedia("(min-width: 761px)").matches) {
        elements.messageInput.focus();
      }
    }
  }

  function stopStreaming() {
    if (abortController) {
      abortController.abort();
    }
  }

  /* ------------------------------------------------------------
     Health / initialisation
     ------------------------------------------------------------ */

  async function loadHealth() {
    try {
      const response = await fetch("/api/health", { cache: "no-store" });
      const data = await response.json();
      health = data || {};
      if (health.model) {
        elements.modelLabel.textContent = health.model;
      }
      if (health.today) {
        elements.todayChip.textContent = `${health.today} · 实时检索`;
      }
      if (!health.key_configured) {
        elements.messageInput.placeholder = "服务端尚未配置 DEEPSEEK_API_KEY";
        toast("服务端未配置 API Key，请检查 .env 文件。", 5000);
      }
    } catch (error) {
      health = { key_configured: false };
      elements.modelLabel.textContent = "后端未连接";
      toast("无法连接后端服务，请确认 app.py 已启动。", 5000);
    }
    updateSendButton();
  }

  function bindEvents() {
    elements.chatForm.addEventListener("submit", (event) => {
      event.preventDefault();
      if (isStreaming) {
        stopStreaming();
        return;
      }
      const text = elements.messageInput.value.trim();
      if (!text) return;
      sendMessage(text);
    });

    elements.messageInput.addEventListener("input", () => {
      resizeTextarea();
      updateSendButton();
    });

    elements.messageInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (isStreaming) return;
        const text = elements.messageInput.value.trim();
        if (text) sendMessage(text);
      }
    });

    elements.newChatBtn.addEventListener("click", () => {
      if (isStreaming) {
        toast("请先停止当前回答，再新建对话。");
        return;
      }
      const conversation = createConversation();
      activeId = conversation.id;
      renderConversation();
      renderChatList();
      closeSidebar();
      elements.messageInput.focus();
    });

    elements.exampleGrid.addEventListener("click", (event) => {
      const card = event.target.closest(".example-card");
      if (!card) return;
      if (isStreaming) {
        toast("请先停止当前回答。");
        return;
      }
      const prompt = card.dataset.prompt;
      if (prompt) sendMessage(prompt);
    });

    elements.chatList.addEventListener("click", (event) => {
      const deleteButton = event.target.closest("[data-delete-chat]");
      if (deleteButton) {
        event.stopPropagation();
        deleteConversation(deleteButton.dataset.deleteChat);
        return;
      }
      const item = event.target.closest("[data-chat-id]");
      if (item) selectConversation(item.dataset.chatId);
    });

    elements.mobileMenuBtn.addEventListener("click", openSidebar);
    elements.sidebarBackdrop.addEventListener("click", closeSidebar);

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeSidebar();
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        elements.newChatBtn.click();
      }
    });

    window.addEventListener("beforeunload", (event) => {
      if (isStreaming) {
        event.preventDefault();
        event.returnValue = "";
      }
    });
  }

  function init() {
    loadStore();
    if (!activeId || !conversations.some((conversation) => conversation.id === activeId)) {
      const conversation = createConversation();
      activeId = conversation.id;
    }
    renderConversation();
    renderChatList();
    bindEvents();
    resizeTextarea();
    updateSendButton();
    loadHealth();
    if (window.innerWidth > 1020) {
      elements.messageInput.focus();
    }
  }

  init();
})();
