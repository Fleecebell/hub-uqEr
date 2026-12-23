// 复用原书的目录、章节地址和翻页逻辑，只在本机版增加问答面板。
(() => {
  const icon = '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="M4 3h16a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2h-9l-6 4v-4H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Z"/><path d="M7 8h10M7 13h6"/></svg>';
  const host = document.createElement('div');
  document.body.append(host);
  const root = host.attachShadow({mode:'open'});
  root.innerHTML = `
  <style>
  :host{--pine:#095e50;--mint:#e9f5ef;--ink:#193836;--dim:#526e69;color:var(--ink);font:15px/1.65 'Segoe UI','Microsoft YaHei',sans-serif}
  *{box-sizing:border-box}
  button,input,textarea{font:inherit;color:inherit}
  button,a{cursor:pointer;border:none;text-decoration:none;background:none;padding:0}
  button:focus-visible,a:focus-visible,textarea:focus-visible{outline:3px solid #e6ac46;outline-offset:2px}
  button:disabled{opacity:.56;cursor:wait}
  #launch,aside{position:fixed;right:24px;bottom:22px;z-index:50;box-shadow:0 12px 48px #143a3725,0 2px 10px #143a3715}
  #launch{color:white;border-radius:25px;background:var(--pine);padding:12px 19px;font-weight:600}
  #launch svg{margin-right:8px;vertical-align:middle}
  aside{background:#fffefa;border:1px solid #d6e3dc;border-radius:20px;max-height:calc(100dvh - 94px);width:min(420px,calc(100vw - 32px));overflow:auto;overscroll-behavior:contain}
  header,form,.box{padding:17px 22px}
  header{background:var(--pine);color:white;display:flex;align-items:center;gap:11px;position:sticky;top:0;z-index:1}
  #close{font-size:27px;line-height:1;width:32px;color:white}
  header strong{font-size:18px;flex:1;letter-spacing:.06em}
  header small{font-size:12px;color:#d8f5e7}
  form{padding-bottom:0}
  form>div{border:1px solid #b5cec4;border-radius:13px;background:#fff;display:flex;align-items:flex-end;padding:10px}
  form>div:focus-within{border-color:#0a735c;box-shadow:0 0 0 3px #e2f3eb}
  textarea{flex:1;min-width:0;resize:none;border:none;outline:none!important;padding:0 5px;line-height:1.65}
  #send{height:37px;min-width:58px;padding:0 12px;border-radius:10px;background:var(--pine);color:white;font-weight:bold}
  p{margin:0 0 11px}
  .hint,summary,.trace{font-size:13px;color:var(--dim)}
  .example,.source{display:block;color:var(--pine);text-align:left;width:100%;background:var(--mint);border-radius:10px;margin:8px 0;padding:10px 14px}
  .example:hover,.source:hover{background:#d7efe3}
  .example:after,.source:after{content:'↗';float:right;font-weight:600}
  .source b{display:block;font-size:15px;padding-right:15px}
  .source small{font-size:12px;color:#43675d}
  .source:after{margin-top:-24px}
  details{margin-top:14px}
  summary{cursor:pointer}
  .trace{padding-left:20px}
  #answer{white-space:pre-line;overflow-wrap:anywhere;line-height:1.85}
  #reset{float:right;color:var(--pine);font-size:13px}
  @media(max-width:540px){aside,#launch{right:12px;bottom:12px}aside{width:calc(100vw - 24px);max-height:calc(100dvh - 40px)}}
  @media print{:host{display:none}}
  </style>
  <button id="launch" hidden>问手册</button>
  <aside aria-label="手册问答">
   <header><strong>问手册</strong><small>本机 · 原文问答</small><button id="close" aria-label="收起问答">×</button></header>
   <form><div><textarea rows="2" aria-label="手册问题" placeholder="想查哪个知识点？" maxlength="240" required></textarea><button id="send">提问</button></div></form>
   <div class="box" id="examples">
     <p class="hint">试着问一句，找到答案后点出处读原文。</p>
     <button class="example">双塔为什么能提前编码文档？</button>
     <button class="example">模型、工具和 Harness 各负责什么？</button>
     <button class="example">第八周的作业是什么？</button>
   </div>
   <div class="box" id="reply" aria-live="polite" hidden>
     <button id="reset">查看示例</button><p class="hint" id="state"></p>
     <p id="answer"></p><div id="refs"></div>
     <details><summary>查看技能调用过程</summary><ol class="trace"></ol></details>
   </div>
  </aside>`;
  const el = sel => root.querySelector(sel);
  el('header').insertAdjacentHTML('afterbegin',icon);
  el('#launch').insertAdjacentHTML('afterbegin',icon);
  const input = el('textarea'), panel = el('aside');
  function show(open) {
    panel.hidden = !open;
    el('#launch').hidden = open;
    if (open) input.focus({preventScroll:true});
  }
  el('#launch').onclick = () => show(true);
  el('#close').onclick = () => show(false);
  panel.onkeydown = e => {if(e.key==='Escape')show(false)};
  show(!location.hash);
  function reset() {
    el('#examples').hidden = false;
    el('#reply').hidden = true;
    input.value = '';
    input.focus();
  }
  el('#reset').onclick = reset;
  const post = async (api, data) => {
    const resp = await fetch('/api/'+api,{method:'POST', headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const result = await resp.json();
    if (!resp.ok) throw Error(result.error || '请求失败');
    return result;
  };
  // 仅取原书公开的学习内容，不收集个人笔记、历史提问和图片。
  async function ensureIndex() {
    const status = await (await fetch('/api/health')).json();
    if (status.ready) return;
    if (!index) buildIndex();
    const rows = index.filter(([i,j,id]) => id && !/^f\d+$/.test(id)).map(([i,j,id,title,text]) =>
      [i,id==='record' ? 1 : j,id,title,text]);
    await post('index',rows);
  }
  function readSource(src) {
    show(false);
    if (typeof jump === 'function') {
      const [i,j,key] = src.route.split('/');
      jump(+i,+j,key);
    } else location.hash = src.route;
    // 等原书翻页后再核对 DOM，展开折叠题，并滚动到引文所在的段落。
    setTimeout(() => {
      const block = document.getElementById(src.route) || document.getElementById(src.route.split('/')[2]);
      if (!block) return;
      const clean = t => t.replace(/\s/g,'');
      const needle = clean(src.quote);
      const target = [...block.querySelectorAll('p,li,tr,pre,h3')].find(n => {
        const t = clean(n.textContent);
        return t.length >= 9 && (needle.includes(t) || t.includes(needle.slice(0,20)));
      }) || block;
      for(let a=target;a;a=a.parentElement) if (a.tagName==='DETAILS') a.open=true;
      target.scrollIntoView({block:target===block?'start':'center'});
      target.animate([{backgroundColor:'#ffedba'},{backgroundColor:'transparent'}],{duration:3300});
    },120);
  }
  function node(tag, text) {
    const n = document.createElement(tag);
    n.textContent = text;
    return n;
  }
  el('form').onsubmit = async e => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q || el('#send').disabled) return;
    el('#send').disabled = input.disabled = true;
    el('#examples').hidden = el('#reset').hidden = el('details').hidden = true;
    el('#reply').hidden = false;
    el('#state').textContent = '正在查找原文…';
    el('#answer').textContent = '首次提问需要加载本地模型，请稍候。';
    el('#refs').replaceChildren();
    panel.scrollTop = 0;
    try {
      await ensureIndex();
      const result = await post('ask',{question:q});
      el('#state').textContent = {hit:'原文节选 · 点击出处阅读全文',miss:'依据不足',skip:'提示'}[result.state];
      let excerpt = result.answer;
      if (result.state==='hit' && excerpt.length>170 && !/[。？！.!?]$/.test(excerpt)) {
        const end=excerpt.lastIndexOf('。');
        excerpt=(end>=70 ? excerpt.slice(0,end+1) : excerpt)+'…';
      }
      el('#answer').textContent = excerpt;
      for (const src of result.sources) {
        const a = node('a','');
        a.className='source';
        a.href='#'+src.route;
        a.append(node('small',src.label),node('b',src.title));
        a.onclick = ev => {ev.preventDefault();readSource(src)};
        el('#refs').append(a);
      }
      el('.trace').replaceChildren(...result.trace.map(t=>node('li',t)));
      el('details').hidden = false;
    } catch (err) {
      el('#state').textContent = '暂时无法查询';
      el('#answer').textContent = err instanceof TypeError ? '请在 PowerShell 运行下面这行，再刷新页面。\nD:\\Miniconda3\\envs\\py312\\python.exe -B "D:\\AI Program\\hub-uqEr\\林赫洋\\week11\\作业\\实验.py"' : err.message;
    } finally {
      el('#send').disabled = input.disabled = el('#reset').hidden = false;
    }
  };
  input.onkeydown = e => {
    if(e.key==='Enter' && !e.shiftKey && !e.isComposing){e.preventDefault();el('form').requestSubmit()}
  };
  root.querySelectorAll('.example').forEach(btn=>btn.onclick=()=>{
    input.value=btn.textContent;
    el('form').requestSubmit();
  });
})();
