const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)]
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
const names={unity:'Unity',csharp:'C#',cs:'计算机基础',ai:'AI',interview:'面试'}
const paths={search:'M21 21l-5-5 M18 10a8 8 0 1 1-16 0a8 8 0 0 1 16 0',ask:'M9 4Q9 12 2 12Q9 12 9 20Q9 12 16 12Q9 12 9 4ZM18 2v6M15 5h6M19 15v5M16.5 17.5h5',star:'M12 2l3.1 6.3L22 9.4l-5 4.8 1.2 7L12 18l-6.2 3.2 1.2-7-5-4.8 6.9-1.1Z',cards:'M4 5h16v16H4zM7 2h10M8 10h8M8 15h5',settings:'M21 6H11M6 6H3M21 17h-3M13 17H3M11 6a2.5 2.5 0 1 1-5 0a2.5 2.5 0 1 1 5 0M18 17a2.5 2.5 0 1 1-5 0a2.5 2.5 0 1 1 5 0',moon:'M20.7 14.4A9 9 0 0 1 9.6 3.3a9 9 0 1 0 11.1 11.1Z',sun:'M17 12a5 5 0 1 1-10 0a5 5 0 1 1 10 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l1 1m14 14 1 1M4 20l1-1M19 5l1-1',mark:'M3 12l6 6L21 5',pen:'M4 16L17 3l4 4L8 20l-5 1zM14 6l4 4',panel:'M4 4h16v16H4zM9 4v16',back:'M19 12H5M11 6l-6 6 6 6'}
const icon=k=>'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[k]+'"/></svg>'
$$('[data-i]').forEach(x=>x.innerHTML=icon(x.dataset.i))
const articles=DATA.articles, db=Object.fromEntries(articles.map(a=>[a.id,a]))
const stateKey='DevBase-v1', blank=()=>({last:{},marks:{},memo:{},pos:{},study:{},savedQA:{},pin:{},legacy:{done:{},notes:{},pins:{},scale:0},article:'bag',night:false,font:16})
let state=blank(),a,mode,part=0,timer,flash,collapse={},currentKey,flag=false,readerURL,ready=false,statusText='',query='',scope='',questionIndex=[],matches=[],test=[],at=0
const dlg=$('#dlg'),inside=$('#inside'),msg=s=>{clearTimeout(flash);$('#toast').textContent=s;$('#toast').className='show';flash=setTimeout(()=>$('#toast').className='',2400)}
try{state={...state,...JSON.parse(localStorage.getItem(stateKey)||'{}')}}catch{}
function save(){
 try{
  localStorage.setItem(stateKey,JSON.stringify(state))
  $('#storageWarning')?.remove()
 }catch{
  if(!$('#storageWarning')){
   const el=document.createElement('div')
   el.id='storageWarning';el.setAttribute('role','alert')
   el.innerHTML='浏览器未能保存最新改动。请在刷新前备份。<button data-do="backup" class="outline">导出学习记录</button>'
   document.body.append(el)
  }
 }
}
function theme(){document.documentElement.classList.toggle('night',!!state.night);$('#theme').innerHTML=icon(state.night?'sun':'moon');document.documentElement.style.setProperty('--font',state.font+'px')}
theme()
const op=(id,t,cl='')=>'<button class="'+cl+'" data-do="'+esc(id)+'">'+t+'</button>'
const go=(id,t='',cl='')=>'<button class="'+cl+'" data-go="'+esc(id)+'">'+(t||esc(db[id.split('/')[0]]?.t))+'</button>'
function modal(title,txt,full=false){$('#dialogTitle').textContent=title;dlg.className=full?'full':'';inside.innerHTML=txt;inside.scrollTop=0;if(!dlg.open)dlg.showModal()}
function closeDlg(){if(dlg.open)dlg.close()}
dlg.addEventListener('close',()=>{if(!dlg.open){inside.innerHTML='';if(readerURL){URL.revokeObjectURL(readerURL);readerURL=null}}})
dlg.onclick=e=>{if(e.target===dlg)closeDlg()}
function sidebar(){
 $('#tabs').innerHTML=Object.keys(names).map(d=>go(state.last[d]&&db[state.last[d]]?state.last[d]:articles.find(x=>x.d===d).id,names[d],d===a.d?'on':'')).join('')
 $('#shelf').innerHTML=names[a.d]+' 目录'+op('fold','收展全部')
 let tree=$('#tree'),old=tree.scrollTop,all=articles.filter(x=>x.d===a.d)
 tree.innerHTML=[...new Set(all.map(x=>x.g))].map(g=>'<details '+(collapse[g]?'':'open')+'><summary>'+g+'</summary>'+all.filter(x=>x.g===g).map(x=>go(articleRoute(x),esc(x.t)+'<span>'+(state.marks[x.id]?'✓':state.pin[x.id]?'★':'')+'</span>',a===x?'on':'')).join('')+'</details>').join('')
 tree.querySelectorAll('details').forEach(el=>el.ontoggle=()=>{if(el.isConnected)collapse[el.firstChild.textContent]=!el.open})
 tree.scrollTop=old
 const active=tree.querySelector('.on');if(active&&active.offsetHeight){let r=active.getBoundingClientRect(),t=tree.getBoundingClientRect();if(r.bottom>t.bottom||r.top<t.top)tree.scrollTop+=r.top-t.top-tree.clientHeight*.4}
}
function high(s){
 return s.split(/(\/\/.*|"(?:[^"\\]|\\.)*"|\b(?:using|private|public|void|override|static|protected|abstract|return|int|bool|float|class|readonly|new|out|default|ref|if|in|is|as|for|enum|struct|var|event|delegate|sealed|do|try|catch|finally|foreach|while|continue|async|await|yield|else|this|base|true|false|null|throw|interface|break|virtual|string|switch|case|def|from|import|None|or|and|[A-Z][A-Za-z0-9_]*)\b)/g).map((x,i)=>i%2?'<span class="'+(x.startsWith('//')?'cm':x.startsWith('"')?'str':/^[A-Z]/.test(x)?'typ':'kw')+'">'+esc(x)+'</span>':esc(x)).join('')
}
function block([k,t,code,start]){
 if(k==='jump'){
  const [,tab,key]=t.split('/')
  if(key)return go(a.id+'/0/'+key,esc(code),'jump')
  return ''
 }
 if(k==='lab')return '<div class="lab" data-lab="'+t+'"></div>'
 if(k==='table')return '<div class="teachingTable">'+simpleGrid(t)+'</div>'
 if(k==='warn')return '<div class="warn"><b>易错点</b>'+esc(t)+'</div>'
 if(k==='code')return '<div class="code"><div class="sampleTop">'+esc(t)+op('copy','复制代码')+'</div><pre>'+code.split('\n').map((l,i)=>'<code data-n="'+(start+i)+'">'+(high(l)||' ')+'</code>').join('')+'</pre></div>'
 return '<p>'+esc(t)+'</p>'
}
const qa=(q,i)=>'<details class="qa" id="q'+i+'"><summary>'+String(i+1).padStart(2,0)+'　'+esc(q[0])+'</summary><p>'+esc(q[1])+'</p>'+practiceOptions(a,i)+'</details>'
let references={
 unity:['Unity 手册','https://docs.unity3d.com/6000.0/Documentation/Manual/UnityManual.html'],
 csharp:['Microsoft Learn · C# 教程','https://learn.microsoft.com/zh-cn/dotnet/csharp/'],
 cs:['小林 coding · 图解网络','https://xiaolincoding.com/network/'],
 ai:['课程来源 · 本机林赫洋目录',''],
 profiler:['Profiler.BeginSample','https://docs.unity3d.com/6000.0/Documentation/ScriptReference/Profiling.Profiler.BeginSample.html'],
 pool:['Unity · ObjectPool<T>','https://docs.unity3d.com/6000.0/Documentation/ScriptReference/Pool.ObjectPool_1.html'],
 life:['Unity · 事件执行顺序','https://docs.unity3d.com/6000.0/Documentation/Manual/ExecutionOrder.html'],
 batch:['Unity · 合批','https://docs.unity3d.com/6000.0/Documentation/Manual/DrawCallBatching.html'],
 ui:['Unity · 界面优化','https://unity.com/how-to/unity-ui-optimization-tips'],
 gc:['Unity · GC 与内存分配','https://docs.unity3d.com/cn/2022.3/Manual/performance-garbage-collection-best-practices.html'],
 logs:['Unity · 日志级别','https://docs.unity3d.com/6000.0/Documentation/ScriptReference/Logger-filterLogType.html'],
 events:['Microsoft · 订阅和取消订阅','https://learn.microsoft.com/zh-cn/dotnet/csharp/programming-guide/events/how-to-subscribe-to-and-unsubscribe-from-events'],
 types:['Microsoft · 类型系统','https://learn.microsoft.com/zh-cn/dotnet/csharp/fundamentals/types/'],
 os:['小林 coding · 图解操作系统','https://xiaolincoding.com/os/'],
 locks:['小林 coding · 死锁','https://xiaolincoding.com/os/4_process/deadlock.html'],
 http:['小林 coding · HTTP','https://xiaolincoding.com/network/2_http/http_interview.html'],
 net:['小林 coding · 输入网址后发生什么','https://xiaolincoding.com/network/1_base/what_happen_url.html'],
 tcp:['小林 coding · TCP 连接与关闭','https://xiaolincoding.com/network/3_tcp/tcp_interview.html'],
 tcpSpec:['RFC 9293 · TCP','https://www.rfc-editor.org/rfc/rfc9293.html'],
 generic:['Microsoft Learn · 协变 out','https://learn.microsoft.com/zh-cn/dotnet/csharp/language-reference/keywords/out-generic-modifier'],
 contra:['Microsoft Learn · 逆变 in','https://learn.microsoft.com/zh-cn/dotnet/csharp/language-reference/keywords/in-generic-modifier'],
 async:['Microsoft Learn · 异步编程','https://learn.microsoft.com/zh-cn/dotnet/csharp/asynchronous-programming/'],
 a4:['PyTorch · CrossEntropyLoss','https://docs.pytorch.org/docs/2.9/generated/torch.nn.CrossEntropyLoss.html'],
 path:['Red Blob Games · A*','https://www.redblobgames.com/pathfinding/a-star/introduction.html']
}
function sources(){
 if(a.d==='interview')return ''
 let links=[a.id,...({observe:['events'],hide:['ui'],gc:['logs','events'],locks:['os'],tcp:['tcpSpec'],generic:['contra'],protocol:['tcpSpec'],delegateLab:['events'],a7:['a4']}[a.id]||[])]
 if(a.d!=='cs'||['net','tcp','http','sync','protocol'].includes(a.id))links.push(a.d)
 return '<details class="sources"><summary>资料与原笔记'+(a.notes.length?' · '+a.notes.length+' 篇':'')+'</summary><small>正文已重新整理。原笔记保留写作时的说法，可能包含错误。外部参考需要联网。</small>'+a.notes.map(i=>(a.d==='ai'?go(a.id+'/0/note'+i,esc(DATA.note[i][0])):op('note:'+i,esc(DATA.note[i][0])))+'<p style="font-size:14px;margin:0 8px 20px">'+esc(DATA.note[i][2])+'</p>').join('')+links.filter(i=>references[i]).map(i=>{let [name,url]=references[i];return url?'<a href="'+url+'" target="_blank" rel="noopener noreferrer">'+esc(name)+' ↗</a>':'<small>'+name+'</small>'}).join('')+'</details>'
}
function tools(){return '<div class="tools">'+savedButton(a.id)+op('pin',icon('star')+(state.pin[a.id]?'已收藏':'收藏'),state.pin[a.id]?'on':'')+op('memo',icon('pen')+(state.memo[a.id]?'笔记 ✓':'笔记'))+op('mark',icon('mark')+(state.marks[a.id]?'已掌握':'掌握'),state.marks[a.id]?'on':'')+'</div>'}
function refresh(){sidebar();$('.tools').outerHTML=tools();save()}
let highlightTarget
function openRoute(r,needle=''){
 highlightTarget=needle?{route:r,text:needle}:null
 closeDlg();$('#pick').hidden=true
 if(r===(location.hash||'').slice(1))render()
 else location.hash=r
}
function remember(){if(!currentKey||flag)return;state.pos[currentKey]=scrollY;save()}
window.addEventListener('pagehide',remember)
function render(){
 clearTimeout(timer);remember();flag=true
 let [id,m='0',n]=location.hash.slice(1).split('/')
 a=db[id]||db[state.article]||db.bag;mode=utilityPages.has(a.id)?0:([1,2].includes(+m)?+m:0)
 const material=!mode&&materialFor(a,n)
 currentKey=a.id+'/'+mode+(material?'/'+n:'');state.article=a.id;state.last[a.d]=a.id;collapse[a.g]=false;save()
 document.title=a.t+' · DevBase'
 sidebar()
 let arr=articles.filter(x=>x.d===a.d),ix=arr.indexOf(a),course=a.course!=null
 let content=topOfArticle(a)
 if(!mode&&course)content+=courseBar(a,material?.k)
 if(!mode&&a.id==='memory')content+=memoryBar(material)
 let toc=[]
 if(!mode){
  if(a.d==='interview')content+=interviewPanel()
  if(material)content+=materialHTML(a,material)
  content+=a.s.map(([t,blocks],i)=>{
   toc.push(t)
   return studySection(a,t,blocks,i)
  }).join('')
  content+=articleEnding(a)+sources()
 }else content+=mode===1?recallBlock(a):qaPanel(a)
 content+='<div class="next">'+(ix?go(articleRoute(arr[ix-1]),'← '+esc(arr[ix-1].t)):'<span></span>')+(ix+1<arr.length?go(articleRoute(arr[ix+1]),esc(arr[ix+1].t)+' →'):'')+'</div>'
 $('#page').innerHTML=content
 for(const item of $$('#material .lab')){
  const duplicate=$('.part .lab[data-lab="'+item.dataset.lab+'"]')
  if(duplicate)duplicate.replaceWith(Object.assign(document.createElement('button'),{className:'jump',textContent:'回到原页的互动讲解 ↑',onclick:()=>item.scrollIntoView({block:'center'})}))
 }
 bindInterview()
 bindStudy()
 $('#right').innerHTML=(toc.length?'<h4>本页目录</h4><div class="toc">'+(material?op('spot:material','当前'+materialNames[material.k]):'')+toc.map((t,i)=>op('spot:'+i,esc(t))).join('')+'</div><hr>':'')+'<h4>相关知识</h4>'+a.related.map(id=>go(id,esc(db[id].t)+' ↗')).join('')+(a.d==='ai'?'<hr>'+op('read:13/0','AI 项目面试 ↗')+op('read:14/0','AI 复习清单 ↗'):'')+'<hr>'+op('notes','查原笔记 · '+DATA.note.length)+op('settings','使用说明与备份')
 if(material)bindMaterial()
 const el=material?$('#material'):n!=null?$('#'+(mode===2?'q':'s')+Number(n)):null
 if(el&&mode===2)el.open=true
 if(el)el.scrollIntoView({block:'start'});else scrollTo(0,mode?0:state.pos[currentKey]||0)
 if(material)bindScriptOutline(material)
 flag=false;track();if(id&&!db[id])scrollTo(0,0)
 applySearchMatch()
}
function track(){
 part=$('#material')?-1:0;$$('.part').forEach((el,i)=>{if(el.getBoundingClientRect().top<135)part=i})
 $$('.toc button').forEach(b=>b.classList.toggle('on',b.dataset.do==='spot:'+(part<0?'material':part)))
}
window.addEventListener('scroll',()=>{track();clearTimeout(timer);timer=setTimeout(remember,200)},{passive:true})
window.addEventListener('hashchange',()=>{closeDlg();render()})
function reader(route){
 if(!mediaReady){document.addEventListener('DOMContentLoaded',()=>reader(route),{once:true});return}
 const pix=Object.fromEntries(DATA.original_ids.map(id=>[id,originalImage(id)]))
 const base=new URL(location.protocol==='file:'?'../':'./',location.href).href
 const init='<script>window.__progress='+JSON.stringify(state.legacy).replaceAll('<','\\u003c')+';window.__sourceRoot='+JSON.stringify(base).replaceAll('<','\\u003c')+'<\/script>'
 const original=READER.replace('{"__DEVBASE_MEDIA__":true}',()=>JSON.stringify(pix)).replace('<head>',()=>'<head>'+init)
 readerURL=URL.createObjectURL(new Blob([original],{type:'text/html;charset=utf-8'}))
 modal('AI 课程与互动实验','<iframe title="AI 课程与互动实验" id="legacy" src="'+readerURL+'#'+esc(route)+'"></iframe>',true)
}
addEventListener('message',e=>{
 if(!$('#legacy')||e.source!==$('#legacy').contentWindow)return
 if(e.data?.type==='returnDevBase'){closeDlg();return}
 if(!e.data?.progress)return
 const v=e.data.progress,old=state.legacy
 for(const key in old.pins)if(!v.pins[key])delete state.pin['a'+key]
 for(const key in old.done)if(!v.done[key])delete state.marks['a'+key]
 for(const key in old.notes)if(old.notes[key]!==v.notes[key]&&state.memo['a'+key]===old.notes[key])delete state.memo['a'+key]
 state.legacy=v;syncLegacy(v);refresh()
})
function syncLegacy(v){
 for(let i=0;i<=13;i++){
  if(v.done?.[i]&&i<13)state.marks['a'+i]=1
  if(v.notes?.[i]){const id=i===13?'aiagent':'a'+i,t=String(v.notes[i]);if(!state.memo[id]?.includes(t))state.memo[id]=[state.memo[id],t].filter(Boolean).join('\n\n')}
 }
 Object.keys(v.pins||{}).forEach(k=>{if(v.pins[k]&&/^\d+-\d+$/.test(k))state.pin['a'+k]=1})
}
const index=[]
function add(a,title,body,route,kind='go',weight=1,extra=''){
 const lower=(title+' '+extra).toLowerCase(),str=String(body).replace(/\s+/g,' ')
 index.push({a,title,body:str,route,kind,weight,lower,raw:str.toLowerCase()})
}
articles.forEach(x=>{
 x.s.forEach(([t,b],i)=>add(x,t,b.filter(y=>['warn','p','code','table'].includes(y[0])).sort((a,b)=>Number(a[0]==='code')-Number(b[0]==='code')).map(y=>y[0]==='code'?y[1]+' '+y[2]:y[0]==='table'?y[1].flat().join(' '):y[1]).join(' '),x.id+'/0/'+i,'go',1.15,x.t+' '+x.alias))
 x.q.forEach(([q,ans],i)=>{add(x,q,ans,x.id+'/2/'+i,'go',.95,x.t);questionIndex.push({a:x,i,q,ans,key:x.id+'-'+i})})
 x.notes.forEach(i=>{add(x,DATA.note[i][0],DATA.note[i][1],i,'note',.48);add(x,'笔记校读 · '+DATA.note[i][0].split('/').pop().slice(0,-3),DATA.note[i][2],i,'tip',.85)})
})
DATA.toc.forEach(([id,route,t,v])=>{
 const f=/\/f(\d+)$/.exec(route),article=db[id]
 if(f){const file=readSection('lessons')[article.course].scripts[+f[1]];v+=' '+file.desc+' '+file.code}
 add(article,t,v,route,'read',.77)
})
for(const x of articles.filter(x=>x.course!=null)){
 const lesson=readSection('lessons')[x.course]
 lesson.trace.forEach(([f,lo,hi,t,tip],i)=>add(x,'脚本导读 · '+t,tip+' '+lesson.scripts[f].code.split('\n').slice(lo-1,hi).join(' '),x.course+'/2/trace'+i,'read',1))
}
DATA.assets.forEach(([name,v],i)=>add(db.memory,name,/\.json$|compare_live_runs|real_live_digest/.test(name)?'第 11 周 · 日报运行样例':v,i,'file',.66))
const alias=[[/回收|垃圾|gc\b/i,'GC'],[/状态机|\bfsm\b|fms/i,'有限状态机 FSM'],[/日志|打印|debug[. ]?log/i,'关闭日志 Debug.Log logEnabled'],[/背包|拾取|捡到|堆叠|苹果|物品栏|inventory/i,'背包 拾取'],[/订阅|广播|观察者|通知/,'观察者 事件'],[/深度优先|广度优先|bfs|dfs|寻路|a星|a\*/i,'A* BFS DFS'],[/instantiate|destroy|频繁.*(创建|销毁)|子弹|复用|对象池/i,'对象池 子弹'],[/合批|批次|draw ?call/i,'合批 Draw Call'],[/卡顿|帧耗|耗时/,'Profiler'],[/锁住|死锁/,'死锁'],[/三次握手|四次挥手/,'TCP 握手'],[/协程|等待对象/,'协程 WaitForSeconds'],[/装箱|拆箱/,'装箱 拆箱'],[/重叠|动静分离/,'Canvas'],[/向量检索|检索增强|rag\b/i,'RAG'],[/双塔/,'双塔 文本匹配'],[/cross.entropy|交叉熵/i,'交叉熵']]
function terms(q){
 let clean=q.toLowerCase().replace(/查找|查一下|解释一下|什么时候|应该|怎么用|哪些|的问题|的方法|unity\s*中|我想|帮我|如何|的|是|什么|怎么|为什么|一个|哪里|找到|知识库|相关|之前|有个|可以|一下|这个|那个|讲过|东西|请问|文章|实现|有没有|告诉我|不能|怎样|游戏中|unity中|用来/g,' ')
 let ts=clean.match(/[a-z0-9][\w.#*+]*|[\u3400-\u9fff]+/g)||[]
 let all=ts.flatMap(t=>t.length>2&&/[\u3400-\u9fff]/.test(t)?[t,...Array.from({length:t.length-1},(_,i)=>t.slice(i,i+2))]:[t])
 return [...new Set([...all,...alias.flatMap(([r,v])=>r.test(q)?v.toLowerCase().split(' '):[])])].filter(t=>t.length>1||q.trim().length===1).slice(0,30)
}
function lookup(q,d='',onlyEvidence=false,network=onlyEvidence){
 const ts=terms(q),f=q.toLowerCase().trim()
 if(!f)return []
 const address=(!d||d==='ai')&&courseAddress(f)
 if(address){
  const ref=index.find(x=>destination(x)===address)
  return ref?[{...ref,needle:'',score:150,excerpt:ref.body.slice(0,410)}]:[]
 }
 const hits=[],hint=searchHint(q,d),symbol=f.replace(/[^a-z0-9_]+/g,'').replaceAll('_','')
 for(let x of index){
  if(d&&d!==x.a.d||onlyEvidence&&x.kind==='note'||network&&x.a.d==='interview'&&a.d!=='interview')continue
  let score=0,at=-1,best=0,needle=''
  for(let t of ts){
   let boost=t.length>2?2:1,j=x.raw.indexOf(t)
   if(x.lower.includes(t))score+=3*boost
   if(x.title.toLowerCase().includes(t))score+=4*boost
   if(j>=0){score+=2*boost;if(t.length>best){at=j;best=t.length;needle=t}}
  }
  if(x.title.toLowerCase().includes(f)){score+=24;at=0}
  if(x.raw.includes(f)){
   score+=11;at=x.raw.indexOf(f);needle=f
   if(x.kind==='go'&&x.route.includes('/0/')&&/^[a-z][a-z0-9_]{5,}$/.test(f))score+=18
  }
  if(x.a.t.toLowerCase().includes(f))score+=9
  if(hint&&x.route===hint[1])score+=102
  if(symbol.length>=6&&x.kind!=='go'&&x.title.toLowerCase().replace(/[^a-z0-9]+/g,'').includes(symbol))score+=42
  if(!score)continue
  if(x.a.d==='interview'&&!d&&!/面试|简历|复盘|介绍|实习|求职|分身|艾可|谜语森林|无限黄昏|判案|追问|HR|game ?jam|slower/i.test(q))score*=.48
  if(x.kind==='go'&&x.route===x.a.id+'/0/0'&&(f===x.a.t.toLowerCase()||x.a.alias.toLowerCase().split(' ').includes(f)||x.a.t.toLowerCase().startsWith(f)))score+=25
  if(x.kind==='go'&&x.route==='bag/0/2'&&/满|不够|丢失|溢出|装不下|交换/.test(q)&&/背包|格子|物品/.test(q))score+=33
  if(x.route==='bag/0/3'&&/背包/.test(q)&&/刷新|同步|监听|订阅/.test(q))score+=32
  if(x.route==='batch/0/1'&&/合批/.test(q)&&!/ui/i.test(q))score+=21
  if(x.route==='sync/0/1'&&/客户端预测|角色预测/.test(q))score+=24
  if(x.route==='pool/0/0'&&/instantiate|destroy|对象池|频繁.*(创建|销毁)/i.test(q))score+=34
  if(x.route==='profiler/0/2'&&/卡顿|掉帧|越来越卡/.test(q))score+=23
  if(x.route==='gc/0/2'&&/关|禁用|取消|屏蔽/.test(q)&&/log|日志|打印/i.test(q))score+=24
  if(x.route==='ui/0/0'&&/ui/i.test(q)&&/重叠|合批|同批/.test(q))score+=22
  if(x.route==='events/0/2'&&/闭包|捕获/.test(q))score+=19
  if(x.route==='bag/0/2'&&/满|交换/.test(q))at=Math.max(0,x.raw.indexOf(/交换/.test(q)?'move 先校验':'先看已有'))
  if(x.route==='gc/0/2'&&/log|日志|打印/i.test(q))at=0
  let p=Math.max(0,at-52)
  hits.push({...x,needle,score:score*x.weight,excerpt:(p?'…':'')+x.body.slice(p,p+410)})
 }
 hits.sort((a,b)=>b.score-a.score)
 return hits
}
function result(x,num=-1){
 const url=destination(x)
 let action=url?'data-go="'+esc(url)+'"':'data-do="'+x.kind+':'+x.route+'"'
 return '<button class="result" '+action+(x.needle?' data-needle="'+esc(x.needle.slice(0,180))+'"':'')+'><small>'+(num>=0?'['+(num+1)+'] ':'')+names[x.a.d]+' / '+esc(x.a.t)+' · '+({read:'原课',file:'课程资料',go:'正文',note:'原笔记',tip:'笔记校读'}[x.kind])+'</small><b>'+esc(x.title)+'</b><span>'+esc(x.excerpt.slice(0,106))+'</span></button>'
}
function options(d=''){return '<option value="">全部领域</option>'+Object.entries(names).map(([k,v])=>'<option value="'+k+'" '+(d===k?'selected':'')+'>'+v+'</option>').join('')}
function search(){
 modal('搜索知识库','<div class="line"><input id="query" placeholder="输入关键词、函数名或问题"><select id="scope">'+options(scope)+'</select></div><div id="hits"></div>')
 const input=$('#query')
 const update=()=>{
  query=input.value;scope=$('#scope').value
  matches=lookup(query,scope)
  $('#hits').innerHTML=query.trim()?'<p class="muted">'+matches.length+' 个匹配 · 优先显示前 36 条</p>'+matches.slice(0,36).map(result).join('')+op('askQuery','用这个问题问知识库 →','jump'):'<p>试试这些关键词</p>'+['MVC 背包','对象池','关闭日志','FSM','A*','三次握手','交叉熵','第 04 课 34 页','记忆与技能'].map(x=>op('hint:'+x,x)).join('')
 }
 input.value=query;update();input.oninput=update;$('#scope').onchange=update;input.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing)$('#hits .result')?.click()};input.focus();input.select()
}
function files(isNote,answers=false){
 const list=isNote?DATA.note:DATA.assets
 modal(isNote?'原笔记 · '+list.length+' 篇':answers?'第 11 周 · 答案资料（'+Object.keys(DATA.answer11.ids).length+'）':'week11 课件与脚本','<input id="filter" placeholder="按文件名、关键词筛选"><div id="fileList"></div>')
 const filter=$('#filter')
 filter.oninput=()=>$('#fileList').innerHTML=answers?answerDirectory(filter.value):list.map(([p,x],i)=>(p+' '+x).toLowerCase().includes(filter.value.toLowerCase())?op((isNote?'note:':'file:')+i,esc(p),'result'):'').join('')
 filter.oninput();filter.focus()
}
function source(i,isNote){
 const [p,v]=(isNote?DATA.note:DATA.assets)[i]
 let article=isNote?articles.find(x=>x.notes.includes(+i)):db.memory
 let s='<div class="line">'+op(isNote?'notes':'assets','← 资料目录')+go(article.id,'读整理版 · '+esc(article.t)+' →','outline')+'</div>'
 modal(p,s+sourceBody(i,isNote))
}
function sourceBody(i,isNote){
 const [p,v]=(isNote?DATA.note:DATA.assets)[i]
 let s=''
 if(!isNote&&p.startsWith('作业答案/')&&p.endsWith('.json'))s+=answerPreview(i,v)
 if(isNote)s+='<div class="summary"><b>校读与补充</b>'+esc(DATA.note[i][2])+'</div><h3>原笔记</h3><small>以下保留原始写法，可能包含错误。</small>'
 s+=!isNote&&p.endsWith('.md')?readMarkdown(v):/\.(py|cs)$/.test(p)?block(['code',p.split('/').pop(),v,1]):'<pre class="readfile">'+esc(v)+'</pre>'
 for(let [name,data] of Object.entries(DATA.pics))if(v.includes(name))s+='<img src="data:image/png;base64,'+data+'" alt="原笔记配图">'
 return s
}
function memo(){
 modal(a.t+' · 个人笔记','<textarea id="draft" rows="12" placeholder="写下容易混淆的点、项目证据或自己的回答"></textarea><div class="line"><small>仅保存在当前浏览器，不参与 AI 检索。</small>'+op('savememo','保存笔记','primary')+'</div>')
 $('#draft').value=state.memo[a.id]||'';$('#draft').focus()
}
function favorites(){
 const list=articles.filter(x=>savedCount(x.id)||state.pin[x.id+'-r']||state.pin[x.id]||state.memo[x.id]||x.q.some((_,i)=>state.pin[x.id+'-'+i]))
 modal('我的收藏、笔记与待练',list.map(x=>go(x.id,'<small>'+names[x.d]+'　'+(state.pin[x.id]?'★ ':'')+(x.q.filter((_,i)=>state.pin[x.id+'-'+i]).length+(state.pin[x.id+'-r']?1:0))+' 道待练</small><b>'+esc(x.t)+'</b><span>'+esc((state.memo[x.id]||'').slice(0,150))+'</span>','result')+savedButton(x.id)).join('')||'<p>点击文章标题上方的「收藏」或「笔记」即可保存在这里。</p>')
}
function previousCourseProgress(){
 if(location.protocol!=='file:'||state.courseImported)return
 try{
  const old=JSON.parse(localStorage.getItem('courseReader-v1-7fe118'))
  if(!old||!['notes','pins','done'].every(k=>old[k]&&typeof old[k]==='object'&&!Array.isArray(old[k])))return
  if(['notes','pins','done'].some(k=>Object.values(old[k]).some(Boolean)))return {notes:old.notes,pins:old.pins,done:old.done}
 }catch{}
}
function settings(){
 const oldCourse=previousCourseProgress()
 const help=(title,body,links='')=>'<details class="helpRow"><summary>'+title+'</summary><p>'+body+'</p>'+(links?'<div class="practiceLine">'+links+'</div>':'')+'</details>'
 modal('使用说明与设置',
  '<div class="line"><b>正文字号</b><select id="size" aria-label="正文字号">'+[15,16,17,18,19,20].map(i=>'<option '+(state.font===i?'selected':'')+'>'+i+'</option>').join('')+'</select></div>'+
  '<h3>学习记录</h3><p>收藏、个人笔记、题目自评、已保存的问答和面试复盘存在当前浏览器。离线文件和本机服务分别保存。换入口、移动文件或清理浏览器前请先导出。</p>'+
  '<div class="practiceLine">'+op('backup','导出学习记录','primary')+op('import','导入 JSON','outline')+op('notes','原笔记目录')+'</div>'+
  (oldCourse?'<p>当前浏览器找到旧 AI 手册的学习记录。合并会保留已有笔记，旧记录不会被删除。</p><button id="mergeCourse" class="outline">合并旧手册学习记录</button>':'')+
  '<div class="line"><h3>怎么用</h3>'+op('manual','完整使用手册 →','outline')+'</div><p>按 Ctrl + K 搜知识点、代码或课件，按 Enter 进入首条。选中文字可以直接提问。</p>'+
  help('第一次学 · 跟着一次实际操作读代码','在 MVC 背包里点「拾取苹果」，看哪些格子变了，再点「定位代码」。可以按步骤读高亮行，也可以展开全部。切到「快速复习」后，先自己说一遍，再对照要点。',go('bag/0/0','试试 MVC 背包 →','outline'))+
  help('日常复习 · 练一组或只看提纲','左下角「复习题库」默认练当前领域，优先出到期、待练和没答过的题，每组最多 8 题。展开后自评，按自己能否解释选择。点「回看」可查原文再返回本题。「看提纲」不会改动自评。',op('exam','打开复习题库','outline'))+
  help('面试前 · 脱稿、追问和复盘','在「面试」里隐藏讲稿并计时，或选一个项目练习追问。模拟回答和复述草稿在刷新后清空。要长期留存可点「记入复盘」或「保存笔记」。',go('intro','自我介绍','outline')+go('mock','模拟面试','outline')+go('sprint','面试前 30 分钟','outline'))+
  help('AI 课程 · 查课件、作业和脚本','搜索命中后在正文查看资料。点原图放大，展开文字可复制和提问，点「返回讲解」回到课程。第 00–12 课还能手动打开「课程与互动实验」。第 13 课的原资料在「全部资料」。',go('a4/0/slide33','看一页课件','outline'))+
  help('问知识库 · 发送范围和保存方式',esc(statusText||'本地检索可用')+'。本地查找不联网。需要 DeepSeek 时从「启动知识库.bat」进入，换密钥在启动窗口输入 S。联网问答按次预览，确认后发送，可能收费。「接着问」会附带上一问答节选。点「留在原文旁」后，到文章顶部「我的问答」或左下角「我的收藏」找回。清空聊天不会删除已保存的问答。',op('ask','打开问知识库','outline'))+
  help('备份与恢复 · 切换入口前先导出','导入 JSON 会合并学习记录，也支持旧 AI 手册记录。相同题目保留时间较新的自评，文字笔记合并后请检查有无重复。浏览器存储空间有限，建议定期导出。备份可能含个人资料，请仅保存在自己的设备上。')+
  '<small class="counts">'+articles.length+' 个条目　·　'+cards().length+' 张复习卡　·　'+DATA.previews.length+' 页课件预览</small>')
 $('#size').onchange=e=>{state.font=+e.target.value;save();theme()}
 if(oldCourse)$('#mergeCourse').onclick=()=>{
  merge(oldCourse)
  state.courseImported=true;save()
  if(!$('#storageWarning'))msg('已合并旧手册的笔记、进度和待练题')
 }
}
function merge(data){
 if(!data||typeof data!=='object'||Array.isArray(data)||!(data.done&&data.notes&&data.pins||data.memo&&data.pin&&data.marks))throw Error()
 let incoming=data.legacy||data,old=state.legacy
 function combine(target,other){
  for(let [k,v] of Object.entries(other||{}))if(/^[a-zA-Z0-9-]+$/.test(k)&&typeof v==='string'&&v&&!target[k]?.includes(v))target[k]=[target[k],v].filter(Boolean).join('\n\n')
 }
 if(incoming.notes){combine(old.notes,incoming.notes);for(let k of ['done','pins'])for(let [id,v] of Object.entries(incoming[k]||{}))if(/^\d+(-\d+)?$/.test(id)&&v)old[k][id]=1}
 if(!data.legacy){
  const notes={}
  combine(notes,incoming.notes)
  syncLegacy({done:old.done,pins:old.pins,notes})
 }
 combine(state.memo,data.memo)
 restoreStudy(data)
 restoreAnswers(data)
 for(let k of ['pin','marks'])for(let [id,v] of Object.entries(data[k]||{}))if(/^[a-zA-Z0-9-]+$/.test(id)&&v)state[k][id]=1
 for(let [id,v] of Object.entries(data.pos||{}))if(/^[a-zA-Z0-9]+\/[012](?:\/[a-z]+\d+)?$/.test(id)&&Number.isFinite(v))state.pos[id]=v
 refresh();closeDlg();render()
}
$('#import').onchange=async e=>{try{merge(JSON.parse(await e.target.files[0].text()));msg('已合并记录，请核对笔记和待练题')}catch{msg('无法读取，请检查是否为手册记录 JSON')}e.target.value=''}
function backup(){
 remember();let u=URL.createObjectURL(new Blob([JSON.stringify(state,null,2)],{type:'application/json'}))
 let el=document.createElement('a');el.download='DevBase-学习记录.json';el.href=u;el.click();setTimeout(()=>URL.revokeObjectURL(u),2000)
}
const box=$('#assistant'),chat=$('#chat'),engine=$('#engine'),input=$('#prompt')
let selected='',pending=null,waiting=false
function policy(){
 const local=engine.value==='local';$('#context').parentElement.hidden=engine.value!=='rag'
 $('#send').textContent=local?'查找':'预览并发送'
 $('#privacy').textContent=local?'完全离线 · 不发送任何资料':statusText
}
engine.onchange=policy
function showAsk(text=''){
 closeDlg();box.hidden=false;document.body.classList.add('asking')
 if(!chat.children.length)chat.innerHTML='<h3>想查什么？</h3><p class="muted">先找本机原文，也可以选择 DeepSeek。选择“接着问”可带上那条回答。联网前可核对发送内容。</p>'+['背包满了怎么办','怎样关闭 Debug.Log','FSM 怎么切换状态','比较 BFS 和 A*'].map(x=>op('quick:'+x,x+' ↗','jump')).join('')
 if(text)input.value=text
 policy();input.focus()
}
async function service(){
 if(location.protocol!=='http:'){statusText='当前是离线版。联网问答请通过启动知识库.bat 进入';return}
 try{
  let r=await fetch('/status',{cache:'no-store'}),cfg=await r.json()
  ready=!!cfg.ready;statusText=ready?'已接入本机服务 · '+cfg.model+' · 按使用量计费':'本地服务未配置新密钥，请查看设置'
 }catch{statusText='本地服务不可用，仍可查找原文'}
 policy()
}
$('#askform').onsubmit=e=>{e.preventDefault();prepareDraft()}
input.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('#askform').requestSubmit()}}
function toggle(target,k){if(target[k])delete target[k];else target[k]=1
 if(target===state.pin&&/^a\d+-\d+$/.test(k)){if(target[k])state.legacy.pins[k.slice(1)]=1;else delete state.legacy.pins[k.slice(1)]}
 save()}
const commands={
 search,manual:showManual,oralFor,replayStep,exam:()=>exam(),due:()=>exam('due'),resumeDeck:()=>exam('',true),newset:()=>exam(),
 allcards(){const p=$('#pool');p.value='all';p.onchange()},settings,backup,notes:()=>files(true),assets:()=>files(false),answers:()=>files(false,true),memo,stars:favorites,exit:closeDlg,
 import:()=>$('#import').click(),theme(){state.night=!state.night;save();theme()},
 pin(){toggle(state.pin,a.id);refresh()},mark(){toggle(state.marks,a.id);if(a.course!=null){if(state.marks[a.id])state.legacy.done[a.course]=1;else delete state.legacy.done[a.course]}refresh()},
 fold(){let c=$$('#tree details').some(el=>el.open);$$('#tree details').forEach(el=>el.open=!c)},
 savememo(){state.memo[a.id]=$('#draft').value.trim();if(!state.memo[a.id])delete state.memo[a.id];if(a.course!=null){if(state.memo[a.id])state.legacy.notes[a.course]=state.memo[a.id];else delete state.legacy.notes[a.course]}refresh();displayLogs();closeDlg();if(!$('#storageWarning'))msg('已保存')},
 ask:()=>showAsk(),askclose(){box.hidden=true;document.body.classList.remove('asking')},
 erase:clearChat,sendnow:sendNow,detach:()=>linkAttachment(null),askQuery(){linkAttachment(null);showAsk(query)},
 pick:askSelection,intent:selectIntent,followQuote(){followTurn(selectionTurn,selected)},
 continueAsk:id=>followTurn(id),saveAnswer:keepTurn,parentTurn:id=>tutorJump(id),savedParent:id=>tutorJump(id,true),saved:savedDialog,removeAnswer,retryAsk:retryTurn,
 hint(x){$('#query').value=x;$('#query').oninput()},quick(x){linkAttachment(null);input.value=x;$('#askform').requestSubmit()},
 read:reader,viewSlide,note:i=>source(i,true),tip:i=>source(i,true),file:i=>openRoute('memory/0/file'+i),
 zoom:id=>modal('课件配图','<img class="zoomed" src="'+esc(originalImage(id))+'" alt="课件配图">',true),
 spot:i=>$(i==='material'?'#material':'#s'+i).scrollIntoView(),
 weak(i,b){toggle(state.pin,a.id+'-'+i);b.textContent=state.pin[a.id+'-'+i]?'已加入 · 移出待练':'加入待练'},
 prev(){if(test.length&&at>0){at--;showCard()}}, 
 next(){if(test.length){at++;showCard()}},
 shuffle:shuffleDeck,scan:scanDeck,returnCard:showCard,flag:examFlag,
 async copy(_,b){const pre=b.closest('.code').querySelector('pre'),txt=[...pre.children].map(l=>l.textContent).join('\n');try{await navigator.clipboard.writeText(txt);b.textContent='已复制';setTimeout(()=>b.textContent='复制代码',1600)}catch{let r=document.createRange();r.selectNodeContents(pre);getSelection().removeAllRanges();getSelection().addRange(r);b.textContent='已选中，按 Ctrl+C'}}
}
document.addEventListener('click',e=>{
 const b=e.target.closest('[data-go],[data-do]')
 if(!b)return
 if(b.dataset.go){openRoute(b.dataset.go,b.dataset.needle);return}
 let [cmd,k]=b.dataset.do.split(':');commands[cmd]?.(k,b)
})
document.addEventListener('mouseup',watchSelection)
addEventListener('keydown',e=>{
 if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();search()}
 if(a.id==='fsm'&&!mode&&!dlg.open&&!e.repeat&&!e.altKey&&!e.ctrlKey&&!e.metaKey&&!e.target.closest('select,textarea,input,button,[contenteditable]')){
  const k=({ArrowRight:'move',KeyA:'hit',KeyD:'dead',KeyT:'tick',KeyR:'reset'})[e.code]
  if(k){e.preventDefault();$('.lab [data-act="'+k+'"]')?.click()}
 }
 if(e.key==='Escape'&&!dlg.open){commands.askclose();$('#pick').hidden=true}
})
addEventListener('scroll',()=>$('#pick').hidden=true)
history.scrollRestoration='manual'
let mediaReady=document.readyState!=='loading'
if(!mediaReady)document.addEventListener('DOMContentLoaded',()=>{
 mediaReady=true
 if($('#material'))bindMaterial()
},{once:true})
render();service()
