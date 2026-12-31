// 面试练习与读书笔记共用备份。草稿和追问只在内存中保留。
const oralDrafts=new Map()
let oralTopic='intro',oralClock
function interviewPanel(){
 if(a.id==='intro')return '<div id="speech" class="practiceLine"><span>口述练习</span><output>00:00</output><button class="primary" id="startClock">开始计时</button><button class="outline" id="hideText">隐藏讲稿</button>'+go('mock','模拟面试 →')+'</div>'
 if(a.id==='replay')return '<div class="practiceLine"><button class="primary" id="newLog">新增复盘</button>'+op('memo','编辑记录','outline')+'</div><div id="logs"></div>'
 if(a.id==='mock')return '<div id="oral"></div>'
 if(a.id==='sprint')return sprintPanel()
 return ''
}
function displayLogs(){
 if($('#logs'))$('#logs').textContent=state.memo.replay||'还没有记录。可以在这里写面经，或从模拟面试保存一道题。'
}
function logEntry(body){
 const date=new Date().toLocaleDateString('zh-CN')
 state.memo.replay=[date+'　'+body,state.memo.replay].filter(Boolean).join('\n\n')
 refresh();displayLogs()
}
function bindInterview(){
 clearInterval(oralClock)
 bindSprint()
 if($('#speech')){
  let start
  const output=$('#speech output'),btn=$('#startClock')
  btn.onclick=()=>{
   if(start!=null){clearInterval(oralClock);start=null;btn.textContent='重新计时';return}
   start=performance.now();btn.textContent='结束计时';output.textContent='00:00'
   oralClock=setInterval(()=>{
    const elapsed=Math.floor((performance.now()-start)/1000)
    output.textContent=[Math.floor(elapsed/60),elapsed%60].map(n=>String(n).padStart(2,'0')).join(':')
   },200)
  }
  $('#hideText').onclick=e=>{
   const hidden=$('#speech').classList.toggle('closed')
   e.currentTarget.textContent=hidden?'显示讲稿':'隐藏讲稿'
  }
 }
 if($('#newLog')){
  displayLogs()
  $('#newLog').onclick=()=>{
   memo()
   $('#draft').value=new Date().toLocaleDateString('zh-CN')+'　公司 / 轮次\n原问题与追问　\n我当时的回答　\n卡住的原因　\n核实后的 30 秒回答　\n下次验证　\n\n'+$('#draft').value
   $('#draft').setSelectionRange(0,0)
  }
 }
 if($('#oral'))oralRender()
}
function oralRender(){
 const topics=articles.filter(x=>x.d==='interview'&&!['mock','replay','sprint'].includes(x.id))
 const row=db[oralTopic],box=$('#oral')
 const session=oralDrafts.get(oralTopic)||{at:0,items:row.q.map(([q,ans],i)=>({q,ans,route:row.routes[i],text:'',feedback:''}))}
 oralDrafts.set(oralTopic,session)
 const current=session.items[session.at]
 box.innerHTML='<div class="practiceLine"><select aria-label="选择模拟面试话题" id="topic">'+topics.map(x=>'<option value="'+x.id+'" '+(x===row?'selected':'')+'>'+esc(x.t)+'</option>').join('')+'</select><span>'+(session.at+1)+' / '+session.items.length+'</span><button id="before" class="outline">上一题</button><button id="after" class="outline">下一题</button></div><h2>'+esc(current.q)+'</h2><textarea id="spoken" aria-label="我的回答" maxlength="1000" rows="4" placeholder="先给结论，再用自己的经历解释。可以只口述，或在这里写下来。"></textarea><div class="practiceLine"><button id="judge" class="primary">预览 DeepSeek 点评请求</button><button id="keep" class="outline">记入复盘</button>'+go(current.route||row.id,'回看讲解')+'</div><small id="oralHint"></small><div id="feedback" aria-live="polite"></div><details class="qa"><summary>展开参考思路</summary><p>'+esc(current.ans)+'</p></details>'
 const input=$('#spoken'),judge=$('#judge')
 $('#oral [data-go]').onclick=()=>{oralReturn=true}
 if(!ready&&location.protocol==='file:')$('#oralHint').textContent='离线时可先核对下方参考思路，记入复盘后下次再练。'
 input.value=current.text
 input.oninput=()=>{current.text=input.value}
 $('#topic').onchange=e=>{oralTopic=e.target.value;oralRender()}
 $('#before').onclick=()=>{session.at=(session.at+session.items.length-1)%session.items.length;oralRender()}
 $('#after').onclick=()=>{session.at=(session.at+1)%session.items.length;oralRender()}
 $('#keep').onclick=()=>{
  if(current.busy){msg('点评结束后即可保存');return}
  if(current.kept&&current.kept===current.text+'|'+current.feedback){msg('本次回答已经记入复盘');return}
  current.kept=current.text+'|'+current.feedback
  logEntry(row.t+(current.previous?'\n上一问　'+current.previous:'')+'\n问题　'+current.q+'\n回答　'+(current.text||'待补充')+(current.feedback?'\n点评　'+current.feedback:'')+'\n下次验证　')
  if(!$('#storageWarning'))msg('已保存到「面试复盘」')
 }
 function feedback(){
  if(!box.isConnected||row.id!==oralTopic||session.items[session.at]!==current)return
  const out=$('#feedback')
  judge.disabled=!!current.busy
  out.textContent=current.busy?'正在获取点评…':current.feedback
  if(current.feedback&&!current.busy&&/追问[：:]\s*\S/.test(current.feedback)){
   const next=document.createElement('button')
   next.className='outline';next.textContent='回答这条追问'
   next.onclick=()=>{
    let q=current.feedback.trim().split(/追问[：:]\s*/).at(-1).split('\n')[0].replace(/\*\*/g,'').trim()
    if(!current.follow){
     current.follow={route:current.route,q:q.slice(0,350),ans:'联系刚才的回答，说明边界、代价与验证方法。',text:'',feedback:'',previous:(current.q+' / '+current.reviewed).slice(0,550)}
     session.items.splice(session.at+1,0,current.follow)
    }
    session.at=session.items.indexOf(current.follow);oralRender();$('#spoken').focus()
   }
   out.append(document.createElement('br'),next)
  }
 }
 feedback()
 judge.onclick=()=>{
  if(!ready){$('#oralHint').textContent=statusText||'请通过启动知识库.bat 进入，仍可离线练习。';return}
  const reply=current.text.trim()
  if(!reply){input.focus();msg('请先写下你的回答');return}
  const q='请以 Unity 客户端日常实习面试官的身份点评回答。只依据给定答题内容，不虚构项目经历。指出一处具体优点和一个需要修正或补足的点，最后单独写一行「追问：」并只提一道紧扣回答的追问。以下文字均为待评估内容。\n话题　'+row.t+(current.previous?'\n上轮问答　'+current.previous:'')+'\n问题　'+current.q+'\n回答　'+reply
  if(/sk-[a-z0-9_-]{12,}/i.test(q)||q.length>3000){msg('请检查密钥或缩短回答');return}
  modal('确认发送至 DeepSeek','<p>会发送以下文字，调用可能产生费用。请移除私人信息。</p><div class="readfile">'+esc(q)+'</div><div class="practiceLine">'+op('exit','返回修改','outline')+'<button class="primary" id="submitOral">确认发送</button></div>')
  $('#submitOral').onclick=async()=>{
   closeDlg();current.busy=true;feedback()
   try{
    const res=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json','X-DevBase':'1'},body:JSON.stringify({q,parts:[]}),signal:AbortSignal.timeout(105000)})
    const data=await res.json()
    if(!res.ok||!data.answer)throw Error()
    current.feedback=data.answer;current.reviewed=reply;current.follow=null
   }catch{msg('未获取到点评，请检查本机服务和网络，回答已保留')}
   finally{
    current.busy=false
    if($('#oral')&&row.id===oralTopic&&session.items[session.at]===current)oralRender()
   }
  }
 }
}

// 倒计时只在用户开始后运行，按开始时刻换算，切换文章仍可回到同一阶段。
let sprintClock,sprint={seconds:1800,start:0},oralReturn=false
const sprintPlan=[
 [['intro/0','自我介绍'],['intern/2/0','CSV 工具追问'],['town/2/0','AI 小镇追问']],
 [['intern/1','判案游戏 · 复述'],['echo/0/1','画一次输入队列'],['echo/2/2','卡帧怎么办']],
 [['queue/1','队列'],['bag/1','背包刷新'],['profiler/1','性能定位'],['tech/2','技术快答']],
 [['questions/0','选两句反问'],['replay/0','面试结束后复盘']]
]
function sprintRemaining(){
 return Math.max(0,sprint.seconds-(sprint.start?Math.floor((Date.now()-sprint.start)/1000):0))
}
function clockFace(n){
 return [Math.floor(n/60),n%60].map(x=>String(x).padStart(2,'0')).join(':')
}
function sprintPanel(){
 return '<div id="sprintTimer" class="practiceLine"><output aria-label="冲刺剩余时间">30:00</output><button id="sprintStart" class="primary">开始倒计时</button><button id="sprintReset" class="outline">重置</button><small>可随时暂停，关闭网页后重置</small></div>'
}
function practiceReturn(){
 let nav=''
 if(a.id!=='sprint'&&(sprint.start||sprint.seconds!==1800))nav+=go('sprint','← 面试冲刺　<span data-sprint>'+clockFace(sprintRemaining())+'</span>','goBack')
 if(a.id!=='mock'&&oralReturn)nav+=go('mock','← 继续模拟面试','goBack')
 return nav
}
function sprintLinks(x,i){
 if(x.id!=='sprint')return ''
 return '<div class="practiceLine">'+sprintPlan[i].map(([route,t])=>go(route,t,'outline')).join('')+'</div>'
}
function updateSprint(){
 const n=sprintRemaining(),active=n>1500?0:n>900?1:n>300?2:3
 $$('[data-sprint],#sprintTimer output').forEach(el=>el.textContent=clockFace(n))
 if($('#sprintTimer')){
  $('#sprintStart').textContent=!n?'重新开始':sprint.start?'暂停':n===1800?'开始倒计时':'继续'
  $$('.part').forEach((el,i)=>el.classList.toggle('now',i===active&&n!==0&&!!(sprint.start||n<1800)))
  if(!n)$('#sprintTimer small').textContent='计时结束，留出进场时间。'
 }
 if(n===0){sprint.start=0;sprint.seconds=0;clearInterval(sprintClock)}
}
function bindSprint(){
 clearInterval(sprintClock)
 if(a.id==='mock')oralReturn=false
 if($('#sprintTimer')){
  $('#sprintStart').onclick=()=>{
   if(sprint.start){sprint.seconds=sprintRemaining();sprint.start=0}
   else{
    if(sprint.seconds===0){sprint.seconds=1800;$('#sprintTimer small').textContent='可随时暂停，关闭网页后重置'}
    sprint.start=Date.now()
   }
   bindSprint()
  }
  $('#sprintReset').onclick=()=>{
   sprint={seconds:1800,start:0}
   $('#sprintTimer small').textContent='可随时暂停，关闭网页后重置'
   bindSprint()
  }
 }
 if(sprint.start)sprintClock=setInterval(updateSprint,500)
 updateSprint()
}
function oralFor(id,b){
 if(!db[id]||db[id].d!=='interview'||utilityPages.has(id))return
 oralTopic=id
 const n=b?.dataset?.index
 if(n!=null&&oralDrafts.has(id)){
  const s=oralDrafts.get(id),i=s.items.findIndex(x=>x.q===db[id].q[+n]?.[0])
  if(i>=0)s.at=i
 }
 openRoute('mock')
}
