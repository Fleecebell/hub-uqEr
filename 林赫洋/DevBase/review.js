// 手动待练和自评进度分开。时间按本地日历计算，只有主动选择自评才会变化。
const utilityPages=new Set(['sprint','mock','replay'])
const recallScratch=new Map()
function dayNo(when=new Date()){
 return Date.UTC(when.getFullYear(),when.getMonth(),when.getDate())/86400000
}
function reviewItems(){
 return questionIndex.filter(x=>!utilityPages.has(x.a.id))
}
function dueCount(){
 return cards().filter(x=>state.study[x.key]?.due<=dayNo()).length
}
function restoreStudy(data){
 for(const [id,r] of Object.entries(data.study||{})){
  if(!/^[a-zA-Z0-9]+-(?:r|\d+)$/.test(id)||!r||![r.due,r.gap,r.last].every(Number.isSafeInteger)||r.gap<0||r.gap>60||!['retry','later','know'].includes(r.grade))continue
  if((state.study[id]?.last||0)<=r.last)state.study[id]={due:r.due,gap:r.gap,last:r.last,grade:r.grade}
 }
}
function gradeText(k){
 const progress=state.study[k]
 if(!progress)return ''
 const days=progress.due-dayNo()
 return ({retry:'还需练习',later:'答得不全',know:'已能复述'}[progress.grade]||'')+' · '+(days<=0?'今天再看':days===1?'明天再看':days+' 天后再看')
}
function recordGrade(key,grade){
 const last=state.study[key],prev=last?.gap||0
 const gap=grade==='retry'?0:grade==='later'?1:last?.grade==='know'&&last.due>dayNo()?last.due-dayNo():Math.min(30,Math.max(3,prev*2))
 state.study[key]={due:dayNo()+gap,gap,last:Date.now(),grade}
 save();reviewBadge()
}
function reviewBadge(){
 const b=$('footer [data-do=exam]')
 if(!b)return
 const count=dueCount()
 b.innerHTML=icon('cards')+'复习题库'+(count?'<span data-do="due" title="点击查看所有领域到期的题">'+count+' 到期</span>':'')
 b.title='练习当前领域'+(count?'，点击到期数字可跨领域复习':'')
}
const ratings=(isPage=false)=>'<div class="rateLine" aria-label="本次自评">'+['还没懂','有遗漏','能讲清'].map((t,i)=>'<button data-grade="'+['retry','later','know'][i]+'" class="'+(i===2?'primary':'outline')+'">'+t+'</button>').join('')+(isPage?'':op('next','跳过'))+'</div>'
function recallBlock(article){
 const r=article.recall,k=article.id+'-r',interview=article.d==='interview'
 return '<section class="recall" id="recall"><div class="line"><b class="kicker">'+(interview?'脱稿练习':'先想一遍')+'</b><small id="lastRating">'+gradeText(k)+'</small></div><h2>'+esc(r.prompt)+'</h2>'+
 '<textarea rows="3" id="retell" maxlength="1200" aria-label="写下我的理解" placeholder="可以直接口述，也可以写几句再对照。草稿仅本次打开有效。">'+esc(recallScratch.get(k)||'')+'</textarea>'+
 '<div class="practiceLine"><button class="primary" id="reveal">对照要点</button><button id="feedbackAsk" class="outline">请 DeepSeek 帮我核对</button></div>'+
 '<div id="check" hidden><h3>我讲到了哪些？</h3><div class="checklist">'+r.checks.map(t=>'<label><input type="checkbox"><span>'+esc(t)+'</span></label>').join('')+'</div>'+
 '<details class="recallNext"><summary><b>'+(interview?'接着问':'换个条件')+'</b>'+esc(r.variant)+'</summary><p>'+esc(r.answer)+'</p></details>'+
 '<div class="line"><small>按这次的回答自评</small>'+go(article.id+'/0/'+r.section,'回看「'+esc(article.s[r.section][0])+'」 ↗')+'</div>'+ratings(true)+
 '<div class="graded" role="status"></div></div></section>'
}
function bindRecall(){
 const note=$('#retell'),k=a.id+'-r'
 if(!note)return
 note.oninput=()=>recallScratch.set(k,note.value)
 $('#reveal').onclick=e=>{
  const panel=$('#check')
  panel.hidden=!panel.hidden;e.currentTarget.textContent=panel.hidden?'对照要点':'收起要点'
  if(!panel.hidden&&panel.getBoundingClientRect().top>innerHeight-180)panel.scrollIntoView({block:'start'})
 }
 $('#feedbackAsk').onclick=()=>{
  if(!note.value.trim()){note.focus();msg('先写下自己的理解，才能逐句核对');return}
  checkRetell(a,note.value.trim())
 }
 for(const b of $$('#check [data-grade]'))b.onclick=()=>{
  recordGrade(k,b.dataset.grade)
  $('#lastRating').textContent=gradeText(k)
  $$('#check [data-grade]').forEach(x=>x.setAttribute('aria-pressed',String(b===x)))
  $('.graded').innerHTML='<span>已记录 · '+gradeText(k)+'</span>'+op('exam','练一组题','outline')+go(a.id+'/2','继续练本节题目 →')
 }
}
function cards(){
 const topicCards=articles.filter(x=>!utilityPages.has(x.id)).map(a=>({a,key:a.id+'-r',q:a.recall.prompt,ans:a.recall.checks.join('\n'),isRecall:true}))
 return [...reviewItems(),...topicCards]
}
function filterCards(d,scope){
 const list=cards().filter(x=>!d||x.a.d===d)
 const byDue=(x,y)=>(state.study[x.key]?.due??Infinity)-(state.study[y.key]?.due??Infinity)
 if(scope==='due')return list.filter(x=>state.study[x.key]?.due<=dayNo()).sort(byDue)
 if(scope==='weak')return list.filter(x=>state.pin[x.key])
 if(scope==='fav')return list.filter(x=>state.pin[x.a.id])
 if(scope==='unread')return list.filter(x=>!state.marks[x.a.id])
 if(scope==='fresh')return list.filter(x=>!state.study[x.key])
 if(scope==='recall')return list.filter(x=>x.isRecall)
 if(scope==='today'){
  const due=filterCards(d,'due'),weak=filterCards(d,'weak').filter(x=>!state.study[x.key]||state.study[x.key].due<=dayNo())
  const fresh=list.filter(x=>!state.study[x.key]&&!state.marks[x.a.id])
  const start=fresh.findIndex(x=>x.a.id===a.id)
  if(start>0)fresh.push(...fresh.splice(0,start))
  const uniq=[],seen=new Set(),topics=new Set()
  for(const item of [...due,...weak,...fresh.filter(x=>!topics.has(x.a.id)&&topics.add(x.a.id)),...fresh]){
   if(!seen.has(item.key)){seen.add(item.key);uniq.push(item)}
   if(uniq.length===8)break
  }
  return uniq
 }
 return list
}
let deckScore={},resumeDeck
const deckModes={today:'练一组 · 最多 8 题',due:'到期复习',weak:'仅待练',recall:'整篇复述',fav:'收藏文章',fresh:'还没答过',unread:'未掌握文章',all:'所有题目'}
function exam(scope='',resume=false){
 showResume=false;$('.resumeDeck')?.remove()
 const start=resume?resumeDeck?.scope:scope||'today'
 const d=resume?resumeDeck.field:scope==='due'?'':a.d
 modal('复习题库','<div class="deckFilter"><select id="field" aria-label="练习领域">'+options(d)+'</select><select id="pool" aria-label="题目范围"></select>'+op('shuffle','打乱剩余','outline')+op('scan','看提纲','outline')+'</div><div id="deckTip"></div><div id="card"></div>')
 const reset=(value)=>{
  const sel=$('#pool'),field=$('#field').value
  sel.innerHTML=Object.entries(deckModes).map(([k,t])=>'<option value="'+k+'" '+(value===k?'selected':'')+'>'+t+(k==='today'?'':' · '+filterCards(field,k).length)+'</option>').join('')
  if(!resume){
   test=filterCards(field,sel.value);at=0;deckScore={}
  }
  resume=false;resumeDeck={field,scope:sel.value}
  showCard()
 }
 $('#field').onchange=()=>reset($('#pool').value)
 $('#pool').onchange=()=>reset($('#pool').value)
 reset(start)
}
function markCard(key,grade){
 if(!test[at]||test[at].key!==key)return
 recordGrade(key,grade);deckScore[key]=grade
 at++;showCard()
}
function showCard(){
 const area=$('#card'),x=test[at]
 if(!area)return
 const returnBtn=$('.deckFilter [data-do=returnCard]')
 if(returnBtn){returnBtn.textContent='看提纲';returnBtn.dataset.do='scan'}
 const field=$('#field').value,all=dueCount(),n=filterCards(field,'due').length,scope=$('#pool').value
 $('#deckTip').innerHTML=(field&&all>n?op('due','全部领域有 '+all+' 题到期 ↗'):'')+(scope==='today'?'<small>优先练到期、待练和未学过的题。</small>':'')
 for(const o of $('#pool').options)o.text=deckModes[o.value]+(o.value==='today'?'':' · '+filterCards(field,o.value).length)
 const shuffle=$('.deckFilter [data-do=shuffle]')
 shuffle.disabled=!(test.length-at>1)
 $('.deckFilter [data-do=scan]').disabled=!test.length
 $('#inside').scrollTop=0
 if(!test.length){
  area.innerHTML='<h3>这个范围暂时没有题目</h3><p>可以换一个领域，或在面试问题里把拿不准的题加入待练。</p>'+op('allcards','查看本领域所有题','outline')
  return
 }
 if(!x){
  const scores=Object.values(deckScore)
  const again=test.filter(v=>deckScore[v.key]!=='know')
  area.innerHTML='<h2>这组练完了</h2><p>共 '+test.length+' 题，能讲清 '+scores.filter(y=>y==='know').length+' 题，有遗漏 '+scores.filter(y=>y==='later').length+' 题，还没懂 '+scores.filter(y=>y==='retry').length+' 题，未自评 '+(test.length-scores.length)+' 题。</p>'+
  '<div class="practiceLine">'+(again.length?'<button id="rerun" class="primary">重练未掌握的 '+again.length+' 题</button>':'')+op('newset','再选一组','outline')+op('exit','结束')+'</div>'
  if($('#rerun'))$('#rerun').onclick=()=>{test=again;at=0;deckScore={};showCard()}
  return
 }
 const note=gradeText(x.key),src=routeForCard(x)
 area.innerHTML='<div class="line deckInfo"><span>'+(at+1)+' / '+test.length+'　'+esc(x.a.t)+'</span><small>'+note+'</small></div>'+
 '<progress value="'+Object.keys(deckScore).length+'" max="'+test.length+'" aria-label="本组已自评题数"></progress><h2>'+esc(x.q)+'</h2>'+
 '<details class="qa"><summary>展开参考回答</summary><p>'+esc(x.ans)+'</p><button class="outline" id="articleLink">回看「'+esc(routeLabel(src))+'」 ↗</button>'+ratings()+'</details>'+
 '<div class="line deckEnd">'+(at?op('prev','← 上一题'):'<span></span>')+op('flag',state.pin[x.key]?'移出待练':'加入待练','outline')+op('next',at===test.length-1?'结束这组':'下一题 →','outline')+'</div><small>口述后再对照。自评会安排今天、明天或三天后的复习，再次答对会延长间隔。</small>'
 area.querySelectorAll('[data-grade]').forEach(b=>b.onclick=()=>markCard(x.key,b.dataset.grade))
 $('#articleLink').onclick=()=>{showResume=true;openRoute(src)}
}
let showResume=false
function examLink(){
 return showResume&&resumeDeck&&test[at]?op('resumeDeck','← 回到复习  '+(at+1)+' / '+test.length,'resumeDeck'):''
}

function routeForCard(x){
 return x.isRecall?x.a.id+'/0/'+x.a.recall.section:x.a.routes[x.i]
}
function routeLabel(route){
 const [id,,key]=route.split('/'),article=db[id]
 if(/^\d+$/.test(key))return article.s[+key]?.[0]||article.t
 const ref=materialFor(article,key)
 return ref?materialTitle(ref.k,ref.item,ref.i).slice(0,34):article.t
}
function shuffleDeck(){
 for(let i=test.length-1;i>at;i--){
  const j=at+Math.floor(Math.random()*(i-at+1))
  ;[test[i],test[j]]=[test[j],test[i]]
 }
 showCard()
}
function scanDeck(){
 const list=test.slice(at).concat(test.slice(0,at))
 if(!list.length)return
 const area=$('#card')
 const scanBtn=$('.deckFilter [data-do=scan]')
 scanBtn.textContent='返回抽题'
 scanBtn.dataset.do='returnCard'
 let page=0
 const paint=()=>{
  const chunk=list.slice(page*8,page*8+8)
  area.innerHTML='<div class="line deckInfo"><b>本组速览</b><small>只看提纲，不改复习进度</small></div>'+chunk.map((x,i)=>
   '<section class="scanLine"><small>'+esc(x.a.t)+'</small><h3>'+esc(x.q)+'</h3><p>'+esc(x.ans)+'</p><button data-scan="'+i+'">回看讲解 ↗</button></section>'
  ).join('')+'<div class="line deckEnd">'+(page?'<button id="scanPrev">上一页</button>':'')+'<small>'+(page+1)+' / '+Math.ceil(list.length/8)+'</small>'+((page+1)*8<list.length?'<button id="scanNext">下一页</button>':'')+op('returnCard','返回抽题','outline')+'</div>'
  if($('#scanPrev'))$('#scanPrev').onclick=()=>{page--;paint()}
  if($('#scanNext'))$('#scanNext').onclick=()=>{page++;paint()}
  for(const btn of $$('[data-scan]'))btn.onclick=()=>{showResume=true;openRoute(routeForCard(chunk[+btn.dataset.scan]))}
  $('#inside').scrollTop=0
 }
 paint()
}
function examFlag(){
 const x=test[at];if(!x)return
 toggle(state.pin,x.key)
 if($('#pool').value==='weak'&&!state.pin[x.key]){
  delete deckScore[x.key]
  test.splice(at,1)
  if(at===test.length&&at)at--
 }
 showCard()
}
function practiceOptions(x,i){
 const key=x.id+'-'+i,src=x.routes[i]
 return '<div class="practiceLine">'+op('weak:'+i,state.pin[key]?'已加入 · 移出待练':'加入待练','outline')+go(src,'回看「'+esc(routeLabel(src))+'」 ↗')+'</div>'
}
