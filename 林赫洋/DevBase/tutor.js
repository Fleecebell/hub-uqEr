// 问答留在阅读侧栏。浏览器只排版文字、已知列和状态，不执行模型返回的代码。
const turns=new Map()
let attachment=null,turnSerial=0,selectionTurn='',answerOrigin=''
const stringPart=(x,size=900)=>typeof x==='string'?x.slice(0,size).trim():''
function here(){
 if(mode===1)return a.id+'/1'
 if(mode===2){
  const opened=$$('.qa[open]').find(el=>el.getBoundingClientRect().bottom>90)
  return a.id+'/2'+(opened?'/'+opened.id.slice(1):'')
 }
 return part<0?currentSource()||currentKey:a.id+'/0/'+Math.max(0,part)
}
function hereTitle(r){
 const [id,m,slot]=r.split('/'),topic=db[id]
 if(!topic)return ''
 const t=scriptAddress(r)?.title||(m==='0'&&slot?routeLabel(r):m==='1'?'复述':m==='2'?'自测':'')
 return topic.t+(t?' · '+t:'')
}
function linkAttachment(v){
 attachment=v
 const area=$('#attachment')
 area.hidden=!v
 area.innerHTML=v?'<div><b>'+esc(v.label)+'</b>'+op('detach','取消')+'</div><small>'+esc(v.preview.slice(0,132))+'</small>':''
}
function explainObject(raw){
 let value
 if(typeof raw!=='string')return {answer:''}
 try{value=JSON.parse(raw.trim().replace(/^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$/gi,''))}catch{}
 if(!value||!stringPart(value.answer))return {answer:raw.slice(0,10000)}
 const o={answer:stringPart(value.answer,8000)}
 for(const k of ['matched','change','model','rule','check'])if(stringPart(value[k]))o[k]=stringPart(value[k])
 const scene=value.scene
 if(!scene||!Array.isArray(scene.columns)||!Array.isArray(scene.steps))return o
 const n=scene.columns.length
 if(n<2||n>3||scene.steps.length<2||scene.steps.length>5||!scene.columns.every(x=>stringPart(x)&&x.length<=26))return o
 const steps=[]
 for(const step of scene.steps){
  if(!stringPart(step?.name)||!Array.isArray(step?.values)||step.values.length!==n||!step.values.every(t=>['number','string'].includes(typeof t)&&String(t).length<=70))return o
  steps.push({name:stringPart(step.name,40),values:step.values.map(t=>String(t)),note:stringPart(step.note,200)})
 }
 o.scene={columns:scene.columns,steps}
 return o
}
function plainTurn(turn){
 const o=explainObject(turn.raw)
 return [o.answer,o.matched,o.change,o.model,...(o.scene?.steps||[]).map(x=>x.name+'　'+x.values.join('、')+' '+x.note),o.rule,o.check].filter(Boolean).join('\n')
}
function textWithRefs(t,refs){
 return esc(t).replace(/\[(\d+)\]/g,(token,num)=>{
  const ref=refs[Number(num)-1]
  if(!ref)return token
  const r=destination(ref)
  return r?go(r,token,'cite'):op(ref.kind+':'+ref.route,token,'cite')
 })
}
function sceneBox(node,scene,refs){
 let i=0
 function draw(){
  const cur=scene.steps[i],last=scene.steps[i-1]
  node.innerHTML='<div class="sceneHeader"><b>'+esc(cur.name)+'</b><small>'+(i+1)+' / '+scene.steps.length+'</small></div><div class="sceneValues">'+
   scene.columns.map((c,j)=>'<div><small>'+esc(c)+'</small><span class="'+(last&&last.values[j]!==cur.values[j]?'changed':'')+'">'+esc(cur.values[j])+'</span></div>').join('')+
   '</div><div class="sceneCaption">'+textWithRefs(cur.note,refs)+'</div><div class="sceneHeader"><button data-frame="-1" '+(i?'':'disabled')+'>上一步</button><button data-frame="1">'+(i+1===scene.steps.length?'从头看':'下一步 →')+'</button></div>'
 }
 node.onclick=e=>{
  const btn=e.target.closest('[data-frame]')
  if(!btn)return
  i=(i+Number(btn.dataset.frame)+scene.steps.length)%scene.steps.length;draw()
  if(!e.detail)node.querySelector('[data-frame="'+btn.dataset.frame+'"]')?.focus({preventScroll:true})
 }
 draw()
}
function showExplanation(target,turn){
 const o=explainObject(turn.raw)
 const paragraph=(head,v)=>v?'<div class="tutorRow"><b>'+head+'</b><div>'+textWithRefs(v,turn.refs)+'</div></div>':''
 // 代码块独立显示，不把代码中的数组下标误当成引用。
 const lead=o.answer.split(/\x60{3}/).map((x,i)=>i%2?'<pre><code>'+esc(x.replace(/^(?:c#|cs|csharp|python|javascript|js|py|json|txt|text|cpp)\s*\n/i,'').trim())+'</code></pre>':textWithRefs(x,turn.refs)).join('')
 target.innerHTML='<div class="answerLead">'+lead+'</div>'+(o.scene?'<section class="sceneStrip"></section>':'')+
  paragraph('讲对了',o.matched)+paragraph('再核对',o.change)+paragraph('可以这样讲',o.model)+paragraph('记住',o.rule)+paragraph('换个条件',o.check)
 if(o.scene)sceneBox(target.querySelector('.sceneStrip'),o.scene,turn.refs)
}
function describeDiagram(ref){
 if(ref.kind!=='go'||!/\/0\/\d+$/.test(ref.route))return ''
 const n=Number(ref.route.split('/')[2]),found=ref.a.s[n]?.[1].find(x=>x[0]==='lab')
 const k=found?.[1]
 return boards[k]?.title||({bag:'动手捡一次苹果',grid:'比较同一地图的四条路径',sort:'比较排序与稳定性'}[k]||'')
}
function createTurn(draft,title){
 const id='t'+Date.now().toString(36)+'_'+(++turnSerial)
 const {label,origin,refs,parent,style,reply,source}=draft
 const turn={id,q:label,origin,refs,parent,style,reply,source,snapshot:draft.snapshot,raw:'',title}
 turns.set(id,turn)
 if(!chat.querySelector('.turn'))chat.replaceChildren()
 const group=document.createElement('article')
 group.className='turn';group.dataset.turn=id
 group.innerHTML=(parent?op('parentTurn:'+parent,'↳ 接着「'+esc(turns.get(parent)?.q.slice(0,19)||'上一问')+'」','parentTurn'):'')+
  '<div class="user">'+esc(label)+'</div><small class="responseLabel">'+esc(title)+'</small><div class="answer">请稍候…</div><div class="turnFoot"></div>'
 chat.append(group)
 chat.scrollTop+=group.getBoundingClientRect().top-chat.getBoundingClientRect().top-10
 return turn
}
function finishTurn(turn,raw,ok=true){
 turn.raw=String(raw||'没有收到足够的回答。')
 const group=chat.querySelector('[data-turn="'+turn.id+'"]')
 if(!group)return
 const answer=group.querySelector('.answer'),foot=group.querySelector('.turnFoot'),refs=turn.refs
 group.querySelector('.responseLabel').textContent=turn.title
 if(!ok){answer.textContent=turn.raw;foot.innerHTML=op('retryAsk:'+turn.id,'放回输入框','outline');return}
 showExplanation(answer,turn)
 const diagram=refs.slice(0,2).find(describeDiagram)
 const buttons=op('continueAsk:'+turn.id,'接着问','outline')+op('saveAnswer:'+turn.id,'留在原文旁','outline')
 foot.innerHTML='<div class="turnButtons">'+buttons+'</div>'+
  (turn.snapshot?op('replayStep:'+turn.id,'重看当时的图解 →','diagramLink'):diagram?go(destination(diagram),'看图解 · '+esc(describeDiagram(diagram))+' →','diagramLink'):'')+
  (refs.length?'<details class="refList" '+(turn.style==='local'?'open':'')+'><summary>查看对应原文 · '+refs.length+'</summary>'+refs.map(result).join('')+'</details>':'')
 if(turn.style==='compare')putComparison(turn)
 if(group===chat.lastElementChild)chat.scrollTop+=group.getBoundingClientRect().top-chat.getBoundingClientRect().top-10
}
function followTurn(id,replace=''){
 const t=turns.get(id);if(!t)return
 const text=plainTurn(t)
 linkAttachment({label:'接着上次的回答问',preview:replace||t.q,parent:t.id,origin:t.origin,snapshot:t.snapshot,source:'上次的问题　'+t.q.slice(0,320)+'\n上次回答的节选　'+text.slice(0,860)+(replace?'\n这次选中的原话　'+replace.slice(0,500):'')})
 showAsk()
 input.value=replace?'这里为什么这样说？':''
 input.focus()
}
function askStep(container,def,v){
 const lesson=container.closest('.part')
 const origin=lesson?a.id+'/0/'+lesson.id.slice(1):here()
 const values=[...container.querySelectorAll('.inputs .on, .inputs .slider')].map(x=>x.textContent.trim()).filter(Boolean).join('，')
 const scene=[def.title,values,v.key,v.say,v.context].filter(Boolean).join('　')
 linkAttachment({label:'当前图解 · '+def.title,preview:scene,source:'当前图解的操作和结果　'+scene,origin,snapshot:safeStep(container.captureStep?.()),stepText:v.key+'　'+v.say})
 showAsk('这一步为什么会得到这样的结果？')
}
function checkRetell(article,reply){
 if(!ready){msg('离线时可以先对照要点。联网点评需要用启动知识库.bat。');return}
 const r=article.recall
 linkAttachment({label:'复述核对 · '+article.t,preview:reply,origin:article.id+'/1',reply,
  source:'题目　'+r.prompt+'\n核对依据　'+r.checks.join(' ')+'\n我的复述　'+reply,style:'compare'})
 engine.value='direct'
 showAsk('请核对我的复述。哪些地方说对了，哪些有遗漏或需要纠正？')
}
function putComparison(turn){
 if(turn.origin!==a.id+'/1'||!turn.reply||!$('#recall'))return
 let panel=$('#myCorrection')
 if(!panel){panel=document.createElement('section');panel.id='myCorrection';$('#recall').append(panel)}
 const o=explainObject(turn.raw)
 panel.innerHTML='<div class="compareNotes"><div><b>我当时的说法</b><p>'+esc(turn.reply)+'</p></div><div><b>对照参考</b><p>'+esc(o.model||o.answer)+'</p></div></div>'+
  (o.change?'<p>'+esc(o.change)+'</p>':'')+op('saveAnswer:'+turn.id,'保存这次核对','outline')
}

// 只保存主动留下的讲解。备份中的引用须能在当前索引重新找到，不能从导入数据直接生成链接。
function refToken(x){return x?[x.a.id,x.kind,x.route]:null}
function unpackRefs(list){
 if(!Array.isArray(list))return []
 // 复述和整页自测在切换模式时生成，未单独加入检索。空位保留编号，避免后续引用指错页。
 return list.slice(0,4).map(t=>{
  if(!Array.isArray(t))return null
  let x=index.find(v=>v.a.id===t[0]&&v.kind===t[1]&&v.route===t[2])
  if(!x&&t[1]==='go'&&typeof t[0]==='string'&&typeof t[2]==='string')x=referenceAt(t[2])
  return x&&x.a.id===t[0]?{...x,excerpt:x.body.slice(0,210)}:null
 })
}
function validOrigin(route){
 if(typeof route==='string'&&route.includes('/L'))return !!scriptAddress(route)
 if(typeof route!=='string'||!/^[a-zA-Z0-9]+\/[012](?:\/(?:[a-z]+)?\d+)?$/.test(route))return false
 const [id,m,key]=route.split('/'),topic=db[id]
 if(!topic||!Object.hasOwn(db,id))return false
 if(!key)return true
 return m==='2'?!!topic.q[Number(key)]:m==='0'&&(!!topic.s[Number(key)]||!!materialFor(topic,key))
}
function restoreAnswers(data){
 for(const [id,list] of Object.entries(data.savedQA||{})){
  if(!Object.hasOwn(db,id)||!Array.isArray(list))continue
  const saved=state.savedQA[id]??=[]
  for(const r of list){
   if(!r||!/^t[a-z0-9]+_\d+$/.test(r.id)||!validOrigin(r.origin)||id!==r.origin.split('/')[0]||!stringPart(r.q)||!stringPart(r.raw))continue
   if(saved.some(x=>x.id===r.id)||saved.length>=100||/sk-[a-z\d_-]{12,}/i.test(r.q+r.raw+r.reply))continue
   saved.push({id:r.id,q:stringPart(r.q,3000),raw:stringPart(r.raw,12000),reply:stringPart(r.reply,1200),parent:/^t[a-z0-9]+_\d+$/.test(r.parent)?r.parent:'',origin:r.origin,title:stringPart(r.title,110),refs:unpackRefs(r.refs).map(refToken),snapshot:safeStep(r.snapshot)})
  }
 }
}
function savedCount(id){return state.savedQA[id]?.length||0}
function savedButton(id){
 return savedCount(id)?op('saved:'+id,'我的问答 · '+savedCount(id),'savedNotes'):''
}
function refreshSaved(){
 const old=$('#page .savedNotes')
 if(old)old.remove()
 const toolsBar=$('#page .tools')
 if(toolsBar&&savedCount(a.id))toolsBar.insertAdjacentHTML('afterbegin',savedButton(a.id))
}
function keepTurn(id){
 const t=turns.get(id);if(!t||!validOrigin(t.origin)||!t.raw)return
 const ref=t.origin.split('/')[0],list=state.savedQA[ref]??=[]
 if(list.some(x=>x.id===t.id)){savedDialog(ref);return}
 const chain=[]
 for(let item=t;item&&!list.some(x=>x.id===item.id)&&chain.length<8;item=turns.get(item.parent)){
  if(item.origin.split('/')[0]!==ref||chain.some(x=>x.id===item.id))break
  if(/sk-[a-z0-9_-]{12,}/i.test(item.q+item.raw+item.reply)){msg('疑似含有密钥，请不要保存');return}
  chain.unshift({id:item.id,origin:item.origin,q:item.q,parent:item.parent||'',reply:item.reply||'',raw:item.raw.slice(0,12000),refs:item.refs.map(refToken),title:item.title,snapshot:item.snapshot})
 }
 if(list.length+chain.length>100){msg('本篇已存较多问答，请先导出备份再整理');return}
 list.push(...chain)
 save();refreshSaved()
 for(const v of chain)for(const b of $$('[data-do="saveAnswer:'+v.id+'"]'))b.textContent='查看已存问答'
 if(!$('#storageWarning'))msg('已存入「'+db[ref].t+'」'+(chain.length>1?'，含上文':''))
}
function savedDialog(id){
 const list=state.savedQA[id]||[]
 if(!list.length){closeDlg();return}
 modal('我的问答 · '+db[id].t,'<small>只有点过保存的问答和必要上文会保留在本机。它们不参与自动检索。</small><div id="keptList"></div>')
 const root=$('#keptList')
 for(const x of list.slice().reverse()){
  const parent=list.find(y=>y.id===x.parent)
  const fold=document.createElement('details')
  fold.className='qa';fold.dataset.saved=x.id
  const turn={...x,refs:unpackRefs(x.refs)}
  if(!turns.has(x.id))turns.set(x.id,turn)
  fold.innerHTML='<summary>'+esc(x.q)+'</summary><small>'+esc(x.title||'本机记录')+'</small>'+
   (parent?op('savedParent:'+parent.id,'↳ 上一问　'+esc(parent.q.slice(0,56)),'parentTurn'):'')+
   (x.reply?'<div class="user">'+esc(x.reply)+'</div>':'')+
   '<div class="answer"></div><div class="practiceLine">'+(x.snapshot?op('replayStep:'+x.id,'重看当时的图解','outline'):'')+go(x.origin,'原处 · '+esc(hereTitle(x.origin).slice(0,38)),'outline')+op('continueAsk:'+x.id,'接着问','outline')+op('removeAnswer:'+x.id,'移除')+'</div>'
  root.append(fold);showExplanation(fold.querySelector('.answer'),turn)
 }
 root.firstElementChild.open=true
 root.dataset.topic=id
}
function removeAnswer(id,b){
 if(b.textContent!=='确认移除'){b.textContent='确认移除';return}
 const key=$('#keptList').dataset.topic
 state.savedQA[key]=state.savedQA[key].filter(x=>x.id!==id)
 for(const btn of $$('[data-do="saveAnswer:'+id+'"]'))btn.textContent='留在原文旁'
 save();refreshSaved();savedDialog(key)
}
function tutorJump(id,saved=false){
 const found=$(saved?'[data-saved="'+id+'"]':'#chat [data-turn="'+id+'"]')
 if(!found){
  const v=turns.get(id)
  if(v&&state.savedQA[v.origin.split('/')[0]]?.some(x=>x.id===id)){savedDialog(v.origin.split('/')[0]);tutorJump(id,true)}
  return
 }
 if(saved)found.open=true
 found.scrollIntoView({block:'start'})
}
function prepareDraft(){
 const raw=input.value.trim()
 if(!raw||waiting)return
 const ctx=attachment
 const origin=ctx?.origin||here()
 const q=ctx?.source?ctx.source+'\n\n这次的问题　'+raw:raw
 if(q.length>3000){msg('连同所附内容共 '+q.length+' 字，请缩短到 3000 字内');return}
 if(/sk-[a-z0-9_-]{12,}/i.test(q)){msg('请勿在问题中输入密钥');return}
 const local=engine.value==='local'||!ready
 const style=local?'local':ctx?.style==='compare'?'compare':'explain'
 const label=ctx?.style==='compare'?('核对复述 · '+aTitle(origin)):ctx?.snapshot&&!ctx.parent?ctx.label+'　'+raw:raw
 let refs=local||engine.value!=='direct'?contextFor(raw,ctx):[]
 const draft={label,origin,refs,style,q,parent:ctx?.parent,source:ctx?.source,reply:ctx?.reply,snapshot:ctx?.snapshot}
 if(local){
  const t=createTurn(draft,engine.value==='local'?'本地查找 · 原文节选':statusText+' · 改为本地查找')
  const v=ctx?.stepText||suggestedMatch(raw,refs)||refs[0]?.excerpt.slice(0,250)||'没有找到有把握的对应段落。可以换个关键词，或者选中正文再提问。'
  finishTurn(t,v)
  input.value='';linkAttachment(null);return
 }
 const parts=refs.map((x,i)=>('['+(i+1)+'] '+x.a.t+' / '+x.title+'\n'+x.excerpt.slice(0,720)).slice(0,1200))
 if(parts.some(t=>/sk-[a-z0-9_-]{12,}/i.test(t))){msg('片段疑似含有密钥，请改用直接回答');return}
 pending={...draft,parts}
 modal('确认发送至 DeepSeek','<p>仅发送以下问题、选中的上下文及所列片段，另附助教格式要求。确认前请检查隐私信息。调用可能产生费用。</p><div class="readfile">'+esc([q,...parts].join('\n\n'))+'</div><hr><div class="line">'+op('exit','返回修改','outline')+op('sendnow','确认发送','primary')+'</div>')
}
function aTitle(origin){return db[origin.split('/')[0]]?.t||''}
async function sendNow(){
 if(!pending||waiting)return
 const draft=pending,{q,parts,style}=draft
 pending=null;closeDlg()
 waiting=true;$('#send').disabled=true;input.value='';linkAttachment(null)
 const t=createTurn(draft,'DeepSeek · 正在回答')
 try{
  const res=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json','X-DevBase':'1'},body:JSON.stringify({q,parts,style}),signal:AbortSignal.timeout(105000)})
  const d=await res.json(),ok=res.ok&&typeof d.answer==='string'&&!!d.answer.trim()
  t.title=ok?(style==='compare'?'DeepSeek · 复述核对':parts.length?'DeepSeek · 请对照原文核实':'DeepSeek · 直接回答'):'回答未完成'
  finishTurn(t,ok?d.answer:d.error||'本次没有可显示的回答。',ok)
 }catch{
  t.title='请求中断';finishTurn(t,'未收到结果，请检查网络和本地服务。',false)
 }finally{waiting=false;$('#send').disabled=false}
}

function referenceAt(route){
 if(typeof route==='string'&&route.includes('/L'))return scriptAddress(route)
 if(!validOrigin(route))return
 const [id,m,k]=route.split('/'),topic=db[id]
 if(m==='1')return {kind:'go',a:topic,title:'复述题',body:topic.recall.prompt,route}
 if(m==='2'&&!k)return {kind:'go',a:topic,title:'自测题目',body:topic.q.map(row=>row[0]).join(' '),route}
 const x=index.find(x=>x.kind!=='note'&&destination(x)===route)
 if(x&&m==='2'&&x.a===a&&!$('#q'+k)?.open)return {...x,body:x.title}
 if(x?.kind==='tip')return {...x,title:'笔记校读 · '+x.title}
 return x
}
function contextFor(q,ctx){
 const net=engine.value!=='local'&&ready,refs=[]
 const current=referenceAt(ctx?.origin||here())
 const attached=ctx?.source&&ctx.style!=='compare'
 const first=engine.value==='local'||$('#context').checked
 const same=first&&current&&(attached||/这段|这篇|这里|上面|以上|当前|这个|它|这行|本课|本题|这一页|这一步/.test(q))
 if(same)refs.push({...current,excerpt:current.body.slice(0,680)})
 const request=attached&&q.length<26?(q+' '+ctx.preview.slice(0,100)):q
 const hits=lookup(request,'',true,net)
 if(!same||hits[0]?.score>=4){
  for(const hit of hits){
   if(refs.length>=(net&&first&&current?3:4))break
   if(!refs.some(x=>x.kind===hit.kind&&x.route===hit.route))refs.push(hit)
  }
 }
 if(first&&current&&net&&!refs.some(x=>x.kind===current.kind&&x.route===current.route))refs.push({...current,excerpt:current.body.slice(0,520)})
 return refs
}
function clearChat(){
 if(waiting){msg('等当前回答结束后可清空');return}
 chat.innerHTML='';pending=null;turns.clear();linkAttachment(null);input.value=''
}
function retryTurn(id){
 const t=turns.get(id)
 if(!t)return
 if(t.source)linkAttachment({origin:t.origin,source:t.source,reply:t.reply,label:'重新提问',preview:t.source,style:t.style,parent:t.parent,snapshot:t.snapshot})
 showAsk(t.q)
}
function askSelection(){
 $('#pick').hidden=true
 const follow=selectionTurn?op('followQuote','就这句话追问','primary'):''
 modal('选中内容','<div class="readfile">'+esc(selected.slice(0,550))+'</div><hr><div class="flow">'+follow+
  ['逐行解释代码','举一个 Unity 例子','查找潜在错误','模拟面试追问','查找相关原文','用大白话讲清楚'].map((t,i)=>op('intent:'+i,t,'outline')).join('')+'</div><small>确认后才会发送联网请求。未配置时可先查原文。</small>')
}
function selectIntent(k){
 if(+k===4){closeDlg();query=selected.slice(0,90);scope='';search();return}
 const how=['逐行解释这段代码，说明输入、调用时机、变量变化和边界情况。','用一个实际 Unity 客户端开发例子解释这段内容。','检查这段内容的错误和适用条件，给出修改与验证办法。','请围绕这段内容出三道递进的面试追问，附参考回答。','','从一个我熟悉的小例子出发，解释这段话里的关键术语和因果关系。']
 if(ready)engine.value='rag'
 linkAttachment({label:'选自 '+hereTitle(answerOrigin).slice(0,42),origin:answerOrigin,preview:selected.slice(0,134)})
 showAsk(how[k]+'\n'+selected.slice(0,2700))
}
function watchSelection(e){
 if(e.target.closest('#pick'))return
 const sel=getSelection(),t=sel.toString().trim()
 $('#pick').hidden=true
 if(!t||!sel.rangeCount||dlg.open)return
 const el=sel.anchorNode?.nodeType===1?sel.anchorNode:sel.anchorNode?.parentElement
 const turn=el?.closest('#chat .turn')
 if(!el||!$('#page').contains(el)&&!turn)return
 selectionTurn=turn?.dataset.turn||''
 answerOrigin=turns.get(selectionTurn)?.origin||here()
 const section=el.closest('.part,.qa,#material')
 if(!turn&&section?.id){
  if(/^s\d+$/.test(section.id))answerOrigin=a.id+'/0/'+section.id.slice(1)
  if(/^q\d+$/.test(section.id))answerOrigin=a.id+'/2/'+section.id.slice(1)
  if(section.id==='material'){
   answerOrigin=currentKey
   const line=el.closest('.code pre code[data-n]')
   if(line&&sourceScript(materialFor(a,currentKey.split('/')[2])))answerOrigin+='/L'+line.dataset.n
  }
 }
 selected=t
 const r=sel.getRangeAt(0).getBoundingClientRect(),b=$('#pick')
 b.hidden=false;b.style.left=Math.max(5,Math.min(r.left,innerWidth-175))+'px';b.style.top=Math.max(5,r.top-45)+'px'
}

