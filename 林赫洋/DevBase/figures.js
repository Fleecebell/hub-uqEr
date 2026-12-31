// 一幅图只演示一个问题。图形由本地几何数据生成，课文和数值只作为文本。
const boards=Object.create(null)
const palette={ink:'var(--ink)',dim:'var(--sub)',line:'var(--line)',blue:'var(--blue)',teal:'var(--brand)',red:'var(--danger)',paper:'var(--paper)',pale:'var(--pale)',cold:'var(--blue-bg)',rose:'var(--rose)',gold:'var(--hot)',bg:'var(--surface)',amber:'var(--amber)',warn:'var(--warn)'}
function paint(k){return palette[k]||k}
function rect(x,y,w,h,fill='paper',r=6,stroke='none',sw=1.4){
 return '<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+paint(fill)+'" stroke="'+paint(stroke)+'" stroke-width="'+sw+'"/>'
}
function dot(x,y,r=4,c='teal',border='none',sw=1.5){
 return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+paint(c)+'" stroke="'+paint(border)+'" stroke-width="'+sw+'"/>'
}
function path(d,c='line',w=1.6,dash='',fill='none'){
 return '<path d="'+d+'" stroke="'+paint(c)+'" stroke-width="'+w+'" stroke-linecap="round" stroke-linejoin="round" fill="'+paint(fill)+'"'+(dash?' stroke-dasharray="'+dash+'"':'')+'/>'
}
function arrow(x1,y1,x2,y2,c='teal',width=2,dash=''){
 const t=Math.atan2(y2-y1,x2-x1),back=a=>(x2-9*Math.cos(t+a))+','+(y2-9*Math.sin(t+a))
 return path('M'+x1+','+y1+'L'+x2+','+y2,c,width,dash)+path('M'+back(.49)+' L'+x2+','+y2+' '+back(-.49),c,width)
}
function label(x,y,value,c='ink',size=16,weight=500,align='middle'){
 return '<text x="'+x+'" y="'+y+'" fill="'+paint(c)+'" font-size="'+size+'" font-weight="'+weight+'" text-anchor="'+align+'">'+esc(value)+'</text>'
}
const caption=(x,y,value,c='dim',align='middle')=>label(x,y,value,c,14,500,align)
const nodeTag=(x,y,w,h,t,active=false)=>rect(x,y,w,h,active?'pale':'paper',8,active?'teal':'line',active?2:1.5)+label(x+w/2,y+h/2+5,t,active?'teal':'ink',16,650)
function drawSvg(h,body,description,w=600){
 return '<svg class="drawing" viewBox="0 0 '+w+' '+h+'" role="img" aria-label="'+esc(description)+'"><title>'+esc(description)+'</title>'+body+'</svg>'
}
const repeat=(n,make)=>Array.from({length:n},(_,i)=>make(i)).join('')
const control=(id,text,selected=false,off=false)=>'<button type="button" data-act="'+esc(id)+'"'+(selected?' class="on" aria-pressed="true"':'')+(off?' disabled':'')+'>'+esc(text)+'</button>'
const choices=(names,value,prefix='pick')=>names.map((name,i)=>control(prefix+i,name,i===value)).join('')
function slideInput(name,text,v,lo,hi,step=1,unit=''){
 return '<label class="slider">'+esc(text)+'<input type="range" data-param="'+name+'" min="'+lo+'" max="'+hi+'" step="'+step+'" value="'+v+'"><output>'+esc(v+unit)+'</output></label>'
}
function addBoard(kind,title,spec){
 boards[kind]={title,...spec}
}
function bindBoards(){
 for(const container of $$('#page .lab')){
  const key=container.dataset.lab
  if(boards[key])mountBoard(container,key)
  else labBox(container)
 }
}
function mountBoard(el,key){
 const def=boards[key]
 let s,actions=[]
 el.captureStep=()=>({key,actions:actions.map(x=>x.slice())})
 function reset(){actions=[];s=typeof def.start==='function'?def.start():{...def.start};s.page??=0}
 el.classList.add('board')
 el.innerHTML='<div class="boardTitle"><b>'+esc(def.title)+'</b><span>'+control('askpoint','问这一步')+control('reset','重置')+'</span>'+'</div><div class="drawingArea"></div><div class="labNote" aria-live="polite"></div><div class="inputs"></div>'
 const q=sel=>el.querySelector(sel)
 function render(focus=''){
  const v=def.draw(s,s.page)
  q('.drawingArea').innerHTML=v.shape
  q('.labNote').innerHTML=v.say?'<span class="stepWord">'+esc(v.key||'')+'</span>'+esc(v.say):''
  let steps=''
  if(def.pages)steps='<div class="stepper">'+control('prev','上一步',false,!s.page)+'<div class="steps">'+repeat(def.pages,i=>'<button aria-label="跳到第 '+(i+1)+' 步" data-act="to'+i+'"'+(i===s.page?' aria-current="step"':'')+'></button>')+'</div><small>'+(s.page+1)+' / '+def.pages+'</small>'+control('next',s.page===def.pages-1?'从头看':'下一步')+'</div>'
  const next=(v.controls?'<div class="row">'+v.controls+'</div>':'')+steps
  const inputs=q('.inputs')
  if(focus.startsWith('slider:')){
   // 滑动时保留原 input，避免中途失去指针捕获。
   const temp=document.createElement('div')
   temp.innerHTML=next
   for(const field of temp.querySelectorAll('[data-param]')){
    const old=inputs.querySelector('[data-param="'+field.dataset.param+'"]')
    if(old){old.value=field.value;old.nextElementSibling.textContent=field.nextElementSibling.textContent}
   }
  }else{
   inputs.innerHTML=next
   if(focus)q('[data-act="'+focus+'"]')?.focus({preventScroll:true})
  }
  if(v.focus)focusCode(v.focus,false)
 }
 el.onclick=e=>{
  const b=e.target.closest('[data-act]')
  if(!b||b.disabled)return
  const k=b.dataset.act
  if(k==='askpoint'){askStep(el,def,def.draw(s,s.page));return}
  if(!['reset','locate'].includes(k))actions.push([k])
  if(k==='reset')reset()
  else if(k==='prev')s.page=Math.max(0,s.page-1)
  else if(k==='next')s.page=(s.page+1)%def.pages
  else if(/^to\d+$/.test(k))s.page=Number(k.slice(2))
  else if(/^pick\d+$/.test(k)){s.pick=Number(k.slice(4));def.onPick?.(s)}
  else if(k==='locate'){const target=def.draw(s,s.page).focus;if(target)focusCode(target,true);return}
  else def.act?.(s,k)
  render(e.detail===0?k:'')
 }
 el.oninput=e=>{
  if(!e.target.dataset.param)return
  const field=e.target.dataset.param
  s[field]=Number(e.target.value)
  if(actions.at(-1)?.[0]==='range'&&actions.at(-1)[1]===field)actions.pop()
  actions.push(['range',field,s[field]])
  render('slider:'+field)
 }
 reset();render()
}
function focusCode(target,scroll=true){
 const [find,start=0,count=1]=Array.isArray(target)?target:[target]
 const hit=$$('#page .part .code code').find(l=>l.textContent.includes(find))
 if(!hit)return
 const pre=hit.closest('pre'),nodes=[...pre.children],base=nodes.indexOf(hit)+start
 if(!scroll&&hit.hidden)return
 pre.closest('.code').showSourceLine?.(base,scroll)
 nodes.forEach(l=>l.classList.remove('hi'))
 nodes.slice(base,base+count).forEach(l=>l.classList.add('hi'))
 if(!scroll&&!pre.offsetHeight)return
 const details=pre.closest('details')
 if(scroll&&details)details.open=true
 pre.scrollTop=Math.max(0,(base-2)*parseFloat(getComputedStyle(pre).lineHeight))
 if(scroll)nodes[base]?.scrollIntoView({block:'center'})
}


// 按真实控件重新播放，备份数据不能直接覆盖图的内部状态。
function safeStep(v){
 if(!v||typeof v.key!=='string')return null
 const int=(n,max)=>Number.isInteger(n)&&n>=0&&n<=max
 if(v.key==='bag'){
  if(!Array.isArray(v.history)||v.history.length>120||v.history.some(x=>typeof x!=='string'||!/^(?:drag[0-5]{2}|slot[0-5]|via[0-2]|sword|take|show|split|remove|save|load)$/.test(x)))return null
  return {key:'bag',history:v.history.slice()}
 }
 if(v.key==='grid'){
  if(typeof v.terrain!=='string'||!/^[015]{84}$/.test(v.terrain)||v.terrain[36]!=='1'||v.terrain[47]!=='1'||!int(v.alg,3)||!int(v.step,83))return null
  return {key:'grid',terrain:v.terrain,alg:v.alg,step:v.step}
 }
 if(v.key==='sort'){
  if(!Array.isArray(v.numbers)||![3,8].includes(v.numbers.length)||v.numbers.some(x=>!int(x,9)||!x)||!int(v.method,2)||!int(v.step,80))return null
  return {key:'sort',numbers:v.numbers.slice(),method:v.method,step:v.step}
 }
 if(!Object.hasOwn(boards,v.key)||!Array.isArray(v.actions)||v.actions.length>120)return null
 if(v.actions.some(a=>!Array.isArray(a)||typeof a[0]!=='string'||!/^[a-z0-9_-]{1,28}$/i.test(a[0])||
   ['locate','askpoint'].includes(a[0])||(a[0]==='range'?typeof a[1]!=='string'||!/^[a-z0-9_]{1,25}$/i.test(a[1])||!Number.isFinite(a[2]):a.length!==1)))return null
 return {key:v.key,actions:v.actions.map(x=>x.slice(0,3))}
}
function replayStep(id){
 const turn=turns.get(id),s=safeStep(turn?.snapshot)
 if(!s||!validOrigin(turn.origin))return
 const play=()=>{
  if(location.hash.slice(1)!==turn.origin)return
  const el=$('#page [data-lab="'+s.key+'"]')
  if(!el){msg('当前版本中没有找到这幅图');return}
  if(el.replayLab){el.replayLab(s);el.scrollIntoView({block:'center'});return}
  el.querySelector('[data-act="reset"]').click()
  for(const [cmd,field,value] of s.actions){
   if(cmd==='range'){
    const n=el.querySelector('.inputs input[data-param="'+field+'"]')
    if(n){n.value=String(value);n.dispatchEvent(new Event('input',{bubbles:true}))}
   }else el.querySelector('.inputs [data-act="'+cmd+'"]')?.click()
  }
  el.scrollIntoView({block:'center'})
 }
 if(location.hash.slice(1)===turn.origin){closeDlg();play()}
 else{addEventListener('hashchange',play,{once:true});openRoute(turn.origin)}
}

