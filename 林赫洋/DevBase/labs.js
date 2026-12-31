function labBox(box){
 const kind=box.dataset.lab
 let tick,act=()=>{},draw,init,drag,describe,restore,freeze=()=>{}
 let history=[]
 const title=({bag:'MVC 背包',grid:'网格寻路',sort:'排序与稳定性'})[kind]
 const ask='<button class="labAsk" data-act="askpoint">问这一步</button>'
 const btn=(id,t,on=false)=>'<button data-act="'+id+'" class="'+(on?'on':'')+'">'+t+'</button>'
 const row=(...args)=>'<div class="row">'+args.join('')+'</div>'
 const out=t=>'<div class="readout">'+t+'</div>'
 const svg=(w,h,body)=>'<svg viewBox="0 0 '+w+' '+h+'" width="'+w+'" aria-hidden="true">'+body+'</svg>'
 const art=[
 '<span style="color:var(--line);font-size:24px">+</span>',
 svg(60,60,'<path d="M29 20Q28 10 19 6M31 17Q33 4 47 7Q42 18 31 17" stroke="#307257" stroke-width="3" fill="#66af75"/><path d="M30 20C8 9 3 33 16 50Q21 57 30 53Q40 57 45 49C59 24 45 12 30 20Z" fill="#ef735b" stroke="#bd5342" stroke-width="2"/><path d="M18 26Q14 29 15 34" stroke="#ffceae" stroke-width="4" stroke-linecap="round" fill="none"/>'),
 svg(60,60,'<path fill="#99bccf" stroke="#40607e" stroke-width="2" d="M17 35 41 9 54 6 50 19 25 43Z"/><path stroke="#fff" stroke-width="2" d="M23 36 48 12"/><path stroke="#85582a" stroke-width="7" d="M21 39 8 52"/><path stroke="#e2a541" stroke-width="6" stroke-linecap="round" d="M11 29 31 49M6 49 11 54"/>')]
 const render=()=>{const prev=document.activeElement,target=prev&&box.contains(prev)&&prev.dataset.act
  box.innerHTML=draw()
  if(target)box.querySelector('[data-act="'+target+'"]')?.focus({preventScroll:true})
 }
 box.onclick=e=>{
  const b=e.target.closest('[data-act]');if(!b)return
  const k=b.dataset.act
  clearInterval(tick)
  if(k==='askpoint'){
   freeze();render()
   askStep(box,{title},describe())
   return
  }
  if(k==='reset'){history=[];init()}
  else{
   if(kind==='bag'&&k!=='jump'&&history.length<=120)history.push(k)
   act(k)
  }
  render()
 }
 box.replayLab=v=>{
  clearInterval(tick)
  init();restore(v);render()
 }
 if(kind==='bag'){
  let cells,sel,opened,msg,left,save,focus,changes,stage
  init=()=>{cells=[[1,4],[2,1],[0,0],[0,0],[0,0],[0,0]];sel=-1;opened=true;msg='先猜一猜，拾取后会有几个格子收到刷新？';left=0;save=null;focus='';changes=[];stage=-1}
  function add(id,n){
   const max=id===1?5:1,trace=[],amount=n
   for(const target of [id,0])cells.forEach((c,i)=>{
    if(c[0]!==target||!n)return
    const q=Math.min(n,max-c[1]);if(!q)return
    cells[i]=[id,c[1]+q];n-=q;trace.push('格 '+(i+1)+'　'+c[1]+' → '+(c[1]+q));changes.push(i)
   })
   left=n;focus='int take ='
   msg='本次尝试 '+amount+' 件，放入 '+(amount-n)+' 件，地面剩 '+left+' 件。'
   stage=0
   if(trace.length){msg+=trace.join('，')+'。';focus='int take ='}
   else{msg+='背包放不下，数据没变，无需刷新。';focus='public int TryAdd'}
  }
  function move(to,n){
   let a=cells[sel],b=cells[to];focus='public bool Move'
   if(to===sel)msg='已取消选择。'
   else if(!b[0]||b[0]===a[0]){
    const q=Math.min(n,(a[0]===1?5:1)-b[1])
    if(q){changes.push(sel,to);b[0]=a[0];b[1]+=q;a[1]-=q;if(!a[1])a[0]=0}
    msg=q?'Move → 转移 '+q+' 个 → 两格数据提交 → 通知两格刷新':'目标已满，原格不变。'
   }else{changes.push(sel,to);[cells[sel],cells[to]]=[b,a];msg='Move → 不同物品整格交换 → Changed 两次'}
   sel=-1
  }
  act=id=>{
   if(id.startsWith('via')){
    stage=+id.slice(3)
    focus=['int take =','Changed?.Invoke(i);',opened?'void Refresh(int i)':'public void Close'][stage]
    return
   }
   if(id==='jump'){if(focus)focusCode(focus,true);return}
   focus='';changes=[];stage=-1
   if(id==='take'||id==='sword'){sel=-1;add(id==='take'?1:2,id==='take'?3:1)}
   if(id==='split'){let to=cells.findIndex(x=>!x[0]);if(sel<0||cells[sel][1]<2||to<0)msg='先选一叠至少 2 个的苹果，并留一个空格。';else move(to,1)}
   if(id==='remove'){if(sel<0)msg='请先选中物品。';else{let a=cells[sel];changes.push(sel);if(!--a[1])a[0]=0;msg='Remove → 数量减一 → 刷新格 '+(sel+1);sel=-1;focus='public bool Remove'}}
   if(id==='show'){opened=!opened;sel=-1;msg=opened?'Open → 恢复订阅 → 遍历 6 格，补齐关闭期间的变化。':'Close → 解除监听。现在仍可以拾取。';focus=opened?'public void Open':'public void Close'}
   if(id==='save'){save=JSON.stringify(cells);msg='已保存这次演示的格子快照。切换文章后重置。';focus='Slot[] Snapshot()'}
   if(id==='load'){if(save){cells=JSON.parse(save);sel=-1;msg='快照有效，已恢复格子。'+(opened?'已更新面板。':'面板仍然关闭，再打开时读取最新数据。');focus='public bool Restore'}else msg='请先在演示中存档。'}
   if(/^slot/.test(id)&&opened){const i=+id.slice(4);if(sel>=0)move(i,cells[sel][1]);else if(cells[i][0]){sel=i;msg='选中格 '+(i+1)+'，再点目标格，或拆分、消耗。'}}
  }
  box.ondragstart=e=>{const x=e.target.closest('[draggable]');if(x){drag=+x.dataset.act.slice(4);e.dataTransfer.setData('text/plain',String(drag))}}
  box.ondragover=e=>e.preventDefault()
  const drop=(from,to)=>{
   if(!opened||!cells[from]?.[0])return
   changes=[];stage=-1;sel=from
   move(to,cells[from][1])
  }
  box.ondrop=e=>{
   e.preventDefault()
   const b=e.target.closest('[data-act^=slot]')
   if(b&&Number.isInteger(drag)&&cells[drag][0]){
    const to=+b.dataset.act.slice(4)
    if(history.length<=120)history.push('drag'+drag+to)
    drop(drag,to);render()
   }
   drag=null
  }
  box.ondragend=()=>{drag=null}
  box.captureStep=()=>({key:kind,history:history.slice()})
  restore=v=>{
   history=v.history.slice()
   for(const k of history){
    if(k.startsWith('drag'))drop(+k[4],+k[5])
    else act(k)
   }
  }
  describe=()=>{
   const slots=cells.map(([id,n],i)=>(i+1)+'号格'+(id?(id===1?'苹果':'剑')+'×'+n:'空')).join('，')
   const remind=stage>=0?box.querySelector('.bagCall')?.textContent:''
   return {key:(opened?'已打开':'已关闭')+' · '+slots,say:msg+' '+(remind||'苹果每格上限 5，单手剑上限 1。模型保留真实数量，面板打开时读取数据。')}
  }
  function timeline(){
   if(stage<0||!changes.length)return ''
   const desc=['Model.TryAdd 先查同类堆叠的剩余容量，再查空格。浅绿色表示这次被写入的格子。','每写入一格就执行一次 Changed?.Invoke(i)。本次依次传出的下标是 '+changes.join('、')+'，下标从 0 开始。',opened?'Controller 订阅了 Changed。它按下标读出最新格子，让 View 只画变化的 '+changes.length+' 格。':'Controller 已退订，数据照常更新。再次打开时重新订阅，并主动读一遍全部格子。']
   return row(...['① 写入数据','② 通知变化',opened?'③ 刷新格子':'③ 无人监听'].map((t,i)=>btn('via'+i,t,stage===i)))+'<div class="bagCall">'+desc[stage]+'</div>'
  }
  draw=()=>'<div class="line"><b>背包 · '+cells.filter(x=>x[0]).length+' / 6 格</b><small>苹果上限 5　单手剑上限 1</small>'+ask+'</div>'+(opened?'<div class="slots">'+cells.map(([id,n],i)=>'<button data-act="slot'+i+'" '+(id?'draggable="true"':'')+' class="'+(i===sel?'on':changes.includes(i)?'touched':'')+'" aria-label="格子'+(i+1)+'，'+(['空','苹果','剑'][id])+(id?' '+n+' 件':'')+'"><small>0'+(i+1)+'</small>'+art[id]+'<b>'+(n?'×'+n:'')+'</b></button>').join('')+'</div>':'<p>背包界面已关闭 · 模型仍在运行</p>')+row(btn('take','拾取苹果 ×3',true),btn('sword','拾取剑'),opened?btn('split','拆分 1 个')+btn('remove','消耗 1 个'):'',btn('show',opened?'关背包':'开背包'),btn('save','存档'),btn('load','读档'),btn('reset','重置'))+out(msg)+timeline()+(focus?btn('jump','定位代码 ↓'):'')
 }else if(kind==='grid'){
  const rows=7,cols=12,source=36,goal=47
  const names=['BFS','DFS','Dijkstra','A*']
  const ways=['队列按发现顺序取最早入队的格子。步数相同，走泥地可能更贵。','栈取最后入栈的格子。先沿分支深入，第一条路不保证最短。','每次取累计代价 g 最小的候选，考虑了泥地。','比较 g + h。这里 h 是到终点的曼哈顿距离，不会高估剩余代价。']
  let board,alg,runs,step,playing
  function run(algorithm){
   const next=[source],seen=new Set(),prev={},cost={[source]:0},frames=[]
   const h=i=>Math.abs(i%cols-goal%cols)+Math.abs(Math.floor(i/cols)-Math.floor(goal/cols))
   while(next.length){
    if(algorithm>=2)next.sort((a,b)=>cost[a]-cost[b]+(algorithm===3?h(a)-h(b):0))
    const cur=algorithm===1?next.pop():next.shift()
    seen.add(cur)
    const route=[cur]
    while(route[0]!==source)route.unshift(prev[route[0]])
    if(cur!==goal)for(const q of [cur+1,cur+cols,cur-1,cur-cols]){
     if(!board[q]||Math.abs(q%cols-cur%cols)>1||seen.has(q))continue
     const g=cost[cur]+board[q]
     if(q in cost&&(algorithm<2||cost[q]<=g))continue
     prev[q]=cur;cost[q]=g
     if(!next.includes(q))next.push(q)
    }
    frames.push({expanded:new Set(seen),front:new Set(next),route,cur,g:cost[cur],h:h(cur)})
    if(cur===goal)break
   }
   return frames
  }
  function resetBoard(){runs=names.map((_,j)=>run(j));step=0;playing=false}
  init=()=>{
   alg=3;board=Array(rows*cols).fill(1)
   for(const x of [16,28,52,64,21,57,58])board[x]=0
   for(let x=39;x<45;x++)board[x]=5
   resetBoard()
  }
  act=id=>{
   playing=false
   if(/^g\d+$/.test(id)){
    const i=+id.slice(1)
    if(i!==source&&i!==goal){board[i]=({1:0,0:5,5:1})[board[i]];resetBoard()}
   }
   if(names.includes(id)){const end=step===runs[alg].length-1;alg=names.indexOf(id);step=end?runs[alg].length-1:0}
   const end=runs[alg].length-1
   if(id==='start')step=0
   if(id==='step')step=Math.min(step+1,end)
   if(id==='back')step=Math.max(0,step-1)
   if(id==='solve')step=end
   if(id==='play'&&end){
    if(step===end)step=0
    playing=true
    tick=setInterval(()=>{
     if(!box.isConnected||!playing||step>=end){clearInterval(tick);return}
     if(++step===end){playing=false;clearInterval(tick)}
     render()
    },145)
   }
  }
  box.captureStep=()=>({key:kind,terrain:board.join(''),alg,step})
  freeze=()=>{playing=false}
  restore=v=>{
   board=Array.from(v.terrain,Number);alg=v.alg;resetBoard()
   step=Math.min(v.step,runs[alg].length-1)
  }
  describe=()=>{
   const frame=runs[alg][step],finished=step===runs[alg].length-1
   const at='第 '+(Math.floor(frame.cur/cols)+1)+' 行第 '+(frame.cur%cols+1)+' 列'
   const map=Array.from({length:rows},(_,r)=>board.slice(r*cols,(r+1)*cols).join('')).join('/')
   const scores=finished?' 终局代价为 '+runs.map((run,j)=>names[j]+' '+(run.at(-1).cur===goal?run.at(-1).g:'不可达')).join('、')+'。':''
   const result=box.querySelector('.readout').textContent
   return {key:names[alg]+' · '+at+'。'+result,
    say:ways[alg]+scores+' 普通格代价为 1，泥地为 5。',context:'地图从第 4 行最左到最右，只走上下左右。0 是墙，1 和 5 是入格代价。各行依次为 '+map+'。'}
  }
  function compare(){
   const scores=runs.map(f=>f.at(-1))
   const best=Math.min(...scores.filter(v=>v.cur===goal).map(v=>v.g))
   return '<table class="compareRun"><thead><tr><th>同一地图</th><th>步数</th><th>路径代价</th><th>取出的格数</th></tr></thead><tbody>'+scores.map((v,i)=>
    '<tr class="'+(i===alg?'selected':'')+'"><th>'+btn(names[i],names[i])+'</th><td>'+(v.cur===goal?v.route.length-1:'不可达')+'</td><td>'+(v.cur===goal?(v.g===best?'<b>'+v.g+'</b>':v.g):'—')+'</td><td>'+v.expanded.size+'</td></tr>').join('')+'</tbody></table>'
  }
  draw=()=>{
   const seq=runs[alg],f=seq[step],{expanded,front,route,cur,g,h}=f,done=step===seq.length-1,fail=done&&cur!==goal
   const tiles=board.map((n,i)=>{
    const icon=i===source?'起':i===goal?'终':n===5?'5':''
    const type=n===0?'wall':!fail&&route.includes(i)?'gold':expanded.has(i)?'seen':front.has(i)&&!done?'front':n===5?'mud':''
    const alt=(Math.floor(i/cols)+1)+' 行 '+(i%cols+1)+' 列 '+(i===source?'起点':i===goal?'终点':!n?'墙':n===5?'泥地':'普通格')
    return '<button data-act="g'+i+'" class="'+type+(!fail&&i===cur?' current':'')+'" title="'+alt+'" aria-label="'+alt+'"'+(i===source||i===goal?' disabled':'')+'>'+icon+'</button>'
   }).join('')
   return row(...names.map((n,i)=>btn(n,n,alg===i)),ask)+'<div class="mapTip">'+ways[alg]+'</div><div class="grid">'+tiles+'</div>'+
    '<small>普通格 1　泥地 5　深色墙　蓝色已取出　绿框待探索　金色路径</small>'+
    row(btn('start','回起点'),btn('back','上一步'),btn('step','单步'),btn(playing?'stop':'play',playing?'暂停':'播放'),btn('solve','比较结果',true),btn('reset','重置地图'))+
    out('取出 '+expanded.size+' 格　'+(fail?'候选已空，终点不可达。试着打开一段墙。':(done?'到达终点':'当前路径')+' · '+(route.length-1)+' 步　代价 g = '+g+(alg===3?'　h = '+h+'　f = '+(g+h):'')))+
    (done?compare():'<small>点格子可轮换地形。「比较结果」一次看完四种算法。</small>')
  }
 }else if(kind==='sort'){
  let arr,mode,seq,i,playing
  function build(){
   const counts={},labels='甲乙丙丁戊己庚辛'
   const a=arr.map(n=>{
    counts[n]=(counts[n]||0)+1
    return {n,t:n+(arr.filter(x=>x===n).length>1?labels[counts[n]-1]:'')}
   })
   seq=[];i=0;playing=false
   const log=(x,y,s)=>seq.push([a.slice(),x,y,s])
   const swap=(x,y)=>{[a[x],a[y]]=[a[y],a[x]]}
   log(-1,-1,'开始。只比较数字，汉字标记相同数字的初始顺序。')
   for(let k=0;k<a.length-1;k++){
    if(mode===0)for(let j=0;j<a.length-1-k;j++){
     const sw=a[j].n>a[j+1].n
     if(sw)swap(j,j+1)
     log(j,j+1,sw?'左边更大，相邻交换。':'左边不大于右边，保持顺序。')
    }
    if(mode===1){
     let min=k
     for(let j=k+1;j<a.length;j++){
      if(a[j].n<a[min].n)min=j
      log(j,min,'扫描剩余部分，当前最小是 '+a[min].t+'。')
     }
     swap(k,min);log(k,min,k===min?'最小值已在正确位置。':'把最小值换到前面。留意被换走的元素越过了谁。')
    }
    if(mode===2){
     let j=k+1
     while(j>0&&a[j].n<a[j-1].n){swap(j,j-1);log(j-1,j,'比左边小，向前移一格。');j--}
     log(j,k+1,'前 '+(k+2)+' 项已有序。')
    }
   }
   const changed=a.some((x,j)=>j&&x.n===a[j-1].n&&labels.indexOf(x.t.at(-1))<labels.indexOf(a[j-1].t.at(-1)))
   log(-1,-1,changed?'相同数字的相对次序变了。一次反例就能说明该排序不稳定。':new Set(arr).size===arr.length?'排好序了。点「比较稳定性」，换成有相同数字的输入。':'这组数据里相同数字的相对次序没变。换一种算法对照一下。')
  }
  init=()=>{arr=[6,4,9,8,1,3,5,7];mode=0;build()}
  act=id=>{
   playing=false
   if(/^m\d/.test(id)){const end=i===seq.length-1;mode=+id[1];build();if(end)i=seq.length-1}
   if(id==='next')i=Math.min(i+1,seq.length-1)
   if(id==='prev')i=Math.max(i-1,0)
   if(id==='random'){arr=Array.from({length:8},()=>1+Math.floor(Math.random()*9));build()}
   if(id==='equal'){arr=[2,2,1];build()}
   if(id==='last')i=seq.length-1
   if(id==='run'){
    if(i===seq.length-1)i=0
    playing=true;tick=setInterval(()=>{
     if(!box.isConnected||!playing||i===seq.length-1){clearInterval(tick);return}
     if(++i===seq.length-1){playing=false;clearInterval(tick)}
     render()
    },410)
   }
  }
  box.captureStep=()=>({key:kind,numbers:arr.slice(),method:mode,step:i})
  freeze=()=>{playing=false}
  restore=v=>{
   arr=v.numbers.slice();mode=v.method;build()
   i=Math.min(v.step,seq.length-1)
  }
  describe=()=>{
   const values=k=>seq[k][0].map(x=>x.t).join('、')
   return {key:['冒泡','选择','插入'][mode]+'排序 · 第 '+i+' 步',
    say:seq[i][3]+' 初始顺序为 '+values(0)+'。'+(i?'上一步为 '+values(i-1)+'。':'')+'当前为 '+values(i)+'。同值元素的汉字标记表示初始先后次序。'}
  }
  draw=()=>row(...['冒泡','选择','插入'].map((x,k)=>btn('m'+k,x,mode===k)),btn('equal','比较稳定性'),ask)+
   '<div class="bars">'+seq[i][0].map(({n,t},j)=>'<b class="'+(seq[i].slice(1,3).includes(j)?'mark':'')+'" style="height:'+(29+n*86/Math.max(...arr))+'px">'+t+'</b>').join('')+'</div>'+
   row(btn('prev','上一步'),btn('next','下一步'),btn(playing?'pause':'run',playing?'暂停':'播放'),btn('last','看结果'),btn('random','换一组'),btn('reset','重置'))+out(i+' / '+(seq.length-1)+'　'+seq[i][3])
 }else return
 init();render()
}
