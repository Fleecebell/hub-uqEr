// DevBase 学习版回归。默认直读正式文件。通过 run-tests.py 时，使用隔离的本机离线服务。
const {chromium}=require('playwright')
const url=require('node:url'),path=require('node:path')
const assert=require('node:assert/strict')
const mode=process.argv[2]||'all'
const file=url.pathToFileURL(path.resolve(process.env.DEVBASE_FILE||path.join(__dirname,'DevBase.html'))).href
const site=process.env.DEVBASE_TEST_URL||file
const errors=[],flags=[],sent=[]
const sampleIntro=[
'面试官您好，我叫林赫洋，是哈尔滨理工大学软件工程专业 2028 届本科生。',
'我从大一开始自学 Unity 和 C#，到现在参与开发了十多款游戏和 Demo，其中四款在 Game Jam 中获奖。',
'我大二做过 Unity 客户端开发实习，主要负责叙事判案游戏的关卡开发、已有代码重构以及配置工具的开发。',
'在学校，我担任独立游戏开发社团的社长，组织过校内 Game Jam，也多次带队参赛。',
'平时我还学了一些AI深度学习的知识，做过一个AI 小镇的个人项目，用大模型驱动 NPC 做决策。',
'我对游戏开发有很强的热情，非常希望能和贵公司一起做出好玩的游戏。']
;(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true})
 try{
  const p=await browser.newPage({viewport:{width:1366,height:860}})
  p.setDefaultTimeout(6500)
  p.setDefaultNavigationTimeout(25000)
  p.on('pageerror',e=>errors.push(e.message.slice(0,160)))
  p.on('requestfailed',r=>{if(r.url().includes('/media/'))console.log('image request failed',r.url().split('/').pop(),r.failure())})
  p.on('console',m=>{if(m.type()==='warning'&&/导读/.test(m.text()))errors.push(m.text().slice(0,170))})
  p.on('request',r=>{if(/^https?:/.test(r.url())&&!r.url().startsWith(site))errors.push('unexpected network destination')})
  const run=(f,x)=>p.evaluate(f,x)
  const go=r=>run(route=>{history.replaceState(null,'','#'+route);render()},r)
  const click=s=>p.locator(s).first().click()
  const act=k=>click('[data-act="'+k+'"]')
  const cmd=k=>click('[data-do="'+k+'"]')
  const wait=sel=>p.locator(sel).first().waitFor()
  await p.goto(site+'#bag')
  if(mode==='week11'||mode==='all'){
   await go('memory')
   assert.deepEqual(await run(()=>['第11周作业答案','week11 作业答案','每日 AI 前沿'].map(q=>lookup(q)[0].route)),Array(3).fill('memory/0/2'))
   assert.equal(await run(()=>db.memory.q.length),12)
   assert.match(await run(()=>db.memory.q[2][0]),/生成日报后/)
   await click('.courseBar [data-go="memory/0/2"]')
   await p.waitForURL('**#memory/0/2')
   assert.match(await p.innerText('#s2'),/--offline/)
   const tap=(k,n)=>click('[data-lab='+k+'] [data-act=pick'+n+']')
   await tap('triggers',0)
   assert.match(await p.innerText('[data-lab=triggers]'),/发音/)
   await tap('digest',1)
   assert.match(await p.innerText('[data-lab=digest]'),/已推表保持原样/)
   await tap('routing',0)
   assert.doesNotMatch(await p.textContent('[data-lab=routing] svg'),/48 小时/)
   await tap('routing',2)
   assert.match(await p.textContent('[data-lab=routing] svg'),/48 小时.*36 小时/s)
   await click('#s4 .courseLinks button')
   await wait('#material .readfile')
   assert.match(await p.innerText('#material .tbl'),/第 142 条/)
   await click('#material [data-go="memory/0/4"]')
   await wait('#s4')
   await cmd('answers')
   assert.equal(await p.locator('#fileList .result').count(),61)
   await p.fill('#filter','L3_rule')
   assert.equal(await p.locator('#fileList .result').count(),4)
   await click('#fileList .result')
   await wait('#material')
   await go('memory/0/5')
   await click('#s5 .courseLinks button')
   await wait('#material .readfile')
   assert.match(await p.innerText('#material .tbl'),/invalid_json/)
   await go('memory/0/4')
   await click('#s4 [data-go*="file55/L"]')
   await wait('#material code.hi')
   assert.equal(await run(()=>here()),'memory/0/file55/L321-339')
   console.log('week11: answer search, 61 files, 12 questions, figures and source links passed')
   await go('bag')
  }
  if(mode==='geometry'||mode==='all'){
   const check=await run(()=>{
    let drawingCount=0;const types=new Set(),bad=new Set(),testStates={}
    const box=document.createElement('div');box.className='lab';box.style.width='730px'
    document.body.append(box)
    for(const key of Object.keys(boards)){
     box.dataset.lab=key
     mountBoard(box,key)
     const q=s=>box.querySelector(s)
     const state=()=>q('svg').outerHTML
     const seen=new Set()
     const act=k=>q('[data-act="'+k+'"]')?.click()
     const check=()=>{
      if(seen.has(state()))return
      seen.add(state());drawingCount++;types.add(key)
      const svg=q('svg'),view=svg.viewBox.baseVal
      if(/NaN|undefined|Infinity/.test(state()))bad.add(key+' 非数值')
      if(!svg.getAttribute('aria-label')||!q('.labNote').textContent.trim())bad.add(key+' 缺说明')
      const labels=[...svg.querySelectorAll('text')].map(l=>{let {x,y,width,height}=l.getBBox();return {x,y,width,height,title:l.textContent}})
      for(const [i,v] of labels.entries()){
       if(v.x< -1||v.y< -3||v.x+v.width>view.width+1||v.y+v.height>view.height+3)bad.add(key+' clip '+v.title)
       for(const j of labels.slice(0,i)){
        const w=Math.min(j.x+j.width,v.x+v.width)-Math.max(j.x,v.x)
        const h=Math.min(j.y+j.height,v.y+v.height)-Math.max(j.y,v.y)
        if(w>1.2&&h>2.5)bad.add(key+' overlap '+j.title+'/'+v.title)
       }
      }
      for(const obj of svg.querySelectorAll('rect,circle')){
       const r=obj.getBBox()
       if(r.width<0||r.height<0||r.y< -2||r.x< -2||r.y+r.height>view.height+2||r.x+r.width>view.width+2)bad.add(key+' shape overflow '+obj.tagName)
      }
     }
     check()
     const controls=[...box.querySelectorAll('.inputs [data-act]')].map(x=>x.dataset.act).filter(k=>!['locate','prev','next'].includes(k)&&!k.startsWith('to'))
     for(const ctl of [null,...controls]){
      act('reset');if(ctl)act(ctl)
      for(let step=0;step<(boards[key].pages||1);step++){
       if(boards[key].pages)act('to'+step)
       check()
       for(const node of box.querySelectorAll('input[type=range]')){
        const old=node.value
        for(const val of [node.min,node.max,old]){
         node.value=val;node.dispatchEvent(new Event('input',{bubbles:true}));check()
        }
       }
      }
     }
     act('reset')
     const simulate=list=>{for(const v of list){act(v);check()}}
     if(key==='fsm')simulate(['move','hit','move','tick','tick','tick','tick','dead'])
     if(key==='pool')simulate(['burst','burst','burst','burst','put','all'])
     if(key==='window')simulate(['later','fill'])
     if(key==='conv')simulate(Array(10).fill('more'))
     if(key==='list')simulate(Array(20).fill('add'))
     testStates[key]=seen.size
    }
    box.remove()
    return {boards:types.size,drawings:drawingCount,issues:[...bad],testStates}
   })
   console.log('geometry',check.boards,check.drawings,'states / issues',check.issues.length,check.issues.slice(0,35))
   if(mode==='geometry')console.log('cases',check.testStates)
   flags.push(...check.issues)
  }
  if(mode==='layout'||mode==='all'){
   for(const [width,height,font,dark,asking] of [[1024,720,16,false,false],[1366,768,16,false,false],[1280,800,20,true,true],[1920,1080,18,true,false]]){
    await p.setViewportSize({width,height})
    const r=await run(({font,dark,asking})=>{
     const bad=[],kinds=new Set()
     let rendered=0,guides=0
     state.font=font;state.night=dark;theme()
     if(asking)showAsk();else commands.askclose()
     for(const x of articles){
      for(const m of (utilityPages.has(x.id)?[0]:[0,1,2])){
       history.replaceState(null,'','#'+x.id+'/'+m);render();rendered++
       if($('#page h1').textContent!==x.t||mode!==m||a.id!==x.id)bad.push(x.id+' wrong route')
       if(document.documentElement.scrollWidth>innerWidth+1)bad.push(x.id+' overflow '+m+' '+document.documentElement.scrollWidth)
       if(m&&$('.lead'))bad.push(x.id+' lead visible')
       if(m===2&&($$('.qa[open]').length||$$('.qa').length!==x.q.length))bad.push(x.id+' answer leaked')
       if(m===1&&(!$('#check').hidden||$('#retell').value))bad.push(x.id+' empty retell')
       if(m===0){
        for(const el of $$('.lab')){
         if(!el.innerHTML||el.scrollWidth>el.clientWidth+3)bad.push(x.id+' lab '+el.dataset.lab)
         kinds.add(el.dataset.lab)
        }
        for(const el of $$('.codeGuide')){guides++;if(!el.parentElement.querySelector('code.hi:not([hidden])'))bad.push(x.id+' guide hidden')}
       }
       if($('#page').scrollWidth>$('#page').clientWidth+4)bad.push(x.id+' article wider '+m)
      }
     }
     return {rendered,guides,labs:kinds.size,bad}
    },{font,dark,asking})
    console.log('layout',width,font,asking,r.rendered,r.guides,r.labs,'issues',r.bad.length,r.bad.slice(0,12))
    flags.push(...r.bad)
   }
   await run(()=>{state=blank();theme();commands.askclose()})
  }
  if(mode==='all'||mode==='links'){
   const r=await run(()=>{
    let bad=[],items=0,imgs=0,missingBoard=[]
    for(const x of articles){
     if(x.q.length!==x.routes.length)bad.push(x.id+' question mismatch')
     for(const ref of x.routes)if(!validOrigin(ref)||!routeLabel(ref))bad.push('bad ref '+ref)
     for(const [i,[t,b]] of x.s.entries()){
      for(const [kind,name] of b)if(kind==='lab'&&!boards[name]&&!['grid','bag','sort'].includes(name))missingBoard.push(name)
     }
    }
    for(const ref of index){
     const route=destination(ref)
     if(!route)continue
     if(!validOrigin(route))bad.push(route)
     if(['file','read'].includes(ref.kind))items++
    }
    for(const k of DATA.previews)if(!previewSrc(k))bad.push('missing '+k);else imgs++
    return {bad,missingBoard,items,imgs,cards:cards().length,qa:questionIndex.length,topic:articles.length}
   })
   console.log('routes',r)
   assert.equal(r.topic,74)
   assert.equal(r.imgs,430);assert.deepEqual(r.bad,[]);assert.deepEqual(r.missingBoard,[])
   await go('intro')
   const normalize=x=>x.replace(/\s+/g,'')
   assert.deepEqual((await p.locator('#s0 p').allTextContents()).map(normalize),sampleIntro.map(normalize))
  }

  if(mode==='materials'||mode==='all'){
   const r=await run(()=>{
    const missing=[],refs=new Set(),items={},tpl=document.createElement('template')
    let pics=0,previews=0,buttons=0,count=0,goLinks=0
    for (const ref of index){
     if (!['file','read','note'].includes(ref.kind)||ref.a.d!=='ai')continue
     const route=destination(ref)
     if(refs.has(route))continue
     refs.add(route)
     const m=materialFor(ref.a,route.split('/')[2])
     if(!m){missing.push(route+' missing');continue}
     tpl.innerHTML=materialHTML(ref.a,m)
     const root=tpl.content
     const select=s=>[...root.querySelectorAll(s)]
     items[m.k]=(items[m.k]||0)+1
     for(const el of select('.materialNav,.nextSource,h2'))el.remove()
     if(!root.textContent.trim()&&!select('img').length)missing.push(route+' blank')
     for(const el of select('[data-img]')){if(!DATA.original_ids.includes(el.dataset.img))missing.push(route+' image');pics++}
     for(const el of select('[data-preview]')){if(!DATA.previews.includes(el.dataset.preview))missing.push(route+' slide');previews++}
     for(const el of select('button')){if(!el.dataset.do&&!el.dataset.go)missing.push(route+' inert '+el.textContent.slice(0,45));buttons++}
     for(const el of select('[data-go]')){if(!validOrigin(el.dataset.go)||!el.dataset.go.startsWith(ref.a.id+'/'))missing.push(route+' bad inner '+el.dataset.go);goLinks++}
     if(select('script,iframe,input,[onclick]').length)missing.push(route+' non-text')
     count++
    }
    return {missing:missing.slice(0,25),errors:missing.length,count,pics,previews,buttons,goLinks,items}
   })
   assert.deepEqual(r.missing,[])
   assert.equal(r.count-r.items.note,1058)
   assert.equal(r.previews,430)
   console.log('materials rendered',r.count,'including',r.items.note,'note links,',r.goLinks,'inline destinations')
  }
  if(mode==='scripts'||mode==='all'){
   const scripts=await run(()=>{
    const out={files:0,named:0,defs:0,walks:0,bad:[]}
    for(const item of index.filter(x=>x.kind==='read'||x.kind==='file')){
     const url=destination(item),k=url.split('/')[2]
     const mat=materialFor(item.a,k),file=sourceScript(mat)
     if(!file)continue
     out.files++
     const indexRows=lineIndex(mat),lines=file.code.split('\n')
     if(indexRows.length)out.named++
     for(const pt of indexRows){
      const route=url+'/'+pt.key,ref=scriptAddress(route)
      if(!ref||ref.lo!==pt.lo||ref.hi!==pt.hi||!lines[pt.lo-1]||!ref.body.includes(lines[pt.lo-1]))out.bad.push(route)
      if(pt.trace!=null){
       out.walks++
       if(ref.body.split('\n').length!==pt.hi-pt.lo+1)out.bad.push(route+' length')
      }else{
       if(!lines[pt.lo-1]?.includes(pt.name))out.bad.push(route+' wrong name')
       out.defs++
      }
     }
    }
    for(const route of ['a4/0/f7/L0','a4/0/f7/L32-21','a4/0/f7/L99999','bag/0/f1/L3','a4/0/slide1/L15','memory/0/file45/L14'])if(validOrigin(route))out.bad.push(route+' should fail')
    return out
   })
   console.log('source outlines',scripts)
   assert.deepEqual(scripts.bad,[]);assert.equal(scripts.walks,41);assert.equal(scripts.defs,2176)
   await go('a4/0/trace0');await click('#material [data-go*="/L"]')
   await wait('#material code.hi')
   assert.equal(await run(()=>here()),'a4/0/f7/L37-41')
   assert.equal(await p.locator('#material code.hi').count(),5)
   await click('.lineTip [data-go]');await wait('#material[data-key=trace0]')
   await go('memory/0/file53');await p.selectOption('#scriptNames','L78')
   assert.equal(await run(()=>here()),'memory/0/file53/L78')
   await p.reload()
   assert.equal(await p.inputValue('#scriptNames'),'L78')
   assert.match(await p.innerText('#material code.hi'),/def index_block/)
   await cmd('ask');await p.fill('#prompt','这段代码是做什么的？');await click('#send')
   assert.equal(await p.locator('#chat .turn:last-child .result').first().getAttribute('data-go'),'memory/0/file53/L78')
   await click('.turn:last-child [data-do^="saveAnswer:"]');await cmd('askclose')
   await go('memory')
   await click('.savedNotes');await click('#keptList [data-go]');await wait('#scriptNames')
   assert.equal(await run(()=>here()),'memory/0/file53/L78')
   await click('.scriptTop')
   assert.equal(await run(()=>here()),'memory/0/file53')
   await cmd('ask');await cmd('erase');await cmd('askclose')
  }
  if(mode==='manual'||mode==='all'){
   await go('bag')
   await cmd('settings');await cmd('manual')
   for(const [w,h,size] of [[1366,768,16],[1024,680,20],[1920,1080,18]]){
    await p.setViewportSize({width:w,height:h})
    const audit=await run(n=>{
     state.night=n>16;state.font=n;theme()
     const out={chapters:0,links:0,bad:[]}
     for(const b of $$('.manualNav [data-chapter]')){
      b.click()
      const node=$('#manualBody')
      if(!node||node.scrollWidth>node.clientWidth+1||node.innerText.includes('](')||node.innerText.includes('**')||!node.innerText.trim().startsWith(b.innerText))out.bad.push(b.innerText)
      out.links+=node.querySelectorAll('a').length;out.chapters++
     }
     return out
    },size)
    assert.deepEqual(audit,{chapters:8,links:4,bad:[]})
   }
   await click('.manualNav [data-do=settings]');await cmd('exit')
   await run(()=>{state.font=16;state.night=false;theme()})
   await p.setViewportSize({width:1366,height:820})
   console.log('manual 8 chapters passed')
  }
  if(mode==='labsteps'||mode==='all'){
   for(const [page,key,steps,phrase] of [['bag/0/0','bag',['take','show','take','via2'],'已退订'],['path/0/0','grid',['g35','g46','g59','solve'],'不可达'],['sort/0/0','sort',['random','m1','next','next','next'],'选择排序']]){
    await go(page)
    const pick=cmd=>click('[data-lab='+key+'] [data-act="'+cmd+'"]')
    if(key==='bag')await p.dragAndDrop('[data-act=slot1]','[data-act=slot4]')
    for(const v of steps)await pick(v)
    const snapshot=()=>run(()=>JSON.stringify([$('.lab').captureStep(),$('.lab').textContent]))
    const before=await snapshot()
    await pick('askpoint');await click('#send')
    await p.waitForFunction(t=>document.querySelector('#chat .turn:last-child .answer')?.textContent.includes(t),phrase)
    await click('#chat .turn:last-child [data-do^="saveAnswer:"]')
    await cmd('askclose');await pick('reset')
    assert.notEqual(await snapshot(),before)
    await p.reload()
    await click('.savedNotes')
    await click('#keptList [data-do^="replayStep:"]')
    assert.equal(await snapshot(),before)
    await click('.savedNotes')
    await click('#keptList [data-do^="removeAnswer:"]')
    await click('#keptList [data-do^="removeAnswer:"]')
    assert.equal(await run(()=>savedCount(a.id)),0)
    console.log(key,'replay passed')
   }
  }
  if(mode==='storage'||mode==='all'){
   await go('bag')
   const chk=await run(()=>{
    const refs=[['bag','go','bag/1'],['missing','go','wrong/0/0'],['bag','go','bag/2'],['bag','go','bag/0/1']]
    const saved={savedQA:{bag:[{id:'t1_1',origin:'bag/1',q:'复述测试',raw:'比较 [1] [2] [3] [4]',refs}]}}
    const prev=state;state=blank()
    restoreAnswers(saved);restoreAnswers(saved)
    const x=state.savedQA.bag[0],res=unpackRefs(x.refs)
    const out=document.createElement('div')
    out.innerHTML=textWithRefs(x.raw,res)
    const v=[state.savedQA.bag.length,res.map(v=>v?.route??null),out.querySelectorAll('button').length,out.textContent]
    state=prev
    const original=Storage.prototype.setItem
    try{
     Storage.prototype.setItem=function(){throw Error('模拟空间不足')}
     save();save()
     v.push($$('#storageWarning [data-do=backup]').length)
    }finally{Storage.prototype.setItem=original}
    save();v.push(!!$('#storageWarning'))
    return v
   })
   assert.deepEqual(chk,[1,['bag/1',null,'bag/2','bag/0/1'],3,'比较 [1] [2] [3] [4]',1,false])
   await cmd('settings')
   await click('.helpRow:first-of-type summary')
   await click('dialog [data-go="bag/0/0"]')
   await p.waitForFunction(()=>location.hash==='#bag/0/0'&&!document.querySelector('dialog').open)
   console.log('saved references, import, settings and browser quota handling passed')
  }
  if(mode==='flows'||mode==='all'){
   await p.setViewportSize({width:1366,height:820})
   await go('bag/0')
   await act('take')
   assert.equal(await p.locator('.touched').count(),2)
   await act('via2');await act('jump')
   assert.match(await p.locator('#s3 .code code.hi:not([hidden])').first().textContent(),/Refresh/)
   await go('bag/0')
   await act('show');await act('take');await act('via2')
   assert.match(await p.innerText('.bagCall'),/退订/)
   await act('show');assert.match(await p.innerText('.slots'),/×5/)
   await go('path')
   await act('solve')
   assert.deepEqual(await run(()=>$$('.compareRun tbody tr').map(x=>x.cells[2].innerText)),['35','45','17','17'])
   for(const i of [35,46,59])await act('g'+i)
   await act('solve')
   assert.equal(await p.locator('.grid .gold').count(),0)
   assert.match(await p.innerText('.readout'),/不可达/)
   await go('sort');await act('equal');await act('last')
   const bars=()=>run(()=>$$('.bars b').map(x=>x.textContent).join(','))
   assert.equal(await bars(),'1,2甲,2乙')
   await act('m1');assert.equal(await bars(),'1,2乙,2甲')
   await act('m2');assert.equal(await bars(),'1,2甲,2乙')
   await go('a2');await act('none')
   assert.match(await p.innerText('.labNote'),/分母为 0/)
   await act('base')
   assert.match(await p.locator('.drawing text').last().textContent(),/11/)
   await go('a4');await act('pick2');await act('to3')
   assert.match(await p.locator('[data-lab=gradient] .labNote').textContent(),/1\.96/)
   await go('memory')
   assert.match(await p.innerText('.labNote'),/7718/)
   await go('a4/0/slide33')
   await p.locator('img[data-preview]').evaluate(x=>x.decode())
   assert.equal(await run(()=>$('img[data-preview]').naturalWidth),1280)
   await click('.slidePreview');await wait('.slideZoom img');await cmd('exit')
   await click('.sourceText summary')
   assert.match(await p.innerText('#material .tbl'),/Softmax/)
   await go('a0/0/case2')
   await click('#material details summary');await click('#material [data-go="a0/0/f10"]')
   await wait('#material[data-key=f10] .code')
   await go('a9/0/case1')
   assert.equal(await p.locator('.board[data-lab=trainloss]').count(),1)
   await go('a12/0/case6')
   for(const pic of await p.locator('#material img').all())await pic.evaluate(el=>el.decode())
   console.log('models, paths, lessons, supplement sources and diagrams passed')
   await go('bag/1')
   assert.equal(await p.isVisible('#check'),false)
   await p.fill('#retell','先看背包的规则。')
   await click('#reveal');await click('.recallNext summary');await click('#check [data-grade=retry]')
   assert.equal(await run(()=>dueCount()),1)
   await click('#tree [data-go="fsm/1"]')
   await wait('#retell')
   await p.waitForFunction(()=>a.id==='fsm')
   assert.equal(await run(()=>mode),1)
   await go('bag/1');assert.equal(await p.inputValue('#retell'),'先看背包的规则。')
   await click('footer [data-do=due]')
   assert.equal(await p.inputValue('#field'),'')
   assert.equal(await p.inputValue('#pool'),'due')
   await click('#card summary');await click('#card [data-grade=later]')
   assert.equal(await run(()=>dueCount()),0)
   assert.equal(await run(()=>state.study['bag-r'].due-dayNo()),1)
   await cmd('exit')
   await go('bag/2');await click('#q1 summary');await cmd('weak:1')
   await click('footer [data-do=exam]')
   await p.selectOption('#pool','weak')
   assert.match(await p.innerText('#card'),/几千/)
   await click('#card summary');await click('#articleLink');await wait('.resumeDeck')
   assert.equal(await run(()=>location.hash),'#panel/0/2')
   await click('.resumeDeck');await wait('#card')
   assert.match(await p.innerText('#card'),/几千/)
   await cmd('flag')
   assert.match(await p.innerText('#card'),/暂时没有/)
   await p.selectOption('#pool','today')
   await click('#card summary');await click('#card [data-grade=know]')
   const before=await run(()=>[at,test[0].key,Object.keys(deckScore).length,test.length])
   await cmd('shuffle');await cmd('scan')
   assert.equal(await p.locator('.scanLine').count(),before[3])
   await cmd('returnCard')
   assert.deepEqual(await run(()=>[at,test[0].key,Object.keys(deckScore).length,test.length]),before)
   await cmd('exit')
   await go('sprint')
   await click('#sprintStart');await click('#s0 [data-go="intro/0"]');await wait('#speech')
   assert.equal(await run(()=>!!sprint.start),true)
   await click('.goBack');await wait('#sprintTimer');await click('#sprintStart')
   assert.equal(await run(()=>sprint.start),0)
   await click('#sprintReset')
   await go('echo');await cmd('oralFor:echo')
   await wait('#topic')
   assert.equal(await p.inputValue('#topic'),'echo')
   await p.fill('#spoken','测试草稿，只在此页面可见。')
   await click('#oral [data-go]');await wait('.goBack')
   await click('.goBack');await wait('#spoken')
   assert.match(await p.inputValue('#spoken'),/测试草稿/)
   await click('#keep');await click('#keep')
   assert.equal(await run(()=>state.memo.replay.split('测试草稿').length),2)
   console.log('recall, ratings, resume, scan, sprint and rehearsal passed')
   const counter=await run(()=>{
    let n=0,g=0,short=0,err=[]
    for(const x of articles){
     history.replaceState(null,'','#'+x.id);render()
     for(const c of $$('.part .code')){
      n++
      const guide=c.querySelector('.codeGuide'),notes=c.querySelector('.readAlong')
      if(guide){
       g++
       const next=guide.querySelector('[data-walk=next]')
       const total=+guide.querySelector('.guideTitle small').textContent.split('/').pop()
       for(let j=0;j<total;j++){
        if(!c.querySelector('code.hi:not([hidden])'))err.push(x.id+' '+j)
        guide.querySelector('[data-walk=next]').click()
       }
       guide.querySelector('[data-walk=expand]').click()
       if(c.querySelector('code[hidden]'))err.push(x.id+' expand')
      }else if(notes){short++;if(!notes.querySelector('summary').innerText)err.push(x.id+' note')}
      else err.push(x.id+' missing')
     }
    }
    return {n,g,short,err}
   })
   console.log('guided reading',counter)
   assert.deepEqual(counter.err,[])
  }
  if(mode==='tutor'||mode==='all'){
   await p.setViewportSize({width:1340,height:850})
   await go('bag')
   const result=await run(()=>{
    const pairs=[
      ['什么是事件','events/0/1'],['GC 优化','gc/0/0'],['不同UI能不能叠','ui/0/0'],
      ['Unity 性能','profiler/0/0'],['C# 基础语法','basic/0/0'],['单例模式','factory/0/0'],
      ['背包满了怎么办','bag/0/2'],['我的背包为什么不刷新','bag/0/3'],['什么时候可以合批','batch/0/1'],
      ['对象池','pool/0/0'],['A*','path/0/0'],['交叉熵','a4/0/slide33'],['怎么关闭日志','gc/0/2'],
      ['三次握手','tcp/0/0'],['死锁','locks/0/0'],['自我介绍','intro/0/0'],['面试前应该看什么','sprint/0/0'],
      ['怎么让NPC记住以前的对话','aiagent/0/1'],['SkillLoader','memory/0/file53'],['EventHandler','events/0/1'],
      ['第 04 课 34 页','a4/0/slide33'],['第13课课件第9页','memory/0/file8'],['week05 P.11','a7/0/slide10']
    ]
    return pairs.map(([q,r])=>[q,r,destination(lookup(q)[0]||{a:{}})]).filter(([q,r,t])=>r!==t)
   })
   assert.deepEqual(result,[])
   for(const [q,route] of [['skill_loader','memory/0/file53'],['def index_block','memory/0/2'],['def extract','a9/0/f33'],['public bool Move','bag/0/2']]){
    await p.keyboard.press('Control+k')
    await p.fill('#query',q)
    await p.keyboard.press('Enter')
    await p.waitForFunction(v=>location.hash==='#'+v&&a.id===v.split('/')[0]&&!document.querySelector('dialog').open,route)
    if(q==='skill_loader')assert.match(await p.innerText('#material h2'),/skill_loader/)
    else{
     await p.waitForFunction(q=>CSS.highlights.get('findText')?.values().next()?.value?.toString()===q,q)
     const result=await run(()=>{const r=CSS.highlights.get('findText')?.values().next()?.value;const box=r?.getBoundingClientRect();return [r?.toString(),!!box?.height&&box.top>60&&box.bottom<innerHeight]})
     assert.deepEqual(result,[q,true])
    }
   }
   await go('bag')
   await cmd('ask');await p.fill('#prompt','怎么关闭 Debug.Log');await click('#send')
   assert.match(await p.innerText('#chat .answer'),/logEnabled = false/)
   await cmd('erase');await cmd('askclose')
   await go('a4/0')
   await act('pick2');await act('to3');await act('askpoint')
   assert.match(await p.innerText('#attachment'),/学习率|0.30|更新后/)
   await click('#send')
   await click('[data-do^="saveAnswer:"]')
   assert.equal(await run(()=>savedCount('a4')),1)
   await cmd('askclose');await go('bag')
   await p.reload()
   await go('a4/0')
   await click('.savedNotes');await click('#keptList [data-do^="replayStep:"]')
   await p.waitForFunction(()=>document.querySelector('[data-lab=gradient] .labNote').textContent.includes('1.96'))
   const snap=await run(()=>state.savedQA.a4[0].snapshot)
   assert.equal(snap.key,'gradient')
   assert.equal(await run(()=>safeStep({key:'gradient',actions:[['askpoint']]})===null),true)
   await go('bag/0')
   if(site.startsWith('http:')){
    await p.route('**/ask',r=>{
     const req=r.request().postDataJSON()
     sent.push(req)
     let v=req.style==='compare'?{answer:'整体方向正确。',matched:'重新订阅',change:'还需主动读取快照。',model:'打开时恢复订阅，主动刷新已有格子。',check:'关闭时捡到物品会怎样？'}:{answer:'重新打开需要主动同步 [1]。',scene:{columns:['数据','面板'],steps:[{name:'关闭',values:['4','隐藏'],note:'暂不接收通知。'},{name:'捡到',values:['5','隐藏'],note:'数据改变。'},{name:'打开',values:['5','显示 5'],note:'主动查询最新值。'}]},rule:'变化通知与当前状态分开。',check:'没有同步会怎样？'}
     if(sent.length===4)v={answer:'<img src=x onerror=alert(0)>',scene:{columns:[],steps:[null,null]}}
     return r.fulfill({json:{answer:JSON.stringify(v)}})
    })
    await run(()=>{ready=true;statusText='模拟回答';state.memo.bag='不会自动上传测试标记'})
    await cmd('ask');await p.selectOption('#engine','rag');await p.fill('#prompt','背包关闭后拾取怎么办？');await click('#send')
    assert.equal(sent.length,0)
    await cmd('exit');assert.equal(sent.length,0)
    await click('#send');await cmd('sendnow')
    await wait('.sceneStrip');await click('[data-frame="1"]')
    assert.equal(await p.innerText('.sceneStrip .changed'),'5')
    assert.equal(sent.length,1);assert.ok(sent[0].parts.length)
    await click('[data-do^="continueAsk:"]')
    await p.fill('#prompt','怎么验证？');await click('#send')
    assert.match(await p.innerText('#inside'),/上次回答/)
    await cmd('sendnow')
    await wait('.turn:last-child .sceneStrip')
    await click('.turn:last-child [data-do^="saveAnswer:"]')
    assert.equal(await run(()=>savedCount('bag')),2)
    assert.equal(sent.length,2);assert.match(sent[1].q,/主动同步/)
    assert.doesNotMatch(JSON.stringify(sent),/不会自动上传测试标记/)
    await cmd('askclose')
    await go('bag/1');await p.fill('#retell','我会在打开时订阅通知。')
    await click('#feedbackAsk');await click('#send');await cmd('sendnow')
    await wait('#myCorrection')
    assert.match(await p.innerText('#myCorrection'),/主动刷新/)
    assert.equal(sent[2].style,'compare')
    await p.fill('#prompt','纯文字回答');await click('#send');await cmd('sendnow')
    await p.waitForFunction(()=>document.querySelector('.turn:last-child .answer').textContent.includes('<img'))
    assert.equal(await p.locator('#chat .answer img').count(),0)
    assert.doesNotMatch(sent[3].q,/上次|订阅/)
    await cmd('askclose')
    const rows=await run(()=>{
      const snapshot=JSON.parse(JSON.stringify(state))
      state=blank();merge(snapshot);merge(snapshot)
      return [savedCount('bag'),savedCount('a4'),state.savedQA.a4[0].snapshot.key]
    })
    assert.deepEqual(rows,[2,1,'gradient'])
   }
   console.log('local search, step playback, confirmation, opt-in context and saved explanations passed')
  }
  if(mode==='all'||mode==='media'){
   const images=await run(async()=>{
    const failed=[]
    const groups=[...DATA.previews.map(k=>[k,previewSrc(k)]),...DATA.original_ids.map(k=>[k,originalImage(k)])]
    for(let i=0;i<groups.length;i+=6){
     await Promise.all(groups.slice(i,i+6).map(async([k,src])=>{
      const el=new Image()
      try{el.src=src;await el.decode();if(el.naturalWidth<=0)failed.push(k)}
      catch{failed.push(k)}
     }))
    }
    return {failed,n:groups.length}
   })
   assert.deepEqual(images.failed,[])
   console.log('decoded images',images.n)
  }

  assert.deepEqual(errors,[])
  assert.deepEqual(flags,[])
  console.log('study '+mode+' passed')
 }finally{await browser.close()}
})().catch(e=>{console.error(String(e.message).slice(0,450),String(e.stack).slice(-255));process.exitCode=1})
