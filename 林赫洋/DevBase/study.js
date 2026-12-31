function topOfArticle(x){
 const practice=x.d==='interview',special=utilityPages.has(x.id)
 const modes=practice?['面试准备','脱稿复述','面试问题']:x.course!=null||x.id==='memory'?['详细学习','快速复习','课程自测']:['详细学习','快速复习','面试问题']
 return examLink()+practiceReturn()+'<div class="crumb">'+names[x.d]+'　/　'+esc(x.g)+tools()+'</div><h1>'+esc(x.t)+'</h1>'+
 (!mode?'<p class="lead">'+esc(x.lead)+'</p>':'')+
 (special?'':'<nav class="modes" aria-label="阅读方式">'+modes.map((t,i)=>go(x.id+'/'+i,t,i===mode?'on':'')).join('')+'</nav>')
}
function articleEnding(x){
 if(utilityPages.has(x.id))return ''
 const recall=go(x.id+'/1',x.d==='interview'?'脱稿复述':'试着复述','primary')
 return aiTerms(x)+'<div class="summary"><b>'+(x.d==='interview'?'口述提示':'记住这条规律')+'</b>'+esc(x.review)+'</div>'+
 '<div class="practiceLine">'+recall+go(x.id+'/2','练本节 '+x.q.length+' 个问题 →','outline')+(x.d==='interview'?op('oralFor:'+x.id,'模拟追问 →'):'')+'</div>'
}
function qaPanel(x){
 const caption=x.course!=null||x.id==='memory'?'根据课堂例子和作业回答，展开后核对你的推理。':'先口述，再展开。拿不准的题可以加入待练。'
 return '<div class="line questionBar"><small>'+caption+'</small>'+op('exam','跨文章抽题 ↗','outline')+'</div>'+x.q.map(qa).join('')+go(x.id+'/0','← 回到讲解','jump')
}
function studySection(x,title,blocks,i){
 const heading='<h2><span>'+String(i+1).padStart(2,'0')+'</span>'+esc(title)+'</h2>'
 return '<section class="part" id="s'+i+'">'+heading+blocks.map(block).join('')+courseLinks(x,i)+sprintLinks(x,i)+'</section>'
}
function bindStudy(){
 bindRecall()
 reviewBadge()
 attachCodeWalks()
 bindBoards()
}

// 同一领域顺着目录复习时，切到下一篇仍然先看到题目。跨领域和显式引用按原有目的地打开。
function articleRoute(x){
 return mode&&a.d===x.d&&!utilityPages.has(x.id)?x.id+'/'+mode:x.id
}
function applySearchMatch(){
 const pending=highlightTarget
 highlightTarget=null
 if(typeof CSS!=='undefined'&&CSS.highlights)CSS.highlights.delete('findText')
 if(!pending||pending.route!==location.hash.slice(1))return
 const term=pending.text.toLowerCase(),key=pending.route.split('/')[2]
 const scope=$('#material')||$('#'+(mode===2?'q':'s')+Number(key))
 if(!scope||term.length<2)return
 const hit=term.length>85?term.slice(0,85):term
 const inSlides=scope.querySelector('.slidePreview')
 const rows=[...scope.querySelectorAll('p,li,td,th,h3,pre,summary,.code code,.warn,.slideText div,.readAlong div')].filter(el=>el.tagName!=='PRE'||!el.closest('.code'))
 const normalized=hit.replace(/\s+/g,' ')
 const target=rows.find(n=>n.textContent.toLowerCase().replace(/\s+/g,' ').includes(normalized))
 if(!target)return
 const code=target.closest('.code')
 if(target.dataset.n&&code){
  const lines=[...code.querySelectorAll('pre>code')]
  code.showSourceLine?.(lines.indexOf(target),true)
  if(target.hidden)target.hidden=false
  code.querySelectorAll('code.hi').forEach(x=>x.classList.remove('hi'))
  target.classList.add('hi')
  code.markSearch?.(+target.dataset.n)
 }
 if(!inSlides)for(let el=target.parentElement;el&&el!==scope;el=el.parentElement)if(el.tagName==='DETAILS')el.open=true
 const range=matchInText(target,normalized)
 if(range&&typeof Highlight!=='undefined'&&CSS.highlights)CSS.highlights.set('findText',new Highlight(range))
 if(inSlides)return
 const pre=target.closest('pre')
 if(pre||target.getBoundingClientRect().top>innerHeight*.79)target.scrollIntoView({block:'center',inline:'nearest'})
 if(range&&pre){
  const match=range.getBoundingClientRect(),frame=pre.getBoundingClientRect()
  if(match.left<frame.left+36||match.right>frame.right-12)pre.scrollLeft+=match.left-frame.left-70
  if(match.top<frame.top||match.bottom>frame.bottom)pre.scrollTop+=match.top-frame.top-frame.height/2
 }
}
// 语法上色把一行代码分成多个 span。先按整行查找，再把起止位置映射回各段文字。
function matchInText(target,needle){
 const w=document.createTreeWalker(target,NodeFilter.SHOW_TEXT)
 const value=target.textContent.toLowerCase()
 let from=value.indexOf(needle),end=from+needle.length
 if(from<0){
  const pieces=needle.split(' ').map(v=>v.replace(/[.*+?^${}()|[\]\\]/g,'\\$&'))
  const m=new RegExp(pieces.join('\\s+')).exec(value)
  if(!m)return
  from=m.index;end=from+m[0].length
 }
 const range=new Range()
 let n,pos=0
 while(n=w.nextNode()){
  const next=pos+n.length
  if(pos<=from&&from<next)range.setStart(n,from-pos)
  if(end<=next){range.setEnd(n,end-pos);return range}
  pos=next
 }
}

