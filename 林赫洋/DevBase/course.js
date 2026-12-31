// 课件原图仅在阅读当前页时解码。保留逐页文字，以便复制、查找和选段提问。
function previewSrc(key){
 if(hostMedia)return '/media/ppt-'+encodeURIComponent(key)
 const data=document.getElementById('ppt-'+key)
 return data?'data:image/png;base64,'+data.textContent:''
}
function viewSlide(key){
 if(!/^a\d+-\d+$/.test(key))return
 const src=previewSrc(key)
 if(!src)return
 modal(a.t+' · 课件 P.'+key.split('-')[1],'<button class="slideZoom" type="button" title="切换适应窗口和原始尺寸"><img alt="原课件放大图" class="zoomed"></button>',true)
 const btn=$('.slideZoom')
 btn.querySelector('img').src=src
 btn.onclick=()=>btn.classList.toggle('natural')
}
function simpleGrid(grid){
 const row=(v,c)=>'<tr>'+v.map(x=>'<'+c+'>'+esc(x)+'</'+c+'>').join('')+'</tr>'
 return '<div class="tbl"><table><thead>'+row(grid[0],'th')+'</thead><tbody>'+grid.slice(1).map(v=>row(v,'td')).join('')+'</tbody></table></div>'
}
function slidePage(id,i,lines,notes,pics){
 const name=id+'-'+(i+1),hasPreview=DATA.previews.includes(name)
 const alt=lines.slice(0,2).join(' · ')||'第 '+(i+1)+' 页课件'
 let body=hasPreview?op('viewSlide:'+name,'<img data-preview="'+name+'" alt="'+esc(alt)+'">','slidePreview'):pics.map(imageButton).join('')
 const data=DATA.tables[name]||[]
 let text='',k=0
 while(k<lines.length){
  const table=data.find(([start])=>start===k)
  if(table){text+=simpleGrid(table[2]);k=table[1];continue}
  const t=lines[k++].trim()
  if(!t||/^(八斗学院出品|盗版必究)$/.test(t))continue
  text+='<div>'+esc(t)+'</div>'
 }
 const labs={'a4-34':'entropy','a5-24':'mask','a5-26':'mask','a7-11':'causal','a7-27':'labels'}
 const lab=labs[name]
 if(text)body+='<details class="sourceText" '+(!hasPreview?'open':'')+'><summary>展开本页文字'+(data.length?'与表格':'')+'，可选中提问</summary><div class="slideText">'+text+'</div></details>'
 if(notes.length)body+='<h3>讲者备注</h3><div class="slideText">'+esc(notes.join('\n'))+'</div>'
 if(lab&&boards[lab])body+=block(['lab',lab])
 return body
}
// 把教材里的代码和表格作为纯文本排版。绝不执行示例命令或 Markdown 中的 HTML。
function readMarkdown(raw,manual=false){
 const ls=raw.split(/\r?\n/),cells=line=>line.trim().replace(/^\||\|$/g,'').split('|').map(x=>x.trim())
 const format=s=>{
  const v=esc(s).replace(/\x60([^\x60]+)\x60/g,'<code>$1</code>').replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>')
  if(!manual)return v
  return v.replace(/\[([^\]\n]+)\]\((https:\/\/(?:github\.com|xiaolincoding\.com|api-docs\.deepseek\.com)\/[^\s)]+|http:\/\/127\.0\.0\.1:18631\/)\)/g,'<a href="$2" target="_blank" rel="noopener noreferrer">$1 ↗</a>')
 }
 let out='<div class="markdown">',i=0
 while(i<ls.length){
  const line=ls[i++].trim()
  if(!line)continue
  if(/^\x60{3}/.test(line)){
   const code=[]
   while(i<ls.length&&!/^\x60{3}/.test(ls[i].trim()))code.push(ls[i++])
   i++
   out+=block(['code',line.slice(3)||'原文片段',code.join('\n'),1]);continue
  }
  if(/^#{1,6}\s/.test(line)){out+='<h3>'+format(line.replace(/^#+\s+/,''))+'</h3>';continue}
  if(line.includes('|')&&i<ls.length&&/^\|?\s*:?-{2,}/.test(ls[i].trim())&&ls[i].includes('|')){
   const grid=[cells(line)];i++
   while(i<ls.length&&ls[i].includes('|'))grid.push(cells(ls[i++]))
   out+=simpleGrid(manual?grid.map(row=>row.map(cell=>cell.replace(/\x60/g,''))):grid);continue
  }
  if(/^\s*[-*]\s+/.test(line)){out+='<div class="mdBullet">'+format(line.slice(2))+'</div>';continue}
  out+='<p>'+format(line)+'</p>'
 }
 return out+'</div>'
}
function courseLinks(x,i){
 const id=x.id,url=id+'/0/'
 const row=links=>links?'<div class="courseLinks">'+links+'</div>':''
 const link=(route,title)=>go(url+route,esc(title),'outline')
 if(id==='memory'){
  if(i>=2)return row(answerLinks(i))
  const files=[[0,3],[42,43,44]]
  return row(files[i].map(k=>link('file'+k,DATA.assets[k][0].replace('作业答案/sample_output/compare_tool_vs_rule/','教师实验 · ').replace('作业答案/skills/daily_ai_digest/','日报 · '))).join(''))
 }
 if(x.course==null)return ''
 const lesson=readSection('lessons')[x.course],cases=DATA.cases[id]
 if(i===0){
  if(!x.course)return row(link('case8',cases[8][0])+link('case9',cases[9][0]))
  return row(lesson.doc.length?link('d0','展开课文 · '+lesson.doc.length+' 节 →'):'')
 }
 if(i!==1)return ''
 const ref=(k,name)=>link('case'+k,name||cases[k][0])
 let links=''
 if(id==='a0')links=ref(0,'八组练习 · 逐题看脚本')+link('f14','购物车 · 定位库存问题')
 else if(id==='a12')links=ref(0,'10 题搜索记录')+ref(1,'第 9 题 · 引用错在哪')+ref(3,'多跳题与对照组')+ref(5,'20 道年报题')+ref(7,'图查询')
 else links=cases.map((item,k)=>ref(k)).join('')
 if(lesson.hw.length)links+=link('h0','作业详解 · '+lesson.hw.length+' 节 →')
 return row(links)
}
function aiTerms(x){
 if(x.course==null)return ''
 const list=readSection('aux')[10].filter(([i])=>Number(i)===x.course)
 if(!list.length)return ''
 return '<details class="terms"><summary>本课术语 · '+list.length+'</summary><dl>'+list.map(([,t,b])=>'<dt>'+esc(t)+'</dt><dd>'+esc(b)+'</dd>').join('')+'</dl></details>'
}
function memoryBar(material){
 return '<div class="courseBar">'+[['file0','课件'],['file42','作业'],['file43','脚本'],['2','作业答案详解'],['file46','对照报告']].map(([key,t])=>go('memory/0/'+key,t,'outline'+(key===material?.key?' on':''))).join('')+op('answers','答案资料')+op('assets','全部资料')+'</div>'
}

function showManual(){
 const chapters=DATA.manual.split(/^## /m).slice(1).map(section=>{
  const i=section.indexOf('\n')
  return [section.slice(0,i).trim(),section.slice(i+1)]
 })
 modal('DevBase 使用手册','<div class="manual"><div class="manualNav">'+op('settings','← 设置与备份')+chapters.map(([name],i)=>'<button data-chapter="'+i+'">'+esc(name)+'</button>').join('')+'</div><article id="manualBody"></article></div>')
 const root=$('#manualBody'),buttons=$$('.manualNav [data-chapter]')
 const show=i=>{
  const [title,body]=chapters[i]
  root.innerHTML='<h2>'+esc(title)+'</h2>'+readMarkdown(body,true)+
   (i+1<chapters.length?'<button class="outline nextHelp" data-chapter="'+(i+1)+'">下一节　'+esc(chapters[i+1][0])+' →</button>':'')
  for(const el of buttons)el.setAttribute('aria-current',+el.dataset.chapter===i?'page':'false')
  root.scrollTop=0
 }
 $('.manual').onclick=e=>{
  const b=e.target.closest('[data-chapter]')
  if(b)show(+b.dataset.chapter)
 }
 show(0)
}
