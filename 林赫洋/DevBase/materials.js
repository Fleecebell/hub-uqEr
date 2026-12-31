// 搜索、问答引用和课程入口共用主页面的 hash。保留 kind 以区分原笔记与校读。
function destination(x){
 if(x.kind==='go')return x.route
 if(x.a.d!=='ai')return ''
 const key=x.kind==='read'?x.route.split('/')[2]:x.kind==='file'?'file'+x.route:'note'+x.route
 return x.a.id+'/0/'+key
}
const readerData={}
const hostMedia=document.documentElement.dataset.media==='local'
function readSection(name){
 return readerData[name]??=JSON.parse(READER.slice(...DATA.spans[name]))
}
const materialNames={d:'课文',h:'作业详解',case:'练习与结果',f:'脚本',slide:'课件',trace:'脚本导读',file:'课程资料',note:'原笔记'}
function courseBar(article,active){
 const c=readSection('lessons')[article.course]
 const items=[['d',c.doc],['case',DATA.cases[article.id]],['h',c.hw],['f',c.scripts],['slide',c.pages]]
 return '<div class="courseBar">'+items.filter(([,list])=>list.length).map(([k])=>
  go(article.id+'/0/'+k+'0',materialNames[k],active===k?'outline on':'outline')
 ).join('')+go(article.id+'/2','自测','outline')+op('read:'+article.course+'/0','课程与互动实验 ↗')+'</div>'
}
function materialFor(article,key){
 if(article.d!=='ai'||!key)return
 const m=/^(d|h|case|f|slide|trace|file|note)(\d+)$/.exec(key)
 if(!m)return
 const [,k,num]=m,i=Number(num),c=article.course!=null?readSection('lessons')[article.course]:null
 const list={case:DATA.cases[article.id],d:c?.doc,h:c?.hw,f:c?.scripts,slide:c?.pages,trace:c?.trace,
  file:article.id==='memory'?DATA.assets:null,note:article.notes.includes(i)?DATA.note:null}[k]
 if(!list?.[i])return
 return {k,i,c,list,item:list[i],key}
}
function imageButton(id){
 return '<button class="pic" data-do="zoom:'+esc(id)+'" title="点击放大"><img data-img="'+esc(id)+'" alt="课件配图" loading="lazy"></button>'
}
// 内置课程的课文和作业由排版标签、表格及本地图片标识组成。
function lessonBody(html,article){
 const box=document.createElement('template')
 box.innerHTML=html
 for(const el of box.content.querySelectorAll('*')){
  if(!/^(P|H[1-6]|PRE|DIV|TABLE|THEAD|TBODY|TR|TD|TH|BUTTON|IMG|DETAILS|SUMMARY|BR|CODE|STRONG|EM|SMALL|B|I|UL|OL|LI|SPAN|BLOCKQUOTE)$/.test(el.tagName)){el.remove();continue}
  const file=el.tagName==='BUTTON'&&el.dataset.script
  for(const name of el.getAttributeNames())if(!['data-img','data-pic','alt','title','loading','colspan','rowspan','class'].includes(name))el.removeAttribute(name)
  if(el.dataset.pic)el.dataset.do='zoom:'+el.dataset.pic
  if(file&&/^\d+$/.test(file))el.dataset.go=article.id+'/0/f'+file
 }
 return box.innerHTML
}
function materialTitle(k,x,j){
 if(k==='slide')return 'P.'+(j+1)+'　'+((x[0][1]||x[0][0]||'课件配图').slice(0,62))
 if(k==='trace')return x[3]
 if(k==='f')return x.path
 return x[0]
}
function materialHTML(article,{k,i,c,list,item,key}){
 const path=article.id+'/0/',total=list.length
 const answer=k==='file'&&item[0].startsWith('作业答案/'),back=path+(answer?answerSection(item[0]):0)
 let nav=go(back,answer?'返回答案详解':'返回讲解','outline'),title=materialTitle(k,item,i),body=''
 if(k!=='note'){
  nav+='<span>'+materialNames[k]+'　'+(i+1)+' / '+total+'</span>'
  if(i)nav+=go(path+k+(i-1),'上一'+(k==='slide'?'页':'项'),'outline')
  nav+='<select id="materialList" aria-label="选择'+materialNames[k]+'">'+list.map((v,j)=>
   '<option value="'+path+k+j+'" '+(j===i?'selected':'')+'>'+esc(materialTitle(k,v,j))+'</option>').join('')+'</select>'
  if(i+1<total)nav+=go(path+k+(i+1),'下一'+(k==='slide'?'页':'项'),'outline')
 }
 if(k==='d'||k==='h'||k==='case')body=lessonBody(item[1],article)
 if(k==='case'&&item[2]==='curve')body=block(['lab','trainloss'])+body
 if(k==='file'||k==='note')body=k==='file'&&item[0].startsWith('课件 · P.')?slidePage('a13',i,item[1].split('\n'),[],[]):sourceBody(i,k==='note')
 if(k==='f')body=(item.desc?'<p>'+esc(item.desc)+'</p>':'')+block(['code',item.path.split('/').pop(),item.code,1])
 if(k==='trace'){
  const [f,lo,hi,,tip]=item,script=c.scripts[f]
  body='<p>'+esc(tip)+'</p>'+block(['code',script.path,script.code.split('\n').slice(lo-1,hi).join('\n'),lo])+go(path+'f'+f+'/L'+lo+'-'+hi,'查看完整脚本 · 定位第 '+lo+'–'+hi+' 行','outline')
 }
 if(k==='slide'){
  const [lines,notes,pics]=item
  body=slidePage(article.id,i,lines,notes,pics)
 }
 if(k!=='note'&&i+1<total)body+='<div class="nextSource">'+go(back,answer?'← 返回答案详解':'← 回到讲解')+go(path+k+(i+1),'下一'+(k==='slide'?'页':'项')+'　'+esc(materialTitle(k,list[i+1],i+1).slice(0,30))+' →')+'</div>'
 return '<section id="material" data-key="'+key+'"><div class="materialNav">'+nav+'</div><h2>'+esc(title)+'</h2>'+body+'</section>'
}
function originalImage(id){return hostMedia?new URL('/media/original-'+encodeURIComponent(id),location.href).href:document.getElementById('original-'+id)?.textContent||''}
function bindMaterial(){
 for(const el of $$('#material img[data-preview]:not([src])')){const src=previewSrc(el.dataset.preview);if(src)el.src=src}
 const select=$('#materialList')
 if(select)select.onchange=()=>openRoute(select.value)
 for(const el of $$('#material img[data-img]:not([src])')){
  const src=originalImage(el.dataset.img)
  if(src)el.src=src
 }
}

// 脚本正文只读。保存的是原文件中的行号，允许从导读、问答和浏览器历史回到同一段。
function sourceScript(mat){
 if(!mat)return
 if(mat.k==='f')return mat.item
 if(mat.k==='file'&&mat.item[0].endsWith('.py')){
  const [path,code]=mat.item
  return {path,code}
 }
}
function lineIndex(mat){
 const file=sourceScript(mat)
 if(!file)return []
 const defs=file.defs||file.code.split('\n').flatMap((l,i)=>{
  const m=/^\s*(?:async\s+)?(?:def|class)\s+([\w\u3400-\u9fff]+)/.exec(l)
  return m?[[i+1,m[1],'']]:[]
 })
 const head=defs.map(([lo,name,tip])=>({lo,hi:lo,name,tip,key:'L'+lo}))
 const walk=mat.c?.trace.flatMap(([f,lo,hi,name,tip],i)=>f===mat.i?[{lo,hi,name,tip,key:'L'+lo+'-'+hi,trace:i}]:[])||[]
 return [...walk,...head]
}
function scriptAddress(route){
 if(typeof route!=='string')return
 const m=/^([a-zA-Z0-9]+)\/0\/(f(?:ile)?\d+)\/L([1-9]\d{0,4})(?:-([1-9]\d{0,4}))?$/.exec(route)
 if(!m||!Object.hasOwn(db,m[1]))return
 const topic=db[m[1]],file=sourceScript(materialFor(topic,m[2]))
 if(!file)return
 const lo=+m[3],hi=+(m[4]||m[3]),lines=file.code.split('\n')
 if(hi<lo||hi>lines.length||hi-lo>79)return
 const title=file.path.split('/').pop()+' · L'+lo+(hi>lo?'–'+hi:'')
 let end=hi
 if(!m[4]){
  for(let j=lo;j<Math.min(lines.length,lo+12);j++){
   if(/^\s*(?:async\s+)?(?:def|class)\s+/.test(lines[j]))break
   end++
  }
 }
 return {kind:'go',a:topic,title,body:lines.slice(lo-1,end).map((s,i)=>'L'+(lo+i)+' '+s).join('\n'),route,lo,hi}
}
function bindScriptOutline(mat){
 const file=sourceScript(mat)
 if(!file)return
 const code=$('#material .code')
 if(!code)return
 const menu=lineIndex(mat)
 const panel=document.createElement('div')
 panel.className='scriptNav'
 const option=v=>'<option value="'+v.key+'">'+(v.trace!=null?'导读　':'')+v.key+'　'+esc(v.name)+'</option>'
 panel.innerHTML='<div class="scriptBar"><select aria-label="按导读、类或函数定位脚本" id="scriptNames"><option value="">跳到函数或类　·　'+menu.length+' 处</option>'+menu.map(option).join('')+'</select><button type="button" class="scriptTop">回到开头</button></div><div class="lineTip" hidden></div>'
 const addr=scriptAddress(location.hash.slice(1))
 const select=panel.querySelector('select'),tip=panel.querySelector('.lineTip')
 if(!menu.length)select.hidden=true
 const lines=[...code.querySelectorAll('pre>code')]
 const pre=code.querySelector('pre')
 function locate(range,update=true,scroll=true){
  const key=range?'L'+range.lo+(range.hi===range.lo?'':'-'+range.hi):''
  const v=menu.find(item=>item.key===key),same=menu.find(item=>item.lo===range?.lo)
  select.value=v?.key||same?.key||''
  let caption=range?('第 '+range.lo+(range.lo===range.hi?'':'–'+range.hi)+' 行'):''
  if(v?.tip)caption+='　'+v.tip
  tip.hidden=!range
  tip.innerHTML=esc(caption)+(v?.trace!=null?go(a.id+'/0/trace'+v.trace,'回看这段导读 ↗'):'')
  panel.hidden=!menu.length&&!range
  const anchor=key?currentKey+'/'+key:currentKey
  if(range)code.dataset.source=anchor
  else delete code.dataset.source
  if(update)history.replaceState(null,'','#'+anchor)
  if(!scroll)return
  if(typeof CSS!=='undefined'&&CSS.highlights)CSS.highlights.delete('findText')
  for(const el of lines)el.classList.toggle('hi',!!range&&+el.dataset.n>=range.lo&&+el.dataset.n<=range.hi)
  const line=range&&lines[range.lo-1]
  pre.scrollLeft=0
  pre.scrollTop=line?Math.max(0,line.getBoundingClientRect().top-pre.getBoundingClientRect().top+pre.scrollTop-54):0
  panel.scrollIntoView({block:'start'})
 }
 code.before(panel)
 panel.hidden=!menu.length
 select.onchange=()=>locate(menu.find(v=>v.key===select.value))
 panel.querySelector('.scriptTop').onclick=()=>locate(null)
 code.markSearch=n=>locate({lo:n,hi:n},false,false)
 if(addr)locate(addr,false)
}
function currentSource(){
 const el=$('#material .code[data-source]')
 if(!el)return ''
 const box=el.querySelector('pre').getBoundingClientRect()
 const line=el.querySelector('code.hi')?.getBoundingClientRect()
 return line&&line.bottom>=Math.max(66,box.top)&&line.top<=Math.min(innerHeight,box.bottom)?el.dataset.source:''
}
