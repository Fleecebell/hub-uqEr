// 从内置课程提取动态生成的作业讲解。只读本地资料、阻止网络请求。
const {chromium}=require('playwright')
const {resolve}=require('path')
const {execFileSync}=require('node:child_process')
const fs=require('fs')
const assert=require('node:assert/strict')
;(async()=>{
 const b=await chromium.launch({headless:true,channel:'chrome'})
 try{
  const p=await b.newPage({offline:true})
  const course=execFileSync(process.env.PYTHON||'python',['-B',resolve(__dirname,'read.py'),'--reader'],{encoding:'utf8',maxBuffer:16*1024*1024,windowsHide:true})
  await p.route('**/*',r=>r.abort())
  await p.setContent(course)
  const cases=await p.evaluate(()=>{
   const result={}
   for(let i=0;i<13;i++){
    k=i
    const root=document.createElement('div')
    root.innerHTML=work(db[k])+(!i?theory(db[0]):'')
    result['a'+i]=Array.from(root.querySelectorAll('.chapter'))
     .filter(n=>!/^(h\d+|task|first)$/.test(n.id)).map(n=>{
      const h=n.dataset.title
      n.querySelector('h2')?.remove()
      n.querySelectorAll('svg,script,style,iframe,object,img[src]').forEach(el=>el.remove())
      return [h,n.innerHTML,n.id]
     })
   }
   return result
  })
  assert.equal(cases.a0.length,10)
  assert.equal(cases.a12[1][2],'evidence')
  const data=JSON.stringify(cases,null,1)
  assert(!/sk-[a-z0-9_-]{14,}/i.test(data))
  fs.writeFileSync(resolve(__dirname,'course-details.json'),data+'\n','utf8')
  console.log(Object.values(cases).flat().length,'个内置课程补充章节')
 }finally{await b.close()}
})().catch(e=>{console.error(e.message.slice(0,210));process.exitCode=1})
