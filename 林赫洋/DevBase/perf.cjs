const {chromium}=require('playwright'),path=require('path'),url=require('url')
;(async()=>{
 const b=await chromium.launch({headless:true,channel:'chrome'})
 try{
  const p=await b.newPage()
  p.on('pageerror',e=>console.log(e.message.slice(0,95)))
  for(const site of [process.env.DEVBASE_TEST_URL,url.pathToFileURL(path.resolve(__dirname,'DevBase.html')).href].filter(Boolean)){
   const start=Date.now()
   await p.goto(site,{waitUntil:'commit',timeout:25000})
   const n=Date.now()
   await p.locator('h1').first().waitFor({timeout:25000})
   const title=Date.now()-start
   await p.waitForLoadState('load',{timeout:25000})
   const data=await p.evaluate(()=>{
    const nav=performance.getEntriesByType('navigation')[0]
    return Object.fromEntries(['fetchStart','connectStart','requestStart','responseStart','responseEnd'].map(k=>[k,Math.round(nav[k])]))
   })
   console.log('ms / '+site.split(':')[0],{load:Date.now()-start,commit:n-start,visible:title,...data})
  }
 }finally{await b.close()}
})().catch(e=>{console.log(String(e).slice(0,225));process.exitCode=1})
