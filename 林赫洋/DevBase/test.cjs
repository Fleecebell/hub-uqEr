const {chromium}=require('playwright'),path=require('path'),os=require('os'),assert=require('node:assert/strict'),url=require('url')
;(async()=>{
let b=await chromium.launch({headless:true,channel:'chrome'})
try{
let p=await b.newPage({viewport:{width:1440,height:925}}),errors=[]
p.setDefaultTimeout(4600)
p.setDefaultNavigationTimeout(25000)
p.on('pageerror',e=>{errors.push(e.message.slice(0,120));console.log('ERROR',errors.at(-1))})
let shot=n=>p.screenshot({path:path.join(os.tmpdir(),'devbase-'+n+'.png')})
const click=async s=>p.locator(s).first().click()
const run=async f=>p.evaluate(f)
let site=process.env.DEVBASE_TEST_URL||'http://127.0.0.1:18631/'
await p.goto(site);await p.waitForTimeout(200)
await shot('home')
console.log(await run(()=>[document.title,articles.length,index.length,ready]))
console.log(await run(()=>['背包满了怎么办','怎样关闭 Debug.Log','FSM 怎么切换状态','比较 BFS 和 A*','A*','GC','装箱','订阅','三次握手','交叉熵','对象池','我之前学过一个可以避免频繁创建子弹的设计模式，在哪','背包怎么交换物品','Canvas','Unity 中为什么频繁使用 Instantiate 和 Destroy 会造成卡顿？'].map(q=>[q,...lookup(q).slice(0,2).map(x=>x.route+' '+x.title.slice(0,16))])))
await click('[data-act=take]');console.log(await p.innerText('.readout'))
await click('[data-act=jump]');await shot('code')
await click('[data-do=memo]');await p.fill('#draft','ABC test');await click('[data-do=savememo]')
await click('#searchOpen');await p.fill('#query','A*');await p.keyboard.press('Enter');await p.waitForTimeout(150);await shot('grid')
await click('[data-do=ask]');await p.fill('#prompt','怎么关闭日志');await click('#send');await shot('chat')
await click('[data-do=askclose]')
const layoutFailures=await run(()=>{
let fails=[]
for(const x of articles)for(let m of [0,1,2]){
 history.replaceState(null,'','#'+x.id+'/'+m);render()
 if(document.documentElement.scrollWidth>innerWidth||document.querySelector('h1').textContent!==x.t)fails.push([x.id,m,document.documentElement.scrollWidth])
 document.querySelectorAll('.lab button').forEach(btn=>{if(btn.dataset.act!='play'&&btn.dataset.act!='run'&&btn.dataset.act!=='askpoint')btn.click()})
}
return fails
})
assert.deepEqual(layoutFailures,[])
for(const entry of [site,url.pathToFileURL(path.resolve(__dirname,'DevBase.html')).href]){
await p.goto(entry+'#a10/0');await p.waitForTimeout(300)
await click('[data-do="read:10/0"]');await p.frameLocator('#legacy').locator('#tabs a[href="#10/2"]').click()
let frame=p.frameLocator('#legacy');await frame.locator('#trace3').waitFor()
console.log('legacy',await frame.locator('h1').first().innerText())
await frame.locator('#tabs a[href="#10/3"]').click()
await frame.locator('#q2 summary').click();await frame.locator('#q2 [data-pin]').click()
await p.waitForTimeout(130);console.log('bridge',await run(()=>state.pin))
assert.equal(await run(()=>state.pin['a10-2']),1)
await frame.locator('#howto').click()
await p.locator('#legacy').waitFor({state:'detached'})
await click('[data-do="read:10/0"]');await p.frameLocator('#legacy').locator('#tabs a[href="#10/4"]').click();await frame.locator('#slide12').waitFor();const raw=await frame.locator('#originals a').first().getAttribute('href')
console.log('raw link',raw)
if(entry.startsWith('file:')){
 assert.equal(url.fileURLToPath(raw),path.resolve(__dirname,'../posts/10-文本匹配.docx'))
 assert.ok(require('node:fs').existsSync(url.fileURLToPath(raw)))
}else{
 assert.ok(raw.startsWith(site+'posts/'))
 assert.equal((await p.request.get(raw)).status(),200)
}
await click('#dlg .exit')
await click('[data-go=memory]');await click('[data-do=assets]');await click('[data-do="file:1"]')
await p.locator('#material[data-key="file1"]').waitFor()
}
let links=await run(()=>DATA.toc.map(([id,route])=>route.replace(/\/case(\d+)$/,(_,k)=>'/'+DATA.cases[id][k][2])))

await goLegacy()
async function goLegacy(){
 await p.evaluate(()=>reader('4/4'))
 let fr=p.frameLocator('#legacy')
 await fr.locator('#slide33').waitFor()
 let result=await fr.locator('body').evaluate((_,routes)=>{
  const errors=[]
  for(const r of [...new Set(routes.map(x=>x.split('/').slice(0,2).join('/')))]){
    location.hash=r;render()
    for(const s of routes.filter(x=>x.startsWith(r+'/')))if(!document.getElementById(s.split('/')[2]))errors.push(s)
  }
  return errors
 },links)
 console.log('missing legacy targets',result.length,result.slice(0,6));assert.equal(result.length,0)
}
console.log('errors',errors);assert.equal(errors.length,0)
} finally{await b.close()}
})().catch(e=>{console.log(e.message.slice(0,500),e.stack.slice(-240));process.exitCode=1})
