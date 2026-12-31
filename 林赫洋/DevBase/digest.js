// 第 11 周。只重放打包时核对过的样例，不执行答案脚本。
addBoard('triggers','同样 20 句话，换一套触发规则',{start:{pick:2},draw(s){
 const {tests,checks}=DATA.answer11,c=checks[s.pick]
 let g=''
 for(const [row,positive] of [true,false].entries()){
  const y=19+row*53
  g+=label(14,y+22,positive?'应该启动':'不该启动','ink',15,600,'start')
  tests.filter(t=>t[2]===String(positive?'True':'False')).forEach(([id],j)=>{
   const x=100+49*j,err=(positive?c.fn_ids:c.fp_ids).includes(id)
   g+=rect(x,y,43,34,err?'rose':positive?'pale':'bg',5,err?'red':'line')+label(x+21.5,y+22,id,err?'red':positive?'teal':'dim',14,600)
  })
 }
 g+=label(300,142,'命中 '+c.tp+'　　误触 '+c.fp+'　　漏触 '+c.fn+'　　正确跳过 '+c.tn,'ink',16,600)
 g+=caption(300,173,'精确率 '+c.precision+'%　　 召回率 '+c.recall+'%　　 F1 '+c.f1+'%','teal')
 const id=['N1','P10','P7'][s.pick],q=tests.find(t=>t[0]===id)[1]
 return {shape:drawSvg(189,g,c.label+'。错误项 '+[...c.fp_ids,...c.fn_ids].join('、')),key:id+' · '+q,
 say:['只匹配到 AI 就启动，连发音问题也被误判。红框标出判断错误的句子。','“Ai 圈”中有空格，大小写也不同。换到 C3，看 P10 能否恢复。','P10 已恢复。P7 和 P8 仍然漏掉，换一个说法就可能没有触发词。'][s.pick],
 controls:choices(['C1 宽泛词','C2 精选词','C3 精选词＋归一化'],s.pick)}
}})
addBoard('digest','追踪一批新闻，看看哪一步会写入记忆',{pages:5,start:{pick:0},draw(s,i){
 const failed=!!s.pick&&i===4
 const values=[239,228,40,17,failed?0:17],names=['抓取','合并后','入选候选','写成日报','新增已推']
 let g=repeat(5,j=>{
  const x=8+j*120,c=j===i?failed?'red':'teal':j<i?'ink':'dim'
  return rect(x,22,102,83,j===i?failed?'rose':'pale':'paper',7,j===i?c:'line')+caption(x+51,48,names[j],c)+label(x+51,86,j<=i?values[j]:'?',c,26,650)+(j?arrow(x-14,65,x-3,65,j<=i?c:'line'):'')
 })
 const status=['arXiv 120　＋　Hugging Face 35　＋　Hacker News 84','相同论文编号合并，减少 11 条重复记录','保留前 40 条　·　先预览 25 条，再看剩余 15 条','今日重点 5 条　＋　分方向速览 12 条','审计通过　→　只登记日报中的 17 条'][i]
 g+=label(300,145,failed?'假设审计失败　→　停止写回，保留原有记录':status,failed?'red':'ink',15,600)
 return {shape:drawSvg(168,g,failed?'审计失败时新增 0 条':status),key:(i+1)+' / 5',
 say:failed?'假设有一个网址查不到出处。先修复日报再重审，已推表保持原样。切回通过状态，对比最后一格。':['这次统计 36 小时内的三个来源。来自两个网站的同一篇论文，此时可能占两条。','Agent-Venus 从两条合成一条。原链接都保留，以后才能验明出处。','本次没有已推或屏蔽项。按偏好和热度排完序，只把前 40 条交给下一步。','选中 17 条只说明草稿已经写好。若这一步就登记，错误的草稿也会影响下一天。','只有这时才更新跨天记忆。试一下审计失败，观察哪一格变化。'][i],
 controls:choices(['重放通过记录','假设审计失败'],s.pick)}
},onPick(s){s.page=4}})
addBoard('routing','同一个问题，两条调用路径',{start:{pick:2},draw(s){
 const id='L'+(s.pick+1),rows=['tool','rule'].map(m=>DATA.answer11.cases.find(r=>r.id===id&&r.mode===m))
 let g=label(300,24,rows[0].question,'ink',16,650)
 const centers=[53,170,285,414,548]
 g+=['路径','技能正文','时间窗口','抓取 → 候选 → 已推','执行审计'].map((v,j)=>caption(centers[j],60,v)).join('')
 rows.forEach((r,i)=>{
  let y=72+i*52,miss=r.how_loaded==='none'
  g+=rect(7,y,586,44,miss?'rose':i?'bg':'pale')
  g+=[r.mode,{none:'未加载',read_skill_tool:'模型读取',rule_inject:'规则注入'}[r.how_loaded],r.hours+' 小时',[r.start,r.pool,r.marked].join(' → '),r.did_audit?'是':'否'].map((v,j)=>label(centers[j],y+28,v,miss&&[1,2].includes(j)?'red':'ink',15,600)).join('')
 })
 return {shape:drawSvg(180,g,rows[0].question+'。模型路径 '+rows[0].hours+' 小时，规则路径 '+rows[1].hours+' 小时。'),key:id,
 say:['两边都读到了技能，来源和结果条数相同。还要逐条比较入选内容才知道是否完全一致。','“AI 圈”有空格，归一化后规则也能命中。对照上面的 C2 和 C3。','规则没有注入正文，仍生成了日报。看时间窗口，36 小时比用户要的少了 12 小时。','两边都选了 36 小时。但“最近几天”有歧义，实际使用时可以先确认范围。'][s.pick],
 controls:choices(['L1 今日日报','L2 AI 圈','L3 过去两天','L4 最近几天'],s.pick)}
}})
function answerLinks(i){
 const {ids,real:r,cases}=DATA.answer11,ref=t=>ids['skills/daily_ai_digest/references/'+t+'.md']
 const links={
  2:[[45,'答案说明'],[47,'技能正文'],[53,'读索引','78-111'],[ref('taste_profile'),'偏好'],[ref('digest_template'),'日报模板'],[ref('sources'),'信源']],
  3:[[53,'触发词匹配','125-139'],[49,'测试问题与计分','112-164'],[46,'对照报告']],
  4:[[r.raw,'原始 239 条'],[r.pool,'候选 40 条'],[r.digest,'最终日报'],[r.state,'已推 17 条'],[56,'统一编号','123-128'],[55,'排除已推','321-339'],[55,'分页参数','439-450']],
  5:[[r.trace,'完整轨迹'],[51,'工具执行','207-229'],[54,'审计条件','236-259'],[58,'写回前复查','42-65'],[48,'写回限制','270-281']],
  6:[[ids['sample_output/compare_tool_vs_rule/compare_live.json'],'实验记录'],[51,'加载路径','132-150'],[49,'同题实验','217-239'],...cases.filter(x=>x.id==='L3').map(x=>[x.files.pool,'L3 '+x.mode+' 参数'])],
  7:[[52,'离线自检'],[ids['examples/mock_feeds.json'],'模拟信源'],[43,'你的问手册脚本']]
 }
 return (links[i]||[]).map(([k,t,l])=>go('memory/0/file'+k+(l?'/L'+l:''),esc(t),'outline')).join('')+(i===7?go('memory/2','课程自测','outline'):'')
}

function answerSection(name){
 if(/compare_live_runs|compare_live\.json|compare_report/.test(name))return 6
 if(/offline_selfcheck|mock_feeds|requirements/.test(name))return 7
 if(/compare_loading/.test(name))return 3
 if(/audit_digest|mark_published|agent_tools|traj_/.test(name))return 5
 if(/real_live_digest|curate_candidates|fetch_feeds|digest_utils|seen_items/.test(name))return 4
 return 2
}
function answerDirectory(filter){
 const sections=new Map()
 for(const [name,i] of Object.entries(DATA.answer11.ids)){
  const match=name.match(/compare_live_runs\/(L[1-4])_(tool|rule)\//)
  const group=match?'同题实验 · '+match[1]:name.endsWith('.py')?'脚本':name.includes('real_live_digest')?'真实抓取 · 12 月 24 日':name.includes('compare_tool_vs_rule')?'对照报告':'说明与配置'
  const title=(match?match[2]+' · ':'')+name.split('/').pop()
  const type=/^raw_|^candidates_|^digest_.*\.md|^seen_items|^traj_/.exec(name.split('/').pop())?.[0]
  const label=type?.startsWith('digest_2026')?'日报':({'raw_':'原始数据','candidates_':'候选池','seen_items':'已推记录','traj_':'调用轨迹'})[type]||''
  if(!sections.has(group))sections.set(group,[])
  const lookupText=/^L[1-4]_(tool|rule)$/i.test(filter)?name:group+' '+label+' '+name+' '+DATA.assets[i][1]
  if(lookupText.toLowerCase().includes(filter.toLowerCase()))sections.get(group).push(op('file:'+i,esc((label?label+'　':'')+title),'result'))
 }
 return Array.from(sections,([g,items])=>items.length?'<h3>'+esc(g)+'</h3>'+items.join(''):'').join('')||'<p>没有匹配的资料。</p>'
}

function answerPreview(i,v){
 const {real:r,cases}=DATA.answer11
 const sample=cases.find(c=>c.files.pool===i)
 if(!sample&&!Object.values(r).includes(i))return ''
 const data=JSON.parse(v),items=data.items
 const line=(k,t)=>'<tr><th>'+esc(k)+'</th><td>'+esc(t)+'</td></tr>'
 let rows='',title='跟踪论文 2612.39625'
 if(i===r.raw){
  rows=[37,141].map(j=>line('第 '+(j+1)+' 条 · '+items[j].source,items[j].url)).join('')+line('第 142 条的 hf_page',items[141].extra.hf_page)
 }else if(i===r.pool||i===r.first){
  rows=line('第 1 条',items[0].canonical_key+'　来源 '+items[0].sources.join('、'))+line('保留的地址',items[0].all_urls.join('　'))+line('第 8 条 · 对照',items[7].canonical_key+'　进入候选，但未写入已推记录')
 }else if(i===r.state){
  rows=line('2612.39625',items['arxiv:2612.39625'].last_pushed_date+' 已推送')+line('2612.39379',items['arxiv:2612.39379']?'已推送':'未登记')
 }else if(i===r.trace){
  title='从失败到写回'
  rows=data.steps.slice(7).map(t=>line('第 '+t.step+' 轮', (t.args?.script_name||t.tool)+'　'+(t.error||'成功'))).join('')
 }else if(sample){
  title=sample.id+' · '+sample.mode
  rows=line('原问题',sample.question)+line('meta.hours',data.meta.hours+' 小时')+line('候选条数',items.length)
 }
 return '<h3>'+esc(title)+'</h3><div class="tbl"><table>'+rows+'</table></div><h3>完整记录</h3>'
}
