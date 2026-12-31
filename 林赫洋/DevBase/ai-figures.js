// 用和讲义、复述题相同的输入做小实验。例子和真实作业记录分开标注。
const roundTo=(x,n=3)=>String(Number(x.toFixed(n)))
const percentOf=(a,b)=>b?roundTo(100*a/b,1)+'%':'无预测'
addBoard('matrix','100 封来信里，拦截器帮倒忙了吗？',{
 start:{tp:4,fp:2,cost:5},
 act(s,k){if(k==='none'){s.tp=0;s.fp=0}else if(k==='all'){s.tp=5;s.fp=95}else if(k==='base'){s.tp=4;s.fp=2}},
 draw(s){
  const {tp,fp,cost}=s,fn=5-tp,tn=95-fp,loss=fn+cost*fp
  let g=caption(206,22,'实际垃圾 · 5')+caption(349,22,'实际正常 · 95')+label(63,71,'拦截')+label(63,139,'放行')
  ;[[tp,'TP','正确拦截',true],[fp,'FP','误拦'],[fn,'FN','漏掉'],[tn,'TN','正确放行',true]].forEach(([v,id,t,yes],i)=>{
   const x=139+i%2*143,y=33+Math.floor(i/2)*68,c=yes?'teal':'red'
   g+=rect(x,y,134,60,yes?'pale':'rose',7)+label(x+67,y+26,v,c,21,680)+caption(x+67,y+48,id+' · '+t,c)
  })
  ;[['准确率',tp+tn,100],['精确率',tp,tp+fp],['召回率',tp,5],['F1',2*tp,2*tp+fp+fn]].forEach(([k,n,d],i)=>{
   const y=45+i*34
   g+=caption(445,y,k,'dim','start')+label(582,y,percentOf(n,d),'ink',16,650,'end')
  })
  g+=path('M16 181H584')+label(20,210,'损失 = 漏掉 '+fn+' × 1  +  误拦 '+fp+' × '+cost,'ink',16,500,'start')+label(575,210,loss+'   /   全放行 5',loss>5?'red':'teal',17,680,'end')
  return {shape:drawSvg(226,g,'拦截和放行组成的混淆矩阵。损失 '+loss+'，全放行损失 5。'),key:loss===5?'与全放行持平':loss<5?'损失减少 '+(5-loss):'损失增加 '+(loss-5),
   say:tp+fp?'精确率看拦下的 '+(tp+fp)+' 封里有几封真的该拦。召回率看 5 封垃圾中抓住几封。把误拦代价调成 1，看看决策会不会变。':'没有邮件被拦，精确率的分母为 0。此时准确率仍有 95%，但没有发现任何垃圾邮件。',
   controls:slideInput('tp','抓住垃圾',tp,0,5,1,' 封')+slideInput('fp','误拦正常',fp,0,95,1,' 封')+slideInput('cost','误拦代价',cost,1,10,1,' 倍')+control('none','全放行')+control('base','作业数据')+control('all','全拦下')}
 }
})
addBoard('gradient','让一个权重往损失更小的方向走',{
 pages:4,start:{pick:0},
 draw(s,p){
  const rates=[.1,.25,.3],rate=rates[s.pick],w1=1+4*rate,l1=(2*w1-3)**2,w=p===3?w1:1,y=2*w
  const X=v=>36+180*(v-.5),Y=l=>177-36*l
  let g=caption(13,18,'L')+path('M36 17V177H402','dim')+path('M216 25V177','line',1.5,'4 5')
  g+=path('M'+repeat(101,i=>X(.5+i*.02)+' '+Y((2*(.5+i*.02)-3)**2)+' '),'blue',2.8)
  for(const v of [.5,1,1.5,2,2.5])g+=caption(X(v),198,v)
  g+=caption(415,198,'w')+caption(216,20,'最小值 w = 1.5','blue')
  g+=dot(X(1),Y(1),6,p===3?'dim':'teal')+label(74,143,'起点','dim',14)
  if(p===1)g+=path('M'+X(.7)+' '+Y(2.2)+' L'+X(1.23)+' '+Y(.08),'red',2.2)
  if(p>=2)g+=arrow(X(1)+9,Y(1),X(w1),Y(l1)-9,'teal',2.5,'5 4')+dot(X(w1),Y(l1),7,'teal','paper',2)
  g+=rect(424,25,164,155,'paper',8,'line')
  ;[['权重 w',w],['预测 2w',y],['损失 L',p===3?l1:1],['梯度',4*(y-3)]].forEach(([n,v],i)=>{
   g+=caption(438,53+i*35,n,'dim','start')+label(572,53+i*35,roundTo(v),'teal',18,640,'end')
  })
  const say=['目标是 3。输入为 2，当前预测为 2，误差为 −1，平方后损失为 1。曲线上横坐标是权重，纵坐标是损失。','红线是起点处的切线，斜率 −4 表示向右微调会降低损失。反向传播算完，权重仍等于 1。','看虚线终点。候选权重 = 1 − '+rate+' × (−4) = '+roundTo(w1)+'。这一步只算提议，右侧仍是更新前的数值。',s.pick===2?'跨过最低点后走得太远，损失反升到 1.96。负梯度给出局部下降方向，步幅还要合适。':s.pick===1?'这道抛物线恰好一步到达最低点，梯度变成 0。真实网络很少能这么选学习率。':'执行更新后预测变成 2.8，损失从 1 变为 0.04。下一步要在新位置重新求梯度。试试把学习率改到 0.30。']
  return {shape:drawSvg(211,g,'平方损失随权重变化。权重 '+roundTo(w)+'，预测 '+roundTo(y)),key:['先预测','再求导','算步幅','更新后'][p],say:say[p],controls:choices(['学习率 0.10','0.25','0.30'],s.pick)}
 }
})
addBoard('entropy','正确类别的概率减半，损失会翻倍吗？',{
 start:{chance:50},
 draw(s){
  const p=s.chance/100,L=-Math.log(p),x=40+315*p,y=168-31*L
  let g=path('M40 16V168H366','dim')+caption(23,21,'L')
  for(const v of [0,1,2,3,4])g+=caption(24,173-31*v,v)+path('M40 '+(168-v*31)+'H356','line',1,'4 4')
  for(const v of [0,.25,.5,.75,1])g+=caption(40+315*v,190,v)
  g+=caption(371,190,'p')+path('M'+repeat(100,i=>(40+315*(i+1)/100)+' '+(168+31*Math.log((i+1)/100))+' '),'blue',2.8)
  g+=path('M40 '+y+' H'+x+' V168','teal',2,'4 4')+dot(x,y,6,'teal','paper')
  g+=label(485,51,'正确类概率 '+s.chance+'%','ink',16,640)+rect(397,67,176,18,'line',4)+rect(397,67,176*p,18,'teal',4)
  g+=caption(485,123,'单条损失 −ln('+p+')')+label(485,159,L.toFixed(3),'teal',27,680)
  return {shape:drawSvg(203,g,'正确类概率为 '+p+'，单条交叉熵为 '+L.toFixed(3)),key:'硬标签、自然对数',say:'概率从 0.50 减半到 0.25，损失增加 ln 2，约 0.693。即使预测的类别对了，只要正确类概率还没到 1，仍有损失。',controls:slideInput('chance','正确类概率',s.chance,1,100,1,'%')}
 }
})
addBoard('mask','填充位为什么会抢走最大值？',{
 start:{pick:0},draw(s){
  const masked=s.pick===1
  let g=caption(15,37,'输入','dim','start')+caption(15,99,'特征','dim','start')
  ;[['你',-2],['UNK',-1],['PAD',0]].forEach(([name,v],i)=>{
   const left=82+i*108,win=i===(masked?1:2),c=masked?'teal':'red'
   g+=nodeTag(left,13,96,38,name,i===1)+rect(left,66,96,55,win?(masked?'pale':'rose'):'paper',6,win?c:'line')
   g+=label(left+48,100,masked&&i===2?'遮去':v,win?c:'ink',18,650)
   g+=caption(left+48,147,['已知字符','未知字符','补齐长度'][i])
  })
  g+=arrow(402,93,460,93)+caption(432,73,'取最大')+nodeTag(472,69,111,48,masked?'−1':'0',masked)
  return {shape:drawSvg(163,g,'对一个通道执行最大池化。'+(masked?'忽略填充后输出 −1':'未掩码，填充 0 胜出')),key:masked?'只忽略 PAD':'直接取最大',
   say:masked?'把无效位设为负无穷再取最大，保留有效的 UNK。整条输入若全是 PAD，要单独给出空输入处理。':'示例中有效位置的特征都是负数。0 虽然只是补齐用的，却比两者都大。切换到“遮住 PAD”再看。',controls:choices(['不过滤','遮住 PAD'],s.pick)}
 }
})
addBoard('causal','要猜第四个字，第三个位置能看哪几格？',{
 start:{pick:0,row:3,tail:0},
 act(s,k){if(k==='tail')s.tail=1-s.tail},
 draw(s){
  const z=[...'今天天'+(s.tail?'空':'气')],r=s.row-1,masked=!s.pick
  let g=caption(179,18,'列 · 被读取的位置')+caption(49,49,'行 · 查询')
  z.forEach((w,i)=>{
   g+=caption(108+54*i,49,w+(i+1))+caption(45,82+i*36,w+(i+1),r===i?'teal':'dim')
   g+=repeat(4,j=>{
    const valid=!masked||j<=i,future=j>i&&valid,chosen=r===i
    const fill=valid?(future?'rose':'pale'):'paper',c=future?'red':'teal',x=84+54*j,y=61+36*i
    return rect(x,y,48,31,fill,4,chosen?(valid?c:'dim'):'line',chosen?2:1)+
     (valid?dot(x+24,y+15.5,chosen?6:3.5,c):path('M'+(x+19)+' '+(y+11)+'l10 10m0 -10l-10 10','dim',1.3))
   })
  })
  g+=rect(329,36,258,158,'paper',8,'line')+caption(350,65,'第 '+s.row+' 行读取','dim','start')
  g+=label(350,103,z.slice(0,masked?s.row:4).join('    '),'teal',22,650,'start')+path('M350 120H565')
  g+=caption(350,153,'预测目标','dim','start')+label(535,155,z[s.row],masked?'blue':'red',23,670)
  return {shape:drawSvg(217,g,'注意力矩阵。圆点可读，叉号不可读。当前预测 '+z[s.row]),key:masked?'只能读到自己':'读到了目标本身',
   say:masked?'按行读，圆点表示能看见，叉号表示被屏蔽。换掉末字，前 3 行的可见输入不变。若是第 3 行，目标会变，预测分布应保持不变。':'红色格子来自未来。训练时偷看正确字会让困惑度异常低。实际续写时，这些字还没有生成。',
   controls:choices(['因果掩码','取消掩码'],s.pick)+control('tail','末字换成「'+(s.tail?'气':'空')+'」')+slideInput('row','查询行',s.row,1,3)}
 }
})
addBoard('labels','问题要读，但要为复述问题给分吗？',{
 start:{pick:0},draw(s){
  const only=!s.pick,words=['问','1+1','答','2','结束']
  let g=caption(16,51,'读到','dim','start')+caption(16,135,'预测','dim','start')+caption(16,182,'计分','dim','start')
  for(let i=0;i<4;i++){
   const x=84+i*126,score=!only||i>=2
   g+=nodeTag(x,25,111,44,words[i],false)
    +arrow(x+55,73,x+55,100,score?'teal':'dim')
    +nodeTag(x,105,111,44,words[i+1],score)
    +caption(x+55,182,score?'算损失':'忽略 −100',score?'teal':'dim')
  }
  return {shape:drawSvg(199,g,'下一 token 的目标已左移，答案在答字后面开始'),key:only?'只对回答计分':'整段计分',
   say:only?'“答”位置的输出负责预测“2”。问题作为上下文保留，忽略的是前两列的目标损失。图中已经完成错位配对，若模型内部会移位就不要再移一次。':'每一列都参与训练，模型还要学习预测题面。比较两种设置时，保持数据、初始模型和评测问题一致。图中把 1+1 简化为一个 token。',
   controls:choices(['只计回答','整段都计'],s.pick)}
 }
})
addBoard('boundary','少取一个字，实体识别怎么扣分？',{
 start:{end:8,pick:0},
 draw(s){
  const words=[...'星河周五收购远山'],role=s.pick?'收购方':'目标方',ok=s.end===8&&!s.pick
  let g=caption(18,53,'原文','dim','start')+caption(18,103,'标准','dim','start')+caption(18,155,'预测','dim','start')
  words.forEach((w,i)=>{
   const x=86+i*61
   g+=caption(x,17,i)+nodeTag(x+2,26,57,42,w)
  })
  g+=caption(574,17,8)
  for(let i=0;i<2;i++){
   const y=79+52*i,c=i&&!ok?'red':'teal',len=i?s.end-6:2
   g+=label(88,y+24,(i?role:'目标方')+'  [6, '+(i?s.end:8)+')','ink',15,600,'start')
   g+=arrow(258,y+18,434,y+18,c,1.8,'4 4')+rect(454,y,61*len-4,38,i&&!ok?'rose':'pale',6,c)
   g+=label(452+61*len/2,y+25,words.slice(6,6+len).join('   '),c,17,670)
  }
  g+=label(300,209,ok?'命中 1   ·   多报 0   ·   漏报 0':'命中 0   ·   多报 1   ·   漏报 1',ok?'teal':'red',17,650)
  return {shape:drawSvg(226,g,'按目标方的角色和区间严格匹配。'+(ok?'预测完全正确':'预测和标准不一致')),
   key:ok?'完全命中':'这一次产生两项错误',say:ok?'这里仅给目标方这个论元打分，其他字段暂不计。把末尾从 8 改成 7，或改动角色，检查严格匹配还成不成立。':'预测出来的那一项没有对应金标，计 1 个 FP。原来应找到的“目标方＝远山”也没被命中，计 1 个 FN。右端点本身不包含在内。',
   controls:choices(['目标方','错标收购方'],s.pick)+slideInput('end','右端点',s.end,7,8)}
 }
})
addBoard('rank','正确答案能被第二轮找回来吗？',{
 start:{k:2},draw(s){
  const names=['下期多久要还','如何还款','可以提前结清吗','借款能否撤销'],r=[.38,.55,.94,.13]
  const order=names.map((_,i)=>i).slice(0,s.k).sort((i,j)=>r[j]-r[i])
  let g=label(16,24,'问题　我能在到期前一次还清吗？','ink',16,620,'start')+caption(125,58,'双塔召回 · 取前 '+s.k+' 条')+caption(462,58,'逐对精排 · 分数示意')
  names.forEach((t,i)=>{
   const y=71+i*37,p=order.indexOf(i),c=i===2?'teal':p<0?'dim':'blue'
   g+=rect(12,y,228,31,p<0?'paper':i===2?'pale':'cold',5,p<0?'line':'none')
   g+=caption(25,y+21,(i+1)+'    '+t,c,'start')
   if(p>=0){
    const v=71+p*37
    g+=path('M243 '+(y+15)+' C295 '+(y+15)+' 286 '+(v+15)+' 345 '+(v+15),c,i===2?3:1.5)
    g+=rect(348,v,239,31,i===2?'pale':'cold',5)
    g+=caption(360,v+21,t,c,'start')+label(573,v+21,r[i].toFixed(2),c,15,650,'end')
   }
  })
  return {shape:drawSvg(225,g,'将双塔排名前 '+s.k+' 个候选交给交叉编码器精排'),key:s.k<3?'第一轮漏掉了正解':'正解重新排到首位',
   say:s.k<3?'这道题关心“提前结清”。相关条目在第 3 名，没进入精排，后面的模型无法补救。把 K 调到 3。':'代价是要计算 '+s.k+' 对文本。扩大候选集只能让正确项有机会入选，排到哪里还取决于第二个模型。这里的分数是教学示例。',controls:slideInput('k','候选 K',s.k,1,4,1,' 条')}
 }
})
addBoard('traceFlow','识别成功之后，系统可以直接采用结果吗？',{
 start:{pick:0},pages:4,
 draw(s,p){
  const trace=readSection('aux')[7].cases[0].result.trace[0],score=trace.result.score,pass=s.pick===0
  const focus=['收到来信','调用识别工具','按阈值判定',pass?'返回语种':'转人工核验']
  let g=''
  focus.forEach((w,i)=>{
   const x=9+i*149
   if(i)g+=arrow(x-24,45,x-4,45,i<=p?'teal':'dim')
   g+=nodeTag(x,22,121,45,w,i===p)
  })
  const cutoff=pass ? .65 : .999
  g+=rect(13,87,574,78,'paper',7,'line')
  const txt=[['任务','只识别语种，暂不翻译'],['工具观察','泰语 th　·　得分 '+score.toFixed(6)],['阈值比较',score.toFixed(6)+(pass?' ≥ ':' < ')+cutoff],[pass?'记录结果':'假设分支',pass?'返回泰语，finish 结束调用':'分数未过线，暂不采信这个标签']][p]
  g+=caption(78,131,txt[0])+label(164,132,txt[1],'ink',17,650,'start')
  return {shape:drawSvg(181,g,'从收到来信到确认语种。当前是'+focus[p]),key:['原任务','真实返回','可靠性判断','停止条件'][p],
   say:['个人作业的“只识别”用例。用户只请求语种，先确定要做的动作和完成条件。','执行 identify_language 后返回标签和得分。模型提出调用、工具真实执行、得到观察，是不同的事。','这次分数接近 1。阈值是接受决策的条件，分数本身不能当作已校准的正确概率。',pass?'记录里下一步就是 finish。这里检验的是调用轨迹，不能用这 1 封信推断整套分类准确率。':'这是假设提高阈值后的处置方式。原轨迹使用 0.65，实际通过了。'][p],
   controls:choices(['原阈值 0.65','假设 0.999'],s.pick)}
 }
})
addBoard('evidence','第 9 题，年份相同就算找对证据了吗？',{
 pages:3,start:{},
 draw(s,p){
  const g=rect(11,8,578,49,'cold',6)+label(300,39,'题目要的是论文首次提交到 arXiv 的年份','blue',17,650)
   +arrow(300,61,300,78)+rect(11,86,578,51,p===2?'pale':p?'rose':'paper',6,p===2?'teal':p?'red':'line')
   +label(32,118,['检索返回的第 3 条摘要','第 38 届机器学习大会（PMLR 139）','应改查 arXiv:2103.00020 的 v1 提交记录'][p],p===2?'teal':p?'red':'ink',16,600,'start')
   +label(550,119,'2021','ink',19,700,'end')
   +caption(23,175,'数字与金标一致','dim','start')+label(193,175,'是','teal',16,650)
   +caption(279,175,'引用支持题设事件','dim','start')+label(561,175,['待核查','否','需查原始记录'][p],p===1?'red':'teal',16,650,'end')
  return {shape:drawSvg(193,g,'比较首次提交年份和会议年份，区分答案命中与证据充分'),key:['先看命中','再对事件','修正检索'][p],
   say:['个人实验里，Top 3 读到了 2021，金标也是 2021。暂时别打满分，先找出摘要里的年份在修饰什么。','会议召开和预印本首次上传是两个事件。恰好同年也不能据此证明首次提交。只检查答案是否出现在摘要里会漏掉这个问题。','应按论文完整标题找到原始记录，再看提交历史第一版。换成会议比首稿晚一年的论文做反例，检验系统能否拒绝错误依据。'][p]}
 }
})
addBoard('memory','十轮对话，按需加载能省下多少上下文？',{
 start:{hits:1},draw(s){
  const fixed=1730,m=5988*s.hits,all=80960,used=fixed+m,delta=all-used
  const bar=(y,t,v,base,n,c)=>caption(18,y,t,'dim','start')+label(578,y,v.toLocaleString('en-US')+' tokens','ink',16,650,'end')+rect(18,y+11,560,21,'line',4)+rect(18,y+11,560*base/all,21,'blue',4)+rect(18+560*base/all,y+11,560*n/all,21,c,3)
  const g=bar(23,'每轮附上全部文档',all,fixed,all-fixed,'dim')+bar(98,'常驻索引，命中时读正文和两份参考',used,fixed,m,'teal')+
   dot(23,165,5,'blue')+caption(34,170,'常驻 '+fixed,'dim','start')+dot(156,165,5,'teal')+caption(167,170,'按需 '+m,'dim','start')+label(578,170,'少放 '+percentOf(delta,all),'teal',17,680,'end')
  return {shape:drawSvg(185,g,'全部文档 '+all+' tokens，按需加载 '+used+' tokens'),key:s.hits===1?'教师报告示例':'改变命中轮数',
   say:'173 × 10 + (3046 + 1538 + 1404) × '+s.hits+' = '+used+'。这里只比较规范文本的重复输入，没算历史消息、输出和缓存计费。即使每轮都命中，也仍少读了第三份参考。',controls:slideInput('hits','需要技能',s.hits,0,10,1,' 轮')}
 }
})
addBoard('trainloss','沿着 12 个采样点读训练日志',{
 start:{step:7},draw(s){
  const arr=readSection('aux')[4],now=s.step-1,p=arr[now],x=i=>45+47*i,y=v=>174-28*v
  let g=''
  for(let i=0;i<3;i++)g+=rect(x(i*4)-20,7,181,170,i%2?'cold':'paper',5)+caption(x(i*4)+70,201,'第 '+(i+1)+' 轮')
  for(let v of [0,2,5])g+=caption(12,y(v)+5,v)+path('M27 '+y(v)+'H581','line',1,'3 4')
  g+=path('M'+arr.map(([_,v],i)=>x(i)+' '+y(v)).join(' '),'blue',2.5)
  g+=arr.map(([,v],i)=>dot(x(i),y(v),i===now?7:4,i===now?'teal':'blue','paper')).join('')
  g+=label(567,63,'step '+p[0]+'    '+p[1].toFixed(6),'teal',17,660,'end')
  return {shape:drawSvg(218,g,'教师记录中 3 轮训练损失，按日志顺序画图。当前 '+p[1]),key:'第 '+(Math.floor(now/4)+1)+' 轮',say:(now&&p[1]>arr[now-1][1]?'比上次采样略高。':'这是一个批次的记录。')+'每轮 step 从 0 开始，横轴按采样顺序拼接。要判断是否过拟合，还要看固定验证集的表现。',controls:slideInput('step','采样点',s.step,1,12)}
 }
})
addBoard('conv','一个 3×3 窗口怎样变成输出的一格？',{
 start:{pick:0,slot:0},onPick(s){s.slot=0},act(s,k){
  const side=s.pick?2:3
  s.slot=k==='back'?Math.max(0,s.slot-1):(s.slot+1)%(side*side)
 },draw(s){
  const stride=s.pick+1,n=1+Math.floor(2/stride),idx=s.slot%(n*n),x=idx%n,y=Math.floor(idx/n)
  const at=(i,j)=>i===j?1:0
  const calc=(c,r)=>Array.from({length:9},(_,k)=>at(c*stride+k%3,r*stride+Math.floor(k/3))).reduce((a,b)=>a+b,0)
  let g=caption(120,22,'输入 5 × 5')+caption(463,22,'输出 '+n+' × '+n)
  const ox=23,oy=40,d=39
  g+=repeat(25,i=>{
   const u=i%5,v=Math.floor(i/5),w=at(u,v)
   return rect(ox+d*u,oy+d*v,d-2,d-2,w?'cold':'paper',4)+label(ox+d*u+18,oy+d*v+24,w,w?'blue':'dim',16,w?700:400)
  })
  g+=rect(ox+d*stride*x-2,oy+d*stride*y-2,117+2,117+2,'none',5,'teal',3)
  g+=arrow(238,134,366,134)+caption(302,109,'全 1 卷积核')+caption(302,163,'相加得 '+calc(x,y),'teal')
  g+=repeat(n*n,i=>{
   const u=i%n,v=Math.floor(i/n),left=463+(u-n/2)*49,top=135+(v-n/2)*49
   return rect(left,top,45,45,i===idx?'pale':'paper',5,i===idx?'teal':'line')+label(left+22,top+29,i<=idx?calc(u,v):'·',i===idx?'teal':'dim',19,680)
  })
  return {shape:drawSvg(245,g,'无填充单通道卷积。第 '+(idx+1)+' 个窗口求和得到 '+calc(x,y)),key:'起点 ('+(x*stride)+', '+(y*stride)+')',
   say:'步长 '+stride+' 时，每行有 ⌊(5−3)/'+stride+'⌋+1 = '+n+' 个起点。一共有 '+(n*n)+' 格。图中卷积核全为 1，偏置为 0。实际卷积要把对应元素先相乘再求和。',
   controls:choices(['步长 1','步长 2'],s.pick)+control('back','前一格',false,!idx)+control('more',idx===n*n-1?'回到开头':'移动一格 →')}
 }
})
