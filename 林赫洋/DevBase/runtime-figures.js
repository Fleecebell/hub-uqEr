addBoard('copy','复制背包后，哪些数据仍共用？',{
 start:{hp:10,same:true,n:0,m:0},
 act(s,k){
  if(k==='v')s.hp++
  if(k==='r'){if(s.same)s.n++;else s.m++}
  if(k==='new'){s.same=false;s.m=0}
 },
 draw(s){
  let g=''
  for(let i=0;i<2;i++){
   const y=14+i*107
   g+=rect(16,y,222,89,i?'cold':'pale',9)+label(30,y+25,i?'结构体副本':'原结构体',i?'blue':'teal',16,650,'start')
   g+=rect(28,y+39,82,36,'paper')+rect(118,y+39,109,36,'paper')+label(69,y+63,'HP '+(i?s.hp:10))+label(172,y+63,'items 引用')
   const dy=s.same?113:y+57
   g+=arrow(232,y+57,397,dy,i?'blue':'teal',2.3)
   if(!i||!s.same)g+=rect(401,dy-37,184,74,'paper',9,'line')+label(493,dy-8,i?'新 List':'原 List','ink',15,650)+label(493,dy+18,'药水 × '+(i?s.m:s.n),i?'blue':'teal',17,650)
  }
  return {shape:drawSvg(223,g,'副本有自己的 HP。初始两个引用都指向同一列表，可以把副本切换为新列表。'),controls:control('v','副本 HP +1')+control('r','副本添加药水')+control('new','副本改用新列表',false,!s.same),
  key:s.same?'两个引用，一份列表':'两份独立列表',say:s.same?'修改 HP 后对照左边两个值。再添加药水，两个箭头指向的同一个 List 会变化。':'此时再加药水，只改变下方的列表。原列表中的数量不会回退。'}
 }
})
addBoard('list','看见 List 的空位和扩容成本',{
 start:{n:3,cap:4,copies:0,old:0},act(s,k){
  s.old=0
  if(k==='add'&&s.n<32){if(s.n===s.cap){s.old=s.cap;s.copies+=s.n;s.cap*=2}s.n++}
  if(k==='pop'&&s.n)s.n--
 },draw(s){
  const step=Math.min(63,555/s.cap)
  const cells=(n,c,y,old)=>repeat(c,i=>rect(23+i*step,y,step-3,36,i<n?old?'cold':i===n-1?'gold':'pale':'paper',4,i<n?'none':'line')+(step>=33?label(23+i*step+step*.5-1,y+24,i<n?String(i+1):'·',i===n-1&&!old?'#483600':old?'blue':'ink',15,600):''))
  let g=label(23,26,s.old?'原数组已满，复制 '+s.old+' 项到新数组':'实心格是有效元素，空格是预留容量','ink',16,600,'start')
  if(s.old)g+=cells(s.old,s.old,39,true)+repeat(s.old,i=>arrow(23+(i+.5)*step-1,79,23+(i+.5)*step-1,100,'blue',1.5))
  else g+=caption(23,71,s.n===s.cap?'没有空位了，下次添加需要扩容。':'还可以直接写入 '+(s.cap-s.n)+' 项。','dim','start')
  g+=cells(s.n,s.cap,105,false)+caption(23,171,'Count = '+s.n+'　Capacity = '+s.cap,'ink','start')+caption(576,171,'累计复制 '+s.copies+' 项','blue','end')
  return {shape:drawSvg(186,g,'以容量 4 开始按倍数扩容，空格代表已分配但尚未使用的位置。'),controls:control('add','Add 一项',false,s.n===32)+control('pop','移除末项',false,s.n===0),key:s.old?'本次发生扩容':'按倍数扩容的示例',say:s.n===32?'演示只画到 32 格，真实列表还能继续扩容。':s.old?'新元素写入黄色格。旧元素值或引用被复制到新数组，不会深复制引用所指的对象。':'删一项会减少 Count，通常不会自动缩小 Capacity。这里用序号表示写入顺序。'}
 }
})
addBoard('buckets','哈希值落在同一桶，怎样找对物品？',{
 start:{pick:1},pages:3,
 draw(s,p){
  const key=[1,5,9,2][s.pick],b=key%4
  let g=label(23,25,'要找的 ID','dim',15,500,'start')+nodeTag(20,42,95,48,key,true)+caption(68,116,'对 4 取余')+caption(68,140,'得到 '+b,'teal')
  for(let i=0;i<4;i++){
   const y=11+i*53,ids=[[],[1,5],[2],[]][i]
   g+=nodeTag(197,y,80,39,'桶 '+i,i===b)
   ids.forEach((id,j)=>{
    const x=339+125*j,checked=i===b&&p>j&&(!j||key!==1),match=checked&&id===key
    g+=arrow(j?441:283,y+20,x-6,y+20,'dim',1.5)+rect(x,y,97,39,checked?match?'pale':'rose':'paper',6,checked?match?'teal':'red':'line')+label(x+48,y+25,'ID '+id,checked?match?'teal':'red':'ink',15,650)
   })
  }
  g+=arrow(119,67,189,31+b*53,'teal',2.5)
  return {shape:drawSvg(222,g,'用四个桶模拟字典。ID 1 和 5 位于同一桶，查找时还要比较键。'),controls:choices(['查 1','查 5','查 9','查 2'],s.pick),
  key:['算桶号','比第一个键','得到结果'][p],say:['为了手算，示例直接对整数 ID 取余。真实 Dictionary 先用比较器取得哈希值。',key===1||key===2?'键相等，已经找到。不会再去检查桶内其他节点。':'第一个键是 1。桶号相同，但 1 与 '+key+' 不相等，继续沿链查。',key===9?'第二个键是 5，仍然不同。已经走到链尾，此次查询失败。':'找到了 ID '+key+'。散列缩小范围，键相等才算命中。'][p]}
 }
})
addBoard('echo','输入什么时候轮到分身执行？',{
 start:{delay:2,time:2.2},
 draw(s){
  const seq=[['向右',0],['跳跃',.4],['松开',.6]],px=t=>65+t*116
  let g=caption(280,25,'玩家记录输入','ink','start')+caption(24,158,'分身回放','ink','start')
  const active=seq.filter(([,t])=>s.time>=t&&s.time+1e-7<t+s.delay),done=seq.length-active.length-seq.filter(([,t])=>s.time<t).length
  g+=path('M65 72H544M65 126H544','dim',1.5)+repeat(5,i=>caption(px(i),102,i+'s'))
  seq.forEach(([title,t],i)=>{
   const top=i===1?29:50,low=i===1?185:161
   const v=t+s.delay,hit=s.time+1e-7>=v
   g+=dot(px(t),72,5,t<=s.time?'blue':'line')+label(px(t),top,title,'blue',14,600)+path('M'+px(t)+' '+(top+6)+'V66','blue',1.2)
   g+=dot(px(v),126,5.5,hit?'teal':'paper',hit?'teal':'dim')+caption(px(v),low,title,hit?'teal':'dim')+path('M'+px(v)+' 134V'+(low-15),hit?'teal':'dim',1.2)
  })
  g+=path('M'+px(s.time)+' 57V84 M'+px(s.time)+' 109V138','warn',2,'4 3')+label(574,25,'当前 '+Number(s.time).toFixed(1)+' 秒','warn',15,650,'end')
  g+=rect(17,199,564,64,'paper',7,'line')+caption(32,236,'队首','dim','start')
  g+=active.length?active.map(([name,t],i)=>nodeTag(89+i*157,212,147,38,name+'  '+(t+s.delay).toFixed(1)+' s',!i)).join(''):label(300,236,'没有等待中的输入','dim',15)
  return {shape:drawSvg(272,g,'上下两条时间轴是同一组输入及其延迟执行时刻，下方是尚未执行的指令。'),
   controls:slideInput('time','当前时间',s.time,0,4,.1,' s')+slideInput('delay','延迟',s.delay,1,3,.5,' s'),key:'已执行 '+done+' 次',
   say:active.length?'下一条是「'+active[0][0]+'」，到 '+(active[0][1]+s.delay).toFixed(1)+' 秒才能出队。拖动时间轴，观察跳跃和松开怎样依次到期。':'本例按输入时间加延迟计算。队列已清空，改变延迟可重新推演，实际碰撞仍由当时的游戏世界决定。'}
 }
})
addBoard('closure','同一个循环，按钮记住了哪个下标？',{
 start:{pick:0,click:2},
 act(s,k){if(k.startsWith('slot'))s.click=+k.slice(4)},
 draw(s){
  const own=s.pick===1
  let g=caption(18,22,'循环结束后，五个按钮各持有一个回调。','ink','start')
  g+=repeat(5,i=>nodeTag(23+115*i,38,94,39,'按钮 '+i,i===s.click))
  let edges=repeat(5,i=>i===s.click?'':arrow(70+115*i,83,own?70+115*i:300,150,'dim',1.3))
  edges+=arrow(70+115*s.click,83,own?70+115*s.click:300,150,'teal',3)
  g+=edges+(own?repeat(5,i=>nodeTag(23+115*i,156,94,42,'索引 '+i,i===s.click)):nodeTag(215,156,170,42,'共享变量 i = 5',true))
  const val=own?s.click:5
  g+=caption(300,225,own?'每次循环声明新的局部变量 index':'所有回调在点击时读取同一个 i')
  return {shape:drawSvg(237,g,'选择共享 i 时五条箭头汇到同一点，改成局部 index 后每个按钮有独立变量。'),controls:choices(['直接捕获 i','循环内另存 index'],s.pick)+slideInput('click','点按钮',s.click,0,4),
   key:'输出 '+val,say:own?'这一次循环生成的 index 没有被后续迭代改写。回调读取的仍是当时的索引。':'循环结束后 i 已到 5。此时才点击，无论选哪个按钮，读取的都是 5。'}
 }
})
addBoard('async','网络在等，哪段代码还能继续？',{
 start:{pick:0},pages:4,
 draw(s,p){
  const async=s.pick===0
  let g=caption(90,47,'主线程','dim','end')+caption(90,116,'网络','dim','end')+caption(90,184,'显示','dim','end')
  g+=repeat(4,i=>rect(105+119*i,19,112,46,'paper',4,'line'))
  g+=nodeTag(105,19,112,46,'发请求',p===0)+arrow(163,69,163,91,'blue')
  if(p>=1){
   g+=rect(105,95,350,32,'cold',6)+label(280,116,'等待远端服务返回','blue',15,650)
   if(async)g+=repeat(2,i=>nodeTag(224+i*119,19,112,46,'下一帧',p===1))
   else g+=rect(224,19,231,46,'rose',5)+label(339,48,'阻塞等待','red',16,650)
   g+=rect(105,158,350,40,async?'pale':'rose',7)+label(280,184,async?'画面继续更新':'画面停在之前那一帧',async?'teal':'red')
  }
  if(p>=2)g+=arrow(455,112,511,68,'blue')+label(518,47,async?'恢复执行':'等待恢复',async?'teal':'red',15,600)
  if(p===3&&async)g+=arrow(521,70,521,148,'teal',2,'4 4')+nodeTag(463,158,115,40,'更新 NPC',true)
  if(p===3&&!async)g+=path('M568 69v72H236v-6','red',2,'5 4')
  const text=async?['主线程进入异步方法，执行到第一个尚未完成的 await。','异步方法把控制权交还调用方。请求仍未返回，游戏循环可以继续推进。','网络完成后，后续逻辑在这里假设捕获的主线程上下文中恢复。','先检查 NPC 是否仍然存在、请求是否仍属于当前回合，再更新表现。']:['假设主线程调用 .Result，等待一个必须回主线程才能完成的 Task。','主线程被占住，既无法更新画面也无法执行排队的回调。','即使网络完成了，方法剩余部分仍要排队回主线程执行。','主线程等任务，任务等主线程。这个特定依赖形成死锁，沿调用链改用 await 可以解除阻塞。']
  return {shape:drawSvg(216,g,'比较让出主线程和阻塞主线程，假设异步方法完成需要回到同一上下文。'),controls:choices(['使用 await','主线程等 .Result'],s.pick),key:'时间从左到右',say:text[p]}
 }
})

addBoard('lock','谁占着锁，谁等着锁？',{
 start:{ordered:false},pages:4,
 act(s,k){if(k==='order')s.ordered=!s.ordered},
 draw(s,p){
  const order=s.ordered,cycle=!order&&p===3
  let g=nodeTag(26,19,143,44,'甲 · 玩家转仓库',p>0&&!(order&&p===3))+nodeTag(431,155,143,44,'乙 · 仓库转玩家',p>=2)
  g+=nodeTag(431,19,143,44,'锁 A',p>0)+nodeTag(26,155,143,44,'锁 B',p>=2&&!order)
  if(p>0&&!(order&&p===3))g+=arrow(425,41,176,41,'teal',2.5)+caption(300,29,'甲持有 A','teal')
  if(order&&p===3)g+=arrow(505,71,505,147,'teal',2.5)+caption(489,116,'乙获得 A','teal','end')
  if(order&&p===2)g+=arrow(505,148,505,70,'warn',2,'5 4')+caption(490,115,'乙等 A','warn','end')+arrow(94,148,94,70,'teal',2)+caption(110,115,'甲获得 B','teal','start')
  if(!order&&p>=2)g+=arrow(176,177,425,177,'teal',2.5)+caption(300,164,'乙持有 B','teal')
  if(cycle)g+=arrow(94,70,94,147,'red',2.3,'6 5')+caption(112,115,'甲等 B','red','start')+arrow(505,148,505,70,'red',2.3,'6 5')+caption(487,115,'乙等 A','red','end')+label(300,115,'循环等待','red',17,700)
  g+=caption(300,229,'实线从锁指向持有者，虚线从等待者指向需要的锁。')
  const explain=order?['两笔交易都必须按 A、B 的顺序拿锁，和交易方向无关。','甲先拿到 A。乙还没有拿到 B，因为它也必须先请求 A。','乙在 A 前等待。B 空着，甲可以拿到它并完成操作。','甲释放两把锁后，乙可以拿到 A 并继续。等待链没有绕回起点。']:['两笔交易各需要 A 和 B。甲先拿 A，乙准备先拿 B。','甲拿到了 A，还没有请求 B。','乙拿到了 B。现在两边各握一把锁，看下一次请求会怎样。','两边都在等待另一把锁，没有线程能走到释放步骤。换成统一顺序，再走一次。']
  return {shape:drawSvg(243,g,'甲乙两个线程与 A、B 两把锁。反向申请时可能形成环。'),controls:control('order',order?'改回相反顺序':'统一先 A 后 B',order),key:order?'统一加锁顺序':'相反加锁顺序',say:explain[p]}
 }
})
addBoard('tcp','两端各自的序号怎样前进？',{
 pages:7,
 draw(s,p){
  const messages=[
   ['SYN    seq 100',0,'客户端选定初始序号 100。SYN 自己消耗一个序号。'],
   ['SYN + ACK    seq 500    ack 101',1,'服务端确认客户端的 100，同时把自己的初始序号 500 发回去。'],
   ['ACK    seq 101    ack 501',0,'服务端收到这次确认，才知道客户端收到了 500。纯 ACK 不占用序号。'],
   ['FIN + ACK    seq 101    ack 501',0,'假设双方没有传应用数据。客户端先说自己发完了，仍能继续接收。'],
   ['ACK    seq 501    ack 102',1,'服务端确认客户端的 FIN。此时服务端还可以发送剩余数据。'],
   ['FIN + ACK    seq 501    ack 102',1,'服务端也发完了。这里没有剩余数据，所以序号仍是 501。'],
   ['ACK    seq 102    ack 502',0,'客户端发出最后确认，进入 TIME_WAIT。若对方重传 FIN，它还能再发一次 ACK。']
  ]
  let g=label(85,24,'客户端 A','ink',16,650)+label(515,24,'服务端 B','ink',16,650)
  g+=arrow(85,37,85,355,'dim',1.3)+arrow(515,37,515,355,'dim',1.3)+caption(70,344,'时间','dim','end')
  g+=path('M98 171H500','line',2,'4 6')+caption(70,106,'建连','teal','end')+caption(70,263,'关闭','blue','end')
  for(let i=0;i<=p;i++){
   const [title,back]=messages[i],y=58+i*42+(i>2?7:0),active=i===p
   const ink=active?(i<3?'teal':'blue'):'dim'
   g+=arrow(back?511:89,y,back?89:511,y+13,ink,active?2.7:1.4)
   const w=Math.max(148,title.length*8.8)
   g+=rect(300-w/2,y-9,w,30,active?(i<3?'pale':'cold'):'bg',5)+label(300,y+11,title,ink,16,active?700:500)
  }
  return {shape:drawSvg(362,g,'两条竖线表示客户端和服务端的时间轴，横向箭头表示报文方向。'),key:p<3?'握手 '+(p+1)+'/3':'挥手 '+(p-2)+'/4',say:messages[p][2]}
 }
})
addBoard('window','乱序到达时，ACK 能越过缺口吗？',{
 start:{middle:false,later:false},act(s,k){if(k==='fill')s.middle=true;if(k==='later')s.later=true},
 draw(s){
  const ack=s.middle?s.later?401:301:201,pos=((ack-101)/100)*175+34
  let g=label(32,25,'接收缓冲区','ink',15,600,'start')
  ;[true,s.middle,s.later].forEach((arrived,i)=>{
   let x=34+i*175
   g+=rect(x,46,169,62,arrived?'pale':'paper',6,arrived?'teal':'line')+label(x+84,70,(101+100*i)+' – '+(200+100*i),arrived?'teal':'dim',16,600)+caption(x+84,94,arrived?'已收到':i===1?'尚有缺口':'还在途中')
  })
  g+=arrow(pos,146,pos,112,'warn',2.5)+label(Math.min(pos,485),168,'ACK = '+ack,'warn',16,700)
  return {shape:drawSvg(181,g,'每格代表连续的一百个字节，箭头指向下一个期望收到的字节。'),controls:control('later','收到第三段',false,s.later)+control('fill','补齐第二段',false,s.middle),
   key:'累计确认',say:s.middle?(s.later?'缺口补齐，最前面连续的 300 字节都已收到，确认号越过第三段。':'已有连续 200 字节，下一段从 301 开始。'):(s.later?'即使暂存了 301 到 400，仍然缺 201 起的字节。累计确认号要停在 201。':'先让第三段到达，再补第二段，观察指针。')}
 }
})
addBoard('lag','同一个玩家，快照位置落后多远？',{
 start:{delay:100},
 draw(s){
  const diff=6*s.delay/1000,x=546-178*diff
  let g=caption(27,21,'同一时刻对照 · 速度恒为 6 m/s','dim','start')
  g+=path('M39 117H560','dim',2)+repeat(6,i=>path('M'+(101+89*i)+' 113v9','dim',1.5))
  g+=arrow(40,47,545,47,'dim',1.4)+caption(555,37,'移动方向','dim','end')
  g+=path('M'+x+' 76V160 M546 76V160','dim',1.5,'4 5')+dot(x,117,10,'blue')+dot(546,117,10,'teal')
  g+=label(Math.min(x,430),91,'旧快照','blue',16,650)+label(546,91,'现在','teal',16,650)+path('M'+x+' 151H546','warn',3)+label(Math.min((x+546)/2,520),180,diff.toFixed(2)+' 米','warn',17,650)
  return {shape:drawSvg(195,g,'滑块改变快照的年龄，线段按距离等比例变化。'),controls:slideInput('delay','单向延迟',s.delay,10,400,10,' ms'),
  key:'距离 = 速度 × 时间',say:'滞后 '+(s.delay/1000).toFixed(2)+' 秒，位置就差 '+diff.toFixed(2)+' 米。若玩家突然转弯，按旧速度外推还可能猜错方向。'}
 }
})
addBoard('protocol','三次接收，怎样拼出第一条消息？',{
 pages:4,
 draw(s,p){
  const b=['00','00','00','03','41','42','43','00','00'],n=[2,6,9,9][p]
  let g=caption(26,25,'缓冲区 · 每格 1 字节','dim','start')
  for(let i=0;i<9;i++){
   const x=27+i*61,removed=p===3&&i<7,c=removed||i>=n?'dim':i>=4&&i<7?'teal':'blue'
   g+=rect(x,58,54,50,i>=n||removed?'paper':c==='teal'?'pale':'cold',6,removed?'line':i>=n?'line':c)+label(x+27,90,i<n?b[i]:'·',c,18,650)
   if(i>=4&&i<7&&i<n)g+=caption(x+27,129,String.fromCharCode(61+i),c)
  }
  g+=path('M28 49v-9h235v9 M272 49v-9h174v9 M455 49v-9h114v9','dim',1.4)
  g+=caption(144,157,'4 字节长度头','blue')+caption(359,157,'正文 ABC','teal')+caption(511,157,'下一条的头')
  const x=p===3?454:27
  g+=arrow(x,198,x,174,'warn',2.5)+caption(x+12,195,'从这里读','warn','start')
  return {shape:drawSvg(211,g,'第一条消息为四字节长度和三个字母，后面是下一条的部分长度头。'),key:['累计 2 字节','累计 6 字节','累计 9 字节','消费 7，保留 2'][p],
   say:['只读到了两个 00。即使它们是零，也不能断定正文为空，头还没收齐。','长度头表示正文有 3 字节，实际只有 A、B。返回 false，保留全部 6 字节。','C 到达了，后面还粘着下一条的两个字节。这次只需要前面 4 + 3 个字节。','把 ABC 交给业务层。示意图保留旧位置，代码移除前 7 字节后，剩下的 00 00 位于新缓冲区开头。'][p],
   focus:[['if (buf.Count < 4)',0,1],['if (buf.Count - 4',0,1],['body = new byte',0,2],['buf.RemoveRange',0,2]][p],controls:control('locate','定位这一步的代码 ↓')}
 }
})
addBoard('algo','移动零时，为什么不会覆盖未读数据？',{
 pages:6,
 draw(s,p){
  const states=[[[0,3,0,1],0,0],[[0,3,0,1],1,0],[[3,3,0,1],2,1],[[3,3,0,1],3,1],[[3,1,0,1],4,2],[[3,1,0,0],4,4]]
  const [v,r,w]=states[p]
  let g=v.map((n,i)=>rect(62+114*i,65,103,54,i<w?'pale':i<r?'paper':'cold',6)+label(113+114*i,100,n,i<w?'teal':i<r?'dim':'blue',21,650)).join('')
  g+=label(113+114*r,23,'read '+r,'blue',16,650)+arrow(113+114*r,31,113+114*r,58,'blue')+label(113+114*w,172,'write '+w,'teal',16,650)+arrow(113+114*w,152,113+114*w,126,'teal')
  return {shape:drawSvg(190,g,'读指针扫描旧数据，写指针之前的绿色区域已经就位，蓝色区域还没读。'),key:['开始','跳过 0','写入 3','再跳过 0','写入 1','补零'][p],
   say:['上方 read 负责读，下方 write 指向下一次写入的位置。','第一个值为 0，暂时不动它。读指针可以前进，写指针留在原处。','暂时有两个 3。只有绿色部分是最终结果，写指针仍落后于读指针。','下标 2 处的 0 也不需要复制。','读指针已经越过末尾。有效前缀是 3、1，从 write 开始的旧值都可以覆盖。','末尾全部补成 0。每次写入非零值时，写指针都不超过读指针。'][p]}
 }
})


addBoard('angle','敌人在视野里，角色就一定能看到吗？',{
 start:{side:4,blocked:false},act(s,k){if(k==='block')s.blocked=!s.blocked},
 draw(s){
  const dist=Math.hypot(s.side,5),cos=5/dist,angle=Math.acos(cos)*180/Math.PI
  const inside=cos>=Math.cos(Math.PI/4)-1e-10,near=dist<=8,seen=inside&&near&&!s.blocked
  const x=174+s.side*19,c=seen?'teal':'red'
  let g=path('M174 191L66.52 83.52A152 152 0 0 1 281.48 83.52Z','teal',1.6,'5 5','pale')
  g+=arrow(174,191,174,19,'blue',1.8,'4 4')+caption(174,14,'前方','blue')
  g+=arrow(174,191,x,96,c,2.5)+dot(x,96,7,c,'paper')
  if(s.blocked)g+=path('M'+((x+174)/2-17)+' 142H'+((x+174)/2+17),'dim',9)
  g+=dot(174,191,7,'blue')+caption(174,215,'角色')+caption(344,47,'视野 90°  •  最远 8 m','dim','start')
  g+=caption(344,91,'夹角','dim','start')+label(574,91,roundTo(angle,1)+'°',inside?'teal':'red',17,660,'end')
   +caption(344,124,'点积  5 / 距离','dim','start')+label(574,124,cos.toFixed(3),inside?'teal':'red',17,660,'end')
   +caption(344,157,'距离','dim','start')+label(574,157,dist.toFixed(2)+' m',near?'teal':'red',17,660,'end')
   +label(344,199,seen?'三个条件都满足':!inside?'超出半角 45°':'视线被挡住了',c,18,650,'start')
  return {shape:drawSvg(227,g,'敌人在前方 5 米，横向 '+s.side+' 米。'+(seen?'可见':'不可见')),
   key:'固定向前 5 米',say:'夹角不超过 45° 时，单位方向点积至少为 0.707。横向距离改成相反数，点积不变。' +(inside?'切换遮挡，看为什么还需做射线检测。':'即便加大视野，仍要检查距离和遮挡。'),
   controls:slideInput('side','横向偏移',s.side,-8,8,1,' m')+control('block',s.blocked?'移除遮挡':'加上遮挡',s.blocked)}
 }
})

// 用同一条公告请求看不同地址各自管到哪里，假定未经过 NAT 或代理。
addBoard('packet','发往远端的请求，第一跳为什么写网关的地址？',{
 pages:4,start:{pick:0},
 draw(s,p){
  const local=s.pick===1
  const targets=local?['客户端','同网段主机']:['客户端','默认网关','远端服务']
  const stops=local?[112,488]:[91,300,509]
  const names=local?['192.168.1.5','192.168.1.12']:['192.168.1.5','192.168.1.1','203.0.113.8']
  const goal=names.at(-1)
  const now=p<2?0:p===2&&!local?1:targets.length-1
  let g=''
  targets.forEach((t,i)=>{
   const left=stops[i]-79
   if(i>0)g+=arrow(stops[i-1]+83,43,stops[i]-85,43,now>=i?'teal':'dim',2)
   g+=nodeTag(left,17,158,49,t,i===now)+caption(stops[i],87,names[i])
  })
  g+=rect(13,109,574,112,'paper',9,'line')+caption(30,139,'目标 IP','dim','start')+
   label(160,139,goal,'blue',17,620,'start')+path('M30 159H570','line',1)
  const next=p===0?'先查路由表':p===1?(local?'主机的 MAC 地址':'网关的 MAC 地址'):p===2?(local?'同一网段已交付':'沿下一段链路重新封装'):'交给目标主机的协议栈'
  g+=caption(30,194,'链路层','dim','start')+label(160,194,next,'teal',17,620,'start')
  const say=['DNS 已给出目标地址。假定客户端网络为 192.168.1.0/24，默认路由指向 192.168.1.1。先判断目的地址在不在本地网段。',local?'目标在本地网段。以太网直接向目标主机交付，邻居缓存没有对应项时先通过 ARP 查目标 MAC。':'路由选中默认网关。以太网帧要能交给下一跳，所以通过 ARP 查网关的 MAC。IP 包里的目标仍是远端服务。',local?'交换机按链路层地址转发，这一步不需要跨网段路由。对照远端模式看地址用法。':'网关检查目标 IP，沿路由选择下一跳，再用新链路需要的地址封装。图中省略了中间的其他路由器。','到达主机后按协议和连接信息交付。TCP 用地址和端口等信息定位连接，应用再按约定解释正文。示意假定没有地址转换。']
  return {shape:drawSvg(235,g,'客户端、下一跳和目标主机。目标 IP '+goal+'，'+next),key:['决定去向','第一跳','链路交付','接收'][p],say:say[p],controls:choices(['访问远端','访问同网段'],s.pick)}
 }
})
addBoard('lifetime','面板已经关掉，为什么它的数据还在内存里？',{
 pages:4,start:{pick:0},
 draw(s,p){
  const subscribed=!s.pick||p===0,closed=p>0,released=p===3&&!subscribed
  let g=nodeTag(19,19,150,42,'窗口管理器',!closed)+nodeTag(19,109,150,42,'常驻发布者',subscribed)
  g+=nodeTag(249,64,129,48,released?'已不可达':'面板对象',!released)+nodeTag(462,64,118,48,'缓存数据',!released)
  if(closed)g+=path('M171 40L240 80','dim',1.5,'5 6')+caption(212,35,'已移除')
  else g+=arrow(172,40,245,79)
  if(subscribed)g+=arrow(172,129,245,99,p?'red':'teal',2.4)+caption(254,147,'事件委托',p?'red':'dim')
  else g+=path('M171 130L240 100','dim',1.5,'5 6')+caption(247,147,'已退订')
  if(!released)g+=arrow(381,88,458,88)+caption(419,74,'引用')
  g+=rect(18,172,564,38,!closed?'cold':subscribed?'rose':'pale')+label(300,197,!closed?'两条路径都能到达面板':subscribed?'仍可从发布者找到面板':p===3?'没有其他引用时，托管数据可以回收':'假定没有第三条引用路径',!closed?'blue':subscribed?'red':'teal',16,620)
  const say=['只画强引用。窗口管理器持有面板，长寿命的发布者也通过实例方法委托引用面板。面板还持有自己的缓存。','假设关闭时已经从管理器移除了面板。选择两种退出方式，看下面的委托引用是否还在。',subscribed?'从常驻发布者出发，沿事件委托还能走到面板和缓存。就算界面不可见，GC 仍会保留可达对象。':'退订切断了发布者到面板的路径。只有排除了缓存池、单例字典等其他引用，才可据此判断不可达。',subscribed?'继续等下一次 GC 也没用。回到关闭路径，切换“同时退订”，再用 Memory Profiler 查引用链。':'不可达意味着具备回收条件。实际何时回收取决于 GC。这里画的是托管引用，Unity 原生资源还有各自的释放时机。']
  return {shape:drawSvg(222,g,'面板的两条强引用路径。'+(subscribed?'委托仍存在':'已移除委托')),key:['打开面板','关闭面板','检查引用链','回收条件'][p],say:say[p],controls:choices(['只移除窗口','同时退订'],s.pick)}
 }
})
