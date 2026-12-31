addBoard('fsm','哪一个状态正在接管角色？',{
 start:{now:0,want:false,left:0,from:-1,why:'先按住方向键，再攻击。出招期间松开方向键，猜一猜结束时会回到哪里。'},
 act(s,k){
  const before=s.now
  if(before===3){s.why='Dead 是本例的终态。重置后可以重新实验。';return}
  if(k==='move')s.want=!s.want
  if(k==='dead'){s.now=3;s.left=0}
  else if(before===2){
   if(k==='tick'){s.left--;if(!s.left)s.now=s.want?1:0}
  }else if(k==='hit'){s.now=2;s.left=4}
  else s.now=Number(s.want)
  s.from=before
  if(s.now!==before){
   const names=['Idle','Move','Attack','Dead']
   s.why=names[before]+'.Exit() 结束旧行为，'+names[s.now]+'.Enter() 接管。'+['当前没有移动输入。','下次更新才执行移动。','进入时把计时设为 0.4 秒。','死亡打断当前行为。'][s.now]
  }else if(s.now===2)s.why=k==='hit'?'攻击中再次出招会被忽略，剩余时间没有重置。':k==='move'?'只改变输入。结束时检查最新方向，攻击仍在继续。':'Tick 消耗 0.1 秒，剩余时间大于零，继续攻击。'
  else s.why='Tick 执行当前行为。没有触发切换条件，状态保持不变。'
 },
 draw(s){
  const names=['Idle','Move','Attack','Dead'],edge=(i,j)=>s.from===i&&s.now===j?'teal':'dim'
  let g=nodeTag(34,25,126,42,'待机 Idle',s.now===0)+nodeTag(440,25,126,42,'移动 Move',s.now===1)
  g+=arrow(166,34,434,34,edge(0,1))+caption(300,24,'按下方向键',edge(0,1))
  g+=arrow(434,59,166,59,edge(1,0))+caption(300,79,'松开方向键',edge(1,0))
  g+=arrow(116,74,222,134,edge(0,2))+arrow(210,151,89,75,edge(2,0))
  g+=arrow(484,74,378,134,edge(1,2))+arrow(390,151,511,75,edge(2,1))
  g+=caption(64,137,'结束时静止')+caption(536,137,'结束时移动')
  g+=label(300,116,'按攻击键','dim',14)+nodeTag(224,129,152,44,'攻击 Attack',s.now===2)
  g+=repeat(4,i=>rect(227+i*37,181,34,7,i<s.left?'teal':'line',2))
  g+=path('M26 211 H574','line',1.4,'4 5')+label(40,247,'任意存活状态','dim',15,550,'start')+arrow(151,242,436,242,s.now===3?'red':'dim')
  g+=caption(293,232,'死亡优先，清除当前行动',s.now===3?'red':'dim')+nodeTag(441,222,125,39,'死亡 Dead',s.now===3)
  return {shape:drawSvg(272,g,'待机与移动都可以攻击，攻击结束后按输入选择状态。任意存活态都可能死亡。'),
   controls:control('move',s.want?'松开方向键':'按住方向键',s.want,s.now===3)+control('hit','攻击',false,s.now===3)+control('tick','推进 0.1 秒',false,s.now===3)+control('dead','死亡',false,s.now===3)+control('locate','定位代码 ↓')+'<small>快捷键　→ 移动　A 攻击　T 推进　D 死亡　R 重置</small>',
   key:names[s.now]+(s.now===2?' · 剩余 '+(s.left/10).toFixed(1)+' 秒':''),say:s.why,focus:['class '+names[s.now]+'State',0,s.now===2?9:5]}
 }
})
addBoard('door','同一条开门请求，谁能收到？',{
 start:{sub:true,sends:0,door:0},
 act(s,k){if(k==='listen')s.sub=!s.sub;if(k==='send'){s.sends++;if(s.sub)s.door++}},
 draw(s){
  const signal=s.sends?'teal':'dim'
  const g=nodeTag(12,65,108,46,'按钮',false)+arrow(126,88,187,88,signal)+caption(155,76,'发布')+
   rect(195,51,162,74,'cold',8,'blue')+label(276,80,'Requested','blue',17,650)+caption(276,105,'共发出 '+s.sends+' 次','blue')+
   arrow(364,76,447,39,s.sub?signal:'line',2,s.sub?'':'4 6')+arrow(364,99,447,141,signal)+
   nodeTag(452,14,133,51,'门收到 '+s.door+' 次',s.sub)+nodeTag(452,116,133,51,'音效 '+s.sends+' 次',true)+
   caption(514,89,s.sub?'门已订阅':'已退订',s.sub?'teal':'red')
  return {shape:drawSvg(183,g,'按钮发布请求，门和音效分别监听，断开其中一条不会影响另一条。'),controls:control('send','发开门请求')+control('listen',s.sub?'门退订':'门重新订阅'),
   key:s.sub?'两个监听者':'门已退订',say:s.sub?'两条线共享一次发布。图里统计的是回调次数，门已经打开时再次收到消息也不等于再次完成任务。':'再发请求，只有音效会增加。恢复订阅不会补发错过的请求。'}
 }
})
addBoard('pool','预热 8 颗，连发 12 颗会缺几颗？',{
 start:{busy:0,free:8,created:8,removed:0,last:'先连发，再回收。观察累计新建何时保持不变。'},
 act(s,k){
  if(k==='put'||k==='all'){
   const n=k==='all'?s.busy:Math.min(1,s.busy),keep=Math.min(n,32-s.free)
   s.busy-=n;s.free+=keep;s.removed+=n-keep
   s.last=n?'本次保留 '+keep+' 颗。'+(n>keep?'超出空闲上限的 '+(n-keep)+' 颗被销毁。':'下一次可以优先借这些空闲实例。'):'没有在场的子弹需要归还。'
  }else{
   const n=k==='get'?1:12,take=Math.min(n,s.free)
   s.busy+=n;s.free-=take;s.created+=n-take
   s.last='借出 '+n+' 颗。已有实例复用 '+take+' 颗，额外创建 '+(n-take)+' 颗。'
  }
 },
 draw(s){
  function half(x,count,tint,ink,text){
   return rect(x,8,268,159,tint,10)+label(x+18,36,text,'ink',16,600,'start')+label(x+249,36,count,ink,19,700,'end')+
    repeat(32,i=>dot(x+27+(i%8)*30,60+Math.floor(i/8)*24,8,i<count?ink:'paper',i<count?'none':'line'))+
    (count>32?caption(x+134,157,'另有 '+(count-32)+' 颗未画出',ink):'')
  }
  return {shape:drawSvg(201,half(5,s.free,'pale','teal','池中空闲')+half(326,s.busy,'cold','blue','场上使用中')+arrow(280,65,318,65,'blue')+arrow(318,99,280,99,'teal')+caption(137,190,'最多保留 32 颗空闲实例')+caption(458,190,'在场数量不受这个上限约束'),'每个实心圆代表一个实例，左右分别为空闲和使用中。'),
   controls:control('get','发射 1 颗')+control('burst','连发 12 颗')+control('put','回收 1 颗',false,!s.busy)+control('all','全部回收',false,!s.busy),
   key:'累计新建 '+s.created+' · 已销毁 '+s.removed,say:s.last}
 }
})
addBoard('prof','42 ms 的一帧，时间花在哪里？',{
 start:{pick:1,part:0},
 act(s,k){if(k.startsWith('part'))s.part=+k.slice(4)},
 draw(s){
  const spike=s.pick===1,bag=spike?8:1,wait=spike?24:2,total=10+bag+wait
  const bar=(x,y,w,n,c1,c2,selected)=>rect(119+11*x,y,w*11,32,c1,4,selected?c2:'line',selected?2:1)+
   (w>3?label(119+11*(x+w/2),y+21,n,c2,14,600):'')
  let g=repeat(5,i=>caption(119+i*110,21,i*10+' ms')+path('M'+(119+110*i)+' 30v199','line',1))
  g+=caption(102,65,'主线程','dim','end')+bar(0,44,4,'输入','cold','blue')+bar(4,44,bag,'背包','pale','teal',s.part===0)+bar(4+bag,44,6,'其余','cold','blue')+bar(10+bag,44,wait,'等待 '+wait+' ms','amber','warn',s.part===1)
  g+=path('M302.37 27V89','red',1.8,'4 4')
  g+=path('M163 80L119 131M'+(163+11*bag)+' 80L581 131','teal',1.2,'3 4')
  g+=rect(354,82,221,24,'bg',3)+caption(464,99,'红线是 60 FPS 预算 16.67 ms','red')
  g+=caption(102,154,'展开背包','dim','end')+rect(119,134,462,32,'pale',4,'teal')+label(350,155,'Bag.Refresh　Total '+bag+' ms','teal',15,650)
  const child=spike?7.8:.8
  g+=caption(102,199,'子调用','dim','end')+rect(119,178,462,32,'gold',4)+rect(119,178,462*child/bag,32,'cold',4,'blue')+label(119+231*child/bag,199,'刷新列表 '+child+' ms','blue',15,600)+caption(580,232,'右端黄色是自身 Self 0.2 ms','warn','end')
  return {shape:drawSvg(245,g,'上方展示一帧，虚线把背包调用放大成下方两行，父调用包含子调用。'),controls:choices(['对照帧 13 ms','尖峰帧 42 ms'],s.pick)+choices(['查背包','查等待'],s.part,'part'),
  key:'教学样本 · '+total+' ms',say:s.part?'等待占 '+wait+' ms。先检查其他线程和 GPU 时间线，确认等待谁，也可能是帧率限制。不能把整段等待当成脚本计算。':'父调用的 '+bag+' ms 已含子调用 '+child+' ms。'+(spike?'即使整个背包调用都消失，仍有 34 ms。下一步查最长的等待段。':'这一帧低于预算。切到尖峰帧，比较列表刷新和等待各多了多少。')}
 }
})
addBoard('life','为什么有的渲染帧没有 FixedUpdate？',{
 start:{ms:33},
 draw(s){
  const ms=s.ms,n=ms*6,scale=492/n
  let g=caption(88,36,'游戏时间','dim','end')+path('M94 31H586','line',2)+caption(94,18,'0 ms','dim','start')+caption(586,18,n+' ms','dim','end')
  g+=repeat(Math.floor(n/20),i=>path('M'+(94+(i+1)*20*scale)+' 25v15','blue',2))
  g+=caption(88,73,'每帧','dim','end')+caption(88,126,'物理步','dim','end')+caption(88,183,'余量','dim','end')
  let numbers=[]
  for(let i=0;i<6;i++){
   const x=94+82*i,steps=Math.floor((i+1)*ms/20)-Math.floor(i*ms/20)
   numbers.push(steps)
   g+=rect(x,50,80,33,i%2?'cold':'pale',5)+caption(x+40,72,'第 '+(i+1)+' 帧','ink')
   g+=repeat(steps,j=>dot(x+40+(j-(steps-1)/2)*16,106,6.4,'blue'))+label(x+40,140,steps+' 次',steps?'blue':'dim',15,650)
   let rem=(i+1)*ms%20
   g+=rect(x+6,154,68,6,'line',3)+rect(x+6,154,3.4*rem,6,'teal',3)+caption(x+40,183,rem+' ms')
  }
  return {shape:drawSvg(196,g,'固定步长为 20 ms。每个圆点是一次物理更新，余量带进下一帧。'),controls:slideInput('ms','每帧累计时间',ms,5,80,1,' ms'),key:'固定步长 20 ms',say:'从零余量开始，前六帧分别执行 '+numbers.join('、')+' 次。把滑块调到 10 ms，隔帧才凑够一步。这里忽略时间缩放和最大补步限制。'}
 }
})

addBoard('batch','同样的树，三种提交方式',{
 start:{pick:0},
 draw(s){
  const mode=s.pick
  let g=caption(22,24,'CPU 准备绘制','dim','start')+caption(580,24,'理想化的单个 Pass 示例','dim','end')
  if(mode===0)g+=repeat(8,i=>rect(20+i*70,43,64,25,'cold',4,'blue')+caption(52+i*70,60,'准备','blue'))
  else g+=rect(20,43,554,25,'cold',5,'blue')+caption(297,60,mode===1?'共用网格与材质，提供 8 组实例数据':'兼容同一着色器变体，减少重复的状态准备','blue')
  if(mode===1)g+=rect(20,79,554,34,'pale',6,'teal')+label(297,101,'一次实例化绘制','teal',16,650)
  else g+=repeat(8,i=>rect(20+i*70,79,64,34,'pale',6,'teal')+caption(52+i*70,101,'绘制 '+(i+1),'teal'))
  g+=repeat(8,i=>{
   const x=52+i*70
   return arrow(x,120,x,146,'dim',1.5)+rect(x-4,190,8,23,'#996e48',2)+path('M'+x+' 151l-23 45h46Z','#217c63',1,'','#359f7e')+path('M'+x+' 151l23 45h-23Z','none',0,'','#217c63')
  })+path('M18 214H578','dim',1)+caption(298,238,'GPU 仍要处理这 8 棵树的几何与像素')
  return {shape:drawSvg(248,g,'选项改变绘制提交和状态准备次数，画面中的树木数量相同。'),
   controls:choices(['逐棵画','GPU Instancing','SRP Batcher'],mode),key:['8 次绘制','示例中 1 次绘制','仍可有 8 次绘制'][mode],say:['假设一棵树只用一次绘制，且没有合批。实际场景还要看子网格、阴影和材质。','相同网格和兼容材质可在一次调用中绘制多个实例。现实中还受管线、实例数量限制和剔除影响。','这里复用部分状态准备，降低 CPU 开销。它不保证把多棵树合成一条绘制指令。'][mode]}
 }
})
addBoard('ui','先看相交区域，再判断能否换序',{
 start:{swap:false,separate:false},
 act(s,k){if(k==='swap')s.swap=!s.swap;else s.separate=!s.separate},
 draw(s){
  const order=s.swap?[0,2,1]:[0,1,2]
  const xy=i=>[42+i*(s.separate?180:112)+(s.separate?0:68),18+i*17]
  let g=order.map(i=>{
   const [x,y]=xy(i),c=i===1?'#ac6c19':'#137d69'
   return '<g opacity=".88">'+rect(x,y,155,76,c,6)+label(x+77,y+45,['图标 A','文字 B','图标 C'][i],'#fff',17,600)+'</g>'
  }).join('')
  const split=!s.separate&&!s.swap,ord=split?[0,1,2]:[0,2,1]
  g+=caption(300,154,'兼容材质且没有其他裁剪限制时，一种可能的绘制分组')
  const group=(l,w,c)=>rect(l,169,w,49,c==='blue'?'cold':'pale',8,c)
  g+=split?group(51,154,'teal')+group(222,154,'blue')+group(393,154,'teal'):group(51,325,'teal')+group(393,154,'blue')
  g+=ord.map((n,i)=>label(128+171*i,199,['图标 A','文字 B','图标 C'][n],n===1?'blue':'teal',16,650)).join('')
  return {shape:drawSvg(230,g,'两张图标和文字的位置固定，改变绘制顺序能观察重叠处的颜色变化。'),
   controls:control('swap',s.swap?'让文字回到中间':'把文字画在最后')+control('cover',s.separate?'恢复重叠':'移开元素'),
   key:split?'顺序有约束':'图标可能同批',say:s.separate?'互不重叠时，引擎有机会调整绘制顺序而不影响画面。实际分组要以帧调试器为准。':s.swap?'文字现在覆盖了右侧图标的一部分。即使批次减少，交叠区依旧被画过两次，还要确认新的遮挡关系符合设计。':'文字和图标材质不同。注意右边交叠处，图标 C 压住了文字。如果把文字最后画，那里会变色。'}
 }
})
addBoard('canvas','只移动一个图标，哪些元素在同一画布内？',{
 start:{pick:0},
 draw(s){
  const n=s.pick
  let g=rect(14,10,572,176,'paper',9,'line')
  g+=rect(25,22,n===1?468:550,152,n===0?'pale':'bg',7,n===0?'teal':'line')
  if(n===1)g+=rect(505,22,70,152,'pale',7,'teal')
  for(let j=0;j<40;j++){
   const x=58+(j%10)*53+(j%10===9&&n===1?6:0),y=42+Math.floor(j/10)*37
   const hot=j===19
   if(n===2)g+=rect(x-22,y-16,44,32,hot?'pale':'paper',4,hot?'teal':'line')
   g+=dot(x,y,10,hot?'gold':n===0||n===1&&j%10===9?'teal':'line',hot?'warn':'none')
   if(hot)g+=arrow(x-5,y,x+5,y,'#583900',1.3)
  }
  g+=caption(300,211,['整个主画布含 40 个元素','右边 4 个组成独立画布，左边 36 个保持静止','每个元素独占一个画布'][n])
  return {shape:drawSvg(224,g,'黄色图标移动，绿色区域是它所在的 Canvas。'),controls:choices(['同一画布','按区域拆分','逐个拆分'],n),key:['同画布 40 个','同画布 4 个','同画布 1 个'][n],say:['绿色表示可能需要重新分析批次的范围，并不代表 40 份网格都重建了。','缩小了批次重建的范围。父布局、缩放和其他依赖仍可能传递变化。','隔离最细，代价是各画布之间不能合批。比较目标设备的 CPU 时间和批次数，再选拆分粒度。'][n]}
 }
})
addBoard('layers','两片半透明颜色为什么不能随意换序？',{
 start:{pick:0,alpha:50},
 draw(s){
  const a=s.alpha/100,colors=[[41,133,213],[223,79,60]],order=s.pick?[1,0]:[0,1]
  const blend=(bg,c)=>bg.map((v,i)=>v*(1-a)+colors[c][i]*a)
  let rgb=[255,255,255],g=rect(16,10,318,196,'#fff',5,'line')
  order.forEach((c,i)=>{
   const fill='rgb('+colors[c].join(',')+')'
   rgb=blend(rgb,c)
   g+='<g opacity="'+a+'">'+rect(42+c*88,33+c*40,171,107,fill,0)+'</g>'
   g+=dot(372,43+46*i,8,fill)+label(393,49+46*i,(i?'后画':'先画')+(c?'红色':'蓝色'),'ink',16,600,'start')
  })
  const triplet=rgb.map(Math.round).join(', ')
  g+=rect(361,118,207,33,'rgb('+triplet+')',4,'line')+caption(361,177,'重叠区 RGB 约为','dim','start')+label(361,199,triplet,'ink',17,650,'start')
  return {shape:drawSvg(219,g,'白色背景上的红蓝矩形部分重叠，交换绘制顺序会改变混合结果。'),
   controls:slideInput('alpha','两层的透明混合系数',s.alpha,0,100,5,'%')+choices(['先蓝后红','先红后蓝'],s.pick),key:'普通透明混合',say:'后一层占 '+s.alpha+'%，先画的那层只剩约 '+Math.round(a*(1-a)*100)+'% 的权重。这里直接按颜色通道算，忽略引擎的色彩空间转换。'}
 }
})
addBoard('camera','固定比例逼近和匀速移动',{
 start:{frame:2},
 draw(s){
  let g=''
  const distances=[8-8/(2**s.frame),Math.min(8,s.frame*2)]
  for(let i=0;i<2;i++){
   const y=63+i*99
   g+=label(25,y-31,i?'MoveTowards · 每步走 2 米':'Lerp · 每步走剩余距离的一半','ink',15,650,'start')+
    path('M26 '+y+'H561','line',3)+repeat(9,j=>path('M'+(26+66.85*j)+' '+(y-6)+'v12','dim',1.3))+
    path('M26 '+y+'h'+(66.85*distances[i]),i?'blue':'teal',5)+dot(26+66.85*distances[i],y,9,i?'blue':'teal','paper',2)+caption(26,y+23,'起点','dim','start')+caption(561,y+23,'目标 8 米','dim','end')+
    label(561,y-31,'还差 '+Number((8-distances[i]).toFixed(4))+' 米',i?'blue':'teal',16,600,'end')
  }
  return {shape:drawSvg(197,g,'从同一起点向八米外目标移动，比较每步的剩余距离。'),controls:slideInput('frame','移动步数',s.frame,0,7),key:'目标固定',say:'这里用等时间步，每步固定比例或固定距离。真实帧率变化时，示例代码用时间差计算阻尼系数。'}
 }
})
addBoard('virtual','滚得再远，界面只有 5 个可见行对象',{
 start:{first:0},
 draw(s){
  let g=label(32,22,'数据，共 1,000 条','ink',15,650,'start')+label(352,22,'复用行，点击时读新编号','ink',15,650,'start')
  g+=rect(20,38,224,195,'paper',7,'line')+rect(325,38,241,195,'paper',7,'line')
  g+=rect(229,45,6,178,'line',3)+rect(228,45+s.first/995*154,8,24,'teal',4)
  for(let j=0;j<5;j++){
   const idx=s.first+j,r=idx%5,y=46+36*j
   g+=rect(27,y,193,32,'bg',4)+caption(123,y+21,'数据下标 '+idx,'ink')+arrow(253,y+16,314,y+16,'dim',1.5)
   g+=rect(332,y,227,32,r===0?'pale':'cold',5)+label(445,y+21,'对象 '+String.fromCharCode(65+r)+'     显示第 '+(idx+1)+' 项',r===0?'teal':'blue',15,600)
  }
  return {shape:drawSvg(243,g,'左边是数据窗口，右边五个对象按环形方式重绑。绿色标出对象 A。'),controls:slideInput('first','首行下标',s.first,0,995)+control('one','下滚 1 行',false,s.first===995),key:'盯住绿色 A',say:'每滚一行，把离开顶部的对象挪到新末行并换绑定。这里按整行滚动，省去了缓冲。正文的简版代码重绑整个窗口，原理相同。'}
 },act(s,k){if(k==='one')s.first=Math.min(995,s.first+1)}
})

