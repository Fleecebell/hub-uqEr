// 用源代码中的稳定语句对齐导读。没有执行任意用户代码。
const readingGuides=[
 ['ItemPickup.cs',[
  ['void OnTriggerEnter2D',3,'谁碰到了道具','Unity 在物理触发时调用它。地面已经没有剩余数量，或碰到的不是 Player，就提前返回。'],
  ['amount = owner.Bag',1,'把余量写回地面物品','背包只剩一个苹果的容量时，TryAdd(1, 3) 可能返回 2。左边的 amount 变成 2，之后还能继续拾取。'],
  ['if (amount == 0)',1,'是否消失','全部装进背包后再销毁场景物体。把销毁移到条件外会吞掉没装下的物品。']
 ]],
 ['Demo:props',[
  ['public Wallet(int gold)',1,'先构造钱包','new Wallet(10) 把余额设为 10。Math.Max(0, gold) 使负的初始金额归零。'],
  ['public int Gold',1,'谁能改钱','外部可以看 wallet.Gold。private set 让外部不能任意赋值，必须请钱包执行扣款。'],
  ['if (n <= 0',3,'尝试付款','Pay(7) 通过检查，余额从 10 变为 3，返回 true。再调一次 Pay(7) 会在第一行返回 false，余额仍是 3。'],
  ['this[int index]',1,'看方括号','wallet[0] 会调用索引器，取出数组首格的整数副本。这个示例没有写入格子的方法，四格初值都是 0。']
 ]],
 ['Demo:ctor',[
  ['public Bow()',2,'从 new Bow() 出发','先在同一个类里找到带一个整数的构造函数。this(8) 把 8 传进去，base(p) 再交给 Weapon。'],
  ['protected Weapon(',1,'基类初始化','基类负责设置 power。构造完成后，w 的声明类型可以是 Weapon，实际对象仍然是 Bow。'],
  ['public abstract int Apply',2,'读调用约定','每种具体武器都要实现 Apply。Label 已有默认行为，可以沿用。'],
  ['public override int Apply',1,'调用 w.Apply()','执行 Bow 提供的版本，读取 power 并返回 8。w.Label() 沿用基类实现，得到“武器”。']
 ]],
 ['Demo:events',[
  ['public event Action<int>',1,'订阅的是谁','界面先执行 health.Changed += Draw。Changed 保存一个接收整数、没有返回值的回调，订阅时还不会调用 Draw。'],
  ['int next =',2,'先算，再决定要不要通知','初始血量 100。Hit(30) 得到 70；Hit(0) 或 Hit(−2) 不改变现有血量，因而不会发出通知。'],
  ['Value = next;',2,'先写入再广播','先保存新血量，再把它传给监听者。若没有监听者，?. 跳过调用。回调里读取 Value 时也能看到新值。']
 ]],
 ['Demo:practice',[
  ['public Weapon(',4,'装配依赖','传入背包和一个发射函数。构造函数只保存它们，这时还不扣弹，也不生成子弹。'],
  ['if ((uint)slot',1,'先验槽位','把负数转成无符号数会得到很大的数，常规未检查上下文中可一起挡住负号和越界。示例把编号 1 当作弹药。'],
  ['if (!bag.Remove',1,'尝试扣除','只剩 1 发时，Remove 成功消耗这一发。若它返回 false，立即结束，下面的发射动作不会执行。'],
  ['fire();',2,'执行效果','成功才调用外部传入的方法。该示例假定发射不会失败，实际项目若有失败分支，需明确预留、退款或丢弃策略。']
 ]],
 ['Demo:hide',[
  ['label.text =',3,'一次设置整段文案','把完整字符串交给 TMP，先隐藏所有可见字符，再让组件更新排版数据。'],
  ['int count = label',2,'拿到文字信息','读排版后的字符数，创建本轮共用的等待指令。这里的字符计数不一定等于用户感知的字形簇数量。'],
  ['label.maxVisibleCharacters = i',2,'只推进可见数量','第一次显示 1 个字符。挂起后从循环继续，显示 2 个。每次显示都不用拼接一份新的长字符串。']
 ]],
 ['InventoryModel.cs',[
  ['public int TryAdd',2,'从调用开始','假设捡到 3 个苹果。id 为 1，amount 为 3。返回值代表尚未装进背包的数量。'],
  ['for (int pass',5,'选择格子','pass 为 0 时只找同类。第一格是苹果，先处理它，遇到空格暂时跳过。'],
  ['int take =',4,'补满第一格','max 为 5，已有 4 个。取 min(1,3) 得 1。写回格子，amount 从 3 变成 2。'],
  ['Changed?.Invoke(i);',1,'通知订阅者','发的是变化的下标 i。面板开着时，Controller 会用这个下标重新读取 Slot。'],
  ['if (s.id !=',5,'第二轮找空格','pass 为 1 时匹配 id 为 0 的空格。放入余下 2 个，amount 变成 0，内层循环停止。'],
  ['return amount;',1,'交还余量','正常装完返回 0。如果没有空格，余下 2 个会交还 ItemPickup。',1],
  ['Changed?.Invoke(from)',2,'移动与交换','Move 修改好两个位置后才分别通知。第一个回调读取数据时，另一个位置也已经写完。'],
  ['Array.Copy(data',3,'读档恢复','上面的整份校验全部通过后才覆盖旧数组。之后逐格通知，让视图与新数据一致。']
 ]],
 ['InventoryController.cs',[
  ['if (active) return',4,'打开','重复打开不会重复注册。按钮意图交给 Click，模型变化交给 Refresh。'],
  ['for (int i = 0; i < bag.Size',3,'补画','把当前全部格子画一次。关闭期间发生的变化也能显示出来。'],
  ['if (selected < 0)',5,'第一次点击','选中非空格时只记下下标，没有移动物品。'],
  ['int from = selected',3,'第二次点击','保存来源并清空选择，再让 Model 校验并移动。'],
  ['active = false',4,'关闭','解除两条监听并忘记旧选择，模型本身仍然存在。']
 ]],
 ['InventoryView.cs',[
  ['int slot = i',2,'绑定按钮','每次循环有独立的 slot，点击时才能取到正确的下标。'],
  ['controller?.Close',3,'交接数据','如果重新绑定，先注销旧控制器。面板已启用就立刻打开。'],
  ['void OnEnable',2,'对称订阅','组件启用与停用分别调用 Open 和 Close。先启用后 Bind 也可以。'],
  ['labels[i].text',1,'更新一格','只是把给定的数据翻译成文字。容量检查由模型负责。']
 ]],
 ['InventoryBootstrap.cs',[
  ['Bag = new InventoryModel',1,'初始化','建立 6 个格子。编号 1 的上限是 5，编号 2 的上限是 1。'],
  ['var save = JsonUtility',2,'读盘','文件内容要先恢复为存档数据，再由 Restore 检查。'],
  ['void Start()',1,'绑定','先拿到模型，再把它交给面板。'],
  ['var data = new SaveData',2,'保存','Snapshot 拿到数组副本，写入当前进度，不写入 UI 对象。']
 ]],
 ['Machine.cs',[
  ['public void Tick(float dt)',6,'每帧入口','先处理死亡，再处理攻击请求，最后只更新当前状态。攻击输入在这一轮用完即清除。'],
  ['if (Current == id',3,'检查目标','重复切同一状态会早退。已经死亡也会早退，所以追加攻击不能重置计时。'],
  ['if (Current.HasValue) states[Current.Value].Exit',3,'交接','退出旧状态，写入新编号，再调用新状态的 Enter。初始化时没有旧状态。'],
  ['public override void Enter()',5,'攻击计时','设为 0.4 秒，逐帧减去 dt。计时结束时才检查此刻有没有移动输入。'],
  ['if (!owner.Moving)',2,'移动','松开就先切回 Idle 并返回。仍在移动时才把这次步长传给移动函数。']
 ]],
 ['PlayerDriver.cs',[
  ['fsm.Add(Mode.Idle',5,'注册','在 Awake 里把普通 C# 状态对象与枚举键配对。控制器持有它们。'],
  ['fsm.Moving =',4,'驱动','把持续输入和瞬时按键分别交给状态机，每帧调用一次 Tick。'],
  ['transform.position +=',1,'落地','状态对象并不直接操作 Transform，这个方法负责实际位移。']
 ]],
 ['BulletPool.cs',[
  ['pool = new ObjectPool',6,'构造池','实例化、归还停用、超量销毁是不同回调。容量 8 没有替你实例化 8 颗子弹。'],
  ['var warm =',3,'预热','同一轮先借满 8 颗，再全部归还。若借一颗立刻还，一直复用一颗就够了。'],
  ['Bullet b = pool.Get',2,'发射','取出空闲子弹，把发射位置和速度交给 Launch。池空时执行创建回调。'],
  ['public void Return',2,'归还','Release 把实例还给池。Clear 只会处理当前空闲的对象。']
 ]],
 ['Bullet.cs',[
  ['owner = source',6,'复位','先重写所有发射数据，最后再激活，防止启用时读到旧值。'],
  ['life -=',2,'到期','每一帧减少剩余寿命，到期和碰撞最终都走 Finish。'],
  ['if (!leased)',6,'防重复','先把 leased 设为 false，再归还。第二次回调进入时无法再次归还。']
 ]],
 ['Door.cs',[
  ['public static event',2,'发布','按钮把门号传到 Open，只有这里能触发 Requested。'],
  ['void OnEnable()',2,'监听','当组件可用时订阅，停用时解除。'],
  ['if (id == target)',1,'选择目标','只有门号相同的组件会隐藏自己的门板，挂监听的父物体仍然工作。']
 ]],
 ['Search.cs',[
  ['bool Passable',4,'先查起终点','下标是 grid[y,x]，访问前先查边界。起点在墙里也不能出发。若起点和目标是同一个合法格子，答案就是这一个格子。'],
  ['int H(',4,'估计代价','H 是到目标的曼哈顿距离。open 存候选，cost 存已知最小代价，prev 存来路。'],
  ['int best =',5,'挑一个扩展','逐个对照 g+h。这里只为读码直观而使用线性扫描。'],
  ['long g = cost',6,'更新来路','如果经过 p 到邻格更便宜，就改写代价和前驱，再把它加入候选。'],
  ['if (p == goal)',6,'倒着找路径','取出目标后沿 prev 一直回到起点，再反转输出。不是一看见终点就停止。']
 ]],
 ['Demo:basic',[
  ['if (!int.TryParse',1,'读输入','输入 4。解析成功，条件取反后为 false，所以继续执行。'],
  ['foreach (int a',2,'第一轮','a 先取 0。先算 Damage(4, Critical)，拿到返回值再减护甲。'],
  ['case Hit.Critical',1,'进入函数','暴击分支返回 4×2。return 只离开 Damage，主函数中的循环继续。'],
  ['Console.WriteLine(Math.Max',1,'打印三次','护甲依次是 0、3、7，输出 8、5、1。把输入换成 2，最后一项会被截成 0。']
 ]],
 ['Demo:delegateLab',[
  ['Action<int> warn',3,'先订阅','Draw 先注册，warn 后注册。warn 在真正被调用时读取 limit。'],
  ['Changed?.Invoke(25)',1,'第一次通知','25 小于 30。先打印 HP 25，再打印低血量。'],
  ['limit = 10;',2,'仍是同一个闭包','25 已经不小于新的阈值 10。只打印 HP 25。'],
  ['Changed -= Draw',3,'移除监听者','只剩 warn。8 小于 10，打印低血量，最后把 warn 也移除。']
 ]],
 ['Demo:protocol',[
  ['if (buf.Count < 4)',1,'只收到两个字节','不足 4 字节，连长度都读不完。直接返回，缓冲保留。'],
  ['uint n =',3,'现在共 6 字节','前四字节 00 00 00 03 表示正文长 3。先拒绝超出限制的长度。'],
  ['if (buf.Count - 4',1,'正文还缺 1 字节','已有 6−4=2 字节。再次返回 false 不会删除已收到的数据。'],
  ['body = new byte',4,'收到第 7 字节','从偏移 4 复制 3 个字节，只移除前 7 个字节。下一条消息的部分头继续保留。']
 ]],
 ['实验.py',[
  ['if re.fullmatch',3,'先判断输入','纯问候在这里返回，无需加载问答技能。'],
  ['prompt, rules =',3,'按需读取','拿到规则后，先通过本地检索形成候选。'],
  ['if not hits:',4,'区分没有结果和需要重排','没有命中时直接结束。多候选且重排模型可用时才继续筛选。']
 ]],
 ['skill_loader.py',[
  ['def index_block',5,'只列索引','这一部分会常驻。索引只需让宿主判断有没有合适的技能。'],
  ['lines.append(',2,'列出技能名','把名称、说明与触发条件写到每一行，还没有把整个正文放进去。'],
  ['s = self.get(name)',3,'实际读取','从注册表取指定技能，先检查名称是否有效，再在允许的文件范围内读取。']
 ]]
]
function attachCodeWalks(){
 for(const code of $$('#page .part .code')){
  const name=code.querySelector('.sampleTop').firstChild.textContent
  const pre=code.querySelector('pre'),lines=[...pre.children]
  const item=readingGuides.find(([key])=>key===name||key==='Demo:'+a.id&&lines.length>=12)
  if(!item){annotateSnippet(code,lines,name);continue}
  const stops=item[1].map(([match,n,t,note,skip=0])=>{
   const i=lines.map((l,j)=>l.textContent.includes(match)?j:-1).filter(j=>j>=0)[skip]
   return {i,n,t,note}
  })
  if(stops.some(x=>x.i==null)){console.warn('导读锚点未找到',name);continue}
  const bar=document.createElement('div')
  bar.className='codeGuide'
  code.insertBefore(bar,pre)
  let at=0,full=false
  const step=(index,expand=false,mark=true)=>{
   at=index;full=expand
   const v=stops[index],lo=Math.max(0,v.i-2),hi=Math.min(lines.length,Math.max(lo+9,v.i+v.n+2))
   const num=lines[v.i].dataset.n
   bar.innerHTML='<div class="guideTitle"><b>'+esc(v.t)+'</b><small>第 '+num+' 行　·　'+(at+1)+' / '+stops.length+'</small><div>'+
    '<button data-walk="back" '+(at?'':'disabled')+'>上一步</button><button data-walk="next">'+(at+1===stops.length?'从头看':'下一步')+'</button></div></div><p>'+esc(v.note)+'</p>'+
    '<button data-walk="expand">'+(full?'只看附近代码':'展开全部 '+lines.length+' 行')+'</button>'
   lines.forEach((l,j)=>{
    l.hidden=!full&&(j<lo||j>=hi)
    if(mark)l.classList.toggle('hi',j>=v.i&&j<v.i+v.n)
   })
   pre.scrollTop=0;pre.scrollLeft=0
   if(full)pre.scrollTop=Math.max(0,lo*parseFloat(getComputedStyle(pre).lineHeight))
  }
  code.querySelector('[data-do=copy]').textContent='复制全部'
  bar.onclick=e=>{
   const b=e.target.closest('[data-walk]')
   if(!b)return
   const k=b.dataset.walk
   step(k==='expand'?at:k==='next'?(at+1)%stops.length:Math.max(at-1,0),k==='expand'?!full:full)
   if(!e.detail)bar.querySelector('[data-walk="'+k+'"]')?.focus({preventScroll:true})
  }
  code.showSourceLine=(n,active)=>{
   let i=stops.findIndex(x=>n>=x.i&&n<x.i+x.n)
   if(i<0){
    if(!active)return
    step(at,true,false)
    bar.querySelector('.guideTitle b').textContent='演示对应位置'
    bar.querySelector('.guideTitle small').textContent='第 '+lines[n].dataset.n+' 行'
    bar.querySelector('p').textContent='高亮处与刚才的操作对应。先看它读了哪些变量，再找下一处写入或通知。'
    bar.querySelector('[data-walk="expand"]').textContent='回到分步导读'
   }else step(i,false,false)
  }
  step(0)
 }
}

// 短片段不裁行。先读完整段，再按需要展开一个能手算的例子。
const snippetNotes=[
 ['Debug.unityLogger.logEnabled = false','关闭统一日志','参数是一次耗时计算，关掉输出就省去这个调用了吗？','普通方法在调用前先计算实参。即使日志器不输出，插值字符串或昂贵的组装函数仍可能执行。要省去这部分开销，先判断开关或使用下方条件方法。'],
 ['if row["id"] in seen','按编号去重','同一次调用里，两行 ID 相同但标签不同，标签会被计两次吗？','不会。第一行把 ID 加入集合。第二行遇到相同 ID 就 continue，因此保留先出现的标签。每次调用若都不传 seen，函数会重新创建集合。'],
 ['public void OnClick() => DoorEvents','按钮转发请求','场景里有 5 扇门，OnClick 要知道所有门的引用吗？','不需要。按钮只发目标编号。具体门由监听者匹配编号。若一次按下就转发了 5 次，先排查 Inspector 和运行时是否重复绑定。'],
 ['System.Lazy<Catalog>','延迟初始化','只加载了类型，但一次也没读 Instance，会创建 Catalog 吗？','Lazy 容器可以先存在，构造 Catalog 的表达式等到第一次读取 Value 才执行。后续读取会拿到同一个实例。'],
 ['factories["slime"]','注册与创建','注册 slime 这一行执行时，场景会多出怪物吗？','此时只保存创建函数。找到对应的 spawn 并执行 spawn()，才真正实例化，随后设置位置。查不到键时不会进入下面的语句。'],
 ['Func<int,int> armor','叠加伤害规则','先减护甲和先算易伤，20 点伤害会相差多少？','当前先减 5 再翻倍，得到 30。若先翻倍再减 5，得到 35。策划要求的结算顺序也属于规则。'],
 ['Profiler.BeginSample(','成对采样','如果 RefreshInventory 中途抛出异常会怎样？','离开 try 时仍会执行 finally，让样本结束。异常继续向上传播，避免丢掉故障信息。'],
 ['Refresh.Auto()','自动结束采样','using 在这里和第一行的 using 一样吗？','文件开头引入命名空间。方法里这个 using 在离开作用域时释放采样句柄，配对结束标记。'],
 ['yield return Gap','定时刷新','启动 Pulse 后要先等半秒才刷新吗？','调用 StartCoroutine 后会执行到第一次挂起，先刷新一次。以后才按缩放后的游戏时间等待，并在满足条件的帧继续。'],
 ['Debug.unityLogger.filterLogType','按级别过滤','普通发布版还看得到错误吗？','这里发布版阈值为 Warning，会保留警告和错误等较严重消息。若另把 logEnabled 关掉，该日志器就不再输出。'],
 ['Conditional("DEVELOPMENT_BUILD")','按编译符号省略调用','两个 Conditional 都写上，需要同时定义两个符号吗？','任意一个匹配就保留调用。两者都未定义，编译器就省略调用及其参数求值。所以不能把扣金币之类的业务逻辑放进日志参数。'],
 ['body.MovePosition','物理步移动','速度每秒 6 米，固定步长 0.02 秒，满幅输入一次走多远？','目标位移长度为 6 × 0.02 = 0.12 米。ClampMagnitude 把过长的对角输入压到 1，较小的摇杆输入仍保留原长度。实际位置还可能受碰撞约束。'],
 ['Mathf.Exp(-damping','随帧长平滑','如果这一帧比上一帧更长，权重会怎样？','当 damping 大于 0 时，帧越长，指数项越小，t 越大。目标固定时，按同一段真实时间比较，误差衰减更接近一致。'],
 ['Bullet b = pool.Get()','发射接口','这里每次开火都会新建子弹吗？','先从池中获取。如果池有可用对象，此处只会复用。Launch 负责覆盖上一次的状态，调用方要保证方向合法。'],
 ['int index = first + i','复用固定高度的行','向上多保留一行，滚动偏移为 205，行高为 50，第 0 个行对象绑定谁？','可视区域从下标 4 开始，上方缓冲从 3 开始。所以第 0 个行对象绑定数据 3。行对象的序号和实际物品下标会分开变化。'],
 ['object saved = hp','拆箱前先看盒内类型','hp 改成 3 以后，before 为什么还是 10？','保存时装箱了当时的 int 值 10。改原变量不会动到盒里的副本。转成 long 前要先按 int 拆箱，再做数值转换。'],
 ['Coins operator +','返回新值','两份金额相加会写回左边吗？','这个运算符返回新的 Coins。执行 a + b 不会改 a，若要更新需要显式接收结果，例如 a = a + b。'],
 ['sb.Clear();','复用字符串缓冲','如果不 Clear，第二次拼接会带上什么？','上一次的文案仍留在同一个缓冲里。Clear 重置有效长度，通常可以复用容量。ToString 仍会生成结果字符串。'],
 ['#if UNITY_EDITOR','限定编译范围','为什么开发包里看不到这条日志？','UNITY_EDITOR 指的是编辑器。若要让开发构建也包含这段代码，需要将 DEVELOPMENT_BUILD 也纳入条件。'],
 ['T item = new T();','泛型约束','编译器怎么知道 T 有 Reset？','where 的 IReset 约束保证这个成员存在。new() 约束让方法能创建该类型。调用 Fresh<某类>() 时，编译器先检查它是否满足两条要求。'],
 ['Action<string> print = log','生产者与消费者','打印方法能接受任意 object，可以交给只会传 string 的调用方吗？','可以。这里每次递给方法的都是字符串，对能处理任意对象的方法是安全的。反过来不行，因为调用方还可能传整数。'],
 ['counts.TryGetValue','计数和去重','连续记录两次编号 101，数量和 first 怎样变化？','在同一个字典和集合上重复操作。第一次找不到，old 为 0，写入 1，Add 返回 true。第二次 old 为 1，写入 2，Add 返回 false。'],
 ['yield return x;','按需枚举','给出 [−1, 2, 4]，调用方法后只取第一个有效值，会检查 4 吗？','只创建迭代器时还没有遍历。第一次移动跳过 −1，在 2 处交出结果并暂停。如果调用者就此结束，4 不会被读取。'],
 ['Rule half =','传递函数','half 和 half(8) 能当作同一种东西传给 Apply 吗？','half 是能接收 int 并返回 int 的委托。half(8) 已经调用了方法，得到值 4。Apply 的第二个参数要的是待调用的规则。'],
 ['Action read =','闭包延后读取','想打印定义回调时的 1，应该改变哪一行？','先写 int snapshot = count，让 Lambda 读取 snapshot，并且之后不再改它。原代码在回调执行时才读取 count，所以打印 3。'],
 ['method.Invoke(','反射调用','第一个字符串和数组里的字符串分别给谁？','调用目标是 bag_01。传给 StartsWith 的参数是 bag。结果等价于调用对应重载检查前缀，返回 true，被装箱为 object。'],
 ['IsEmpty(this int','扩展方法','count.IsEmpty() 最后调用了什么？','编译器可以把它解析为 CountExtensions.IsEmpty(count)。数值 0 返回 true，其他值返回 false。'],
 ['res.EnsureSuccessStatusCode','异步请求','服务器返回 404，下一行还会按成功结果读取正文吗？','不会。这行检查状态码，非成功响应会抛出异常。离开 using 时释放响应对象，调用方等待任务时应处理取消和失败。'],
 ['int index = i;','循环内独立变量','去掉 index，让所有回调直接读 i，会打印什么？','如果把回调保留到 for 循环结束再统一执行，五次都会读到同一个已变成 5 的 i。保留局部 index 后才依次为 0、1、2、3、4。'],
 ['Bag first =','统一拿锁顺序','A 的编号为 7，B 的编号为 2。两条相反方向的转账先拿谁？','两边都先拿 2 对应的锁，再拿 7。前提是每个对象有稳定且唯一的编号，所有转账入口遵守同一顺序。'],
 ['if (a[read] != 0)','读写指针','输入 [0, 3, 0, 5] 时，读到 5 之前 write 在哪？','write 只在接纳非零项时前进。此时只接纳过 3，write 为 1。把 5 写入下标 1，最后从下标 2 开始补 0。']
]
function annotateSnippet(code,lines,name){
 if(!['C# · 示例片段','Python'].includes(name)&&!name.endsWith('.cs'))return
 const note=snippetNotes.find(([mark])=>lines.some(el=>el.textContent.includes(mark)))
 if(!note)return
 const target=lines.find(el=>el.textContent.includes(note[0]))
 if(name==='C# · 示例片段')code.querySelector('.sampleTop').firstChild.textContent='C# · '+note[1]+'（片段）'
 const d=document.createElement('details')
 d.className='readAlong'
 d.innerHTML='<summary>'+esc(note[2])+'</summary><div>看第 '+target.dataset.n+' 行。'+esc(note[3])+'</div>'
 d.ontoggle=()=>target.classList.toggle('hi',d.open)
 code.append(d)
}
