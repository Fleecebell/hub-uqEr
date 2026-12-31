<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer"><title>AI 课程实验与求职练习</title><style>*{box-sizing:border-box} :root{--ink:#192f35;--fade:#5a6f73;--paper:#fffefa;--teal:#096a59;--pale:#e7f4ed;--edge:#dde6e1;--rail:251px;--text:17px;--mono:Consolas,'Courier New',monospace;--top:60px}
html{scroll-padding-top:130px}body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.65 "Segoe UI","PingFang SC","Microsoft YaHei",system-ui,sans-serif;-webkit-font-smoothing:antialiased}button,input,select,textarea{color:inherit;font:inherit}button,a,summary{-webkit-tap-highlight-color:transparent}button{border:0;background:none;cursor:pointer;padding:0}button:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #d88c28;outline-offset:2px}a{color:var(--teal);text-decoration:none}button:hover,a:hover{color:#068569}svg{flex:none;vertical-align:middle}small,.tip{font-size:13px;color:var(--fade);line-height:1.65}h1,h2,h3,p,figure{margin:0}h1,h2,h3{line-height:1.45;text-wrap:pretty}b,strong,h2,h3{font-weight:650}::selection{background:#b8e5d7;color:#18292b}#rail{position:fixed;inset:0 auto 0 0;width:var(--rail);background:#102f31;color:#d7e6e2;display:flex;flex-direction:column;z-index:8}.brand{display:flex;align-items:center;gap:13px;padding:25px 22px 21px;color:white;line-height:1.4;font-size:19px;font-weight:650;letter-spacing:.05em}.brand small{display:block;font-size:12px;font-weight:400;color:#a3c4bd;letter-spacing:.08em;margin-top:3px}#catalog{padding:0 13px 20px;overflow:auto;scrollbar-width:thin;scrollbar-color:#34605e transparent;flex:1}#catalog a{display:flex;align-items:center;gap:12px;color:#d3e3df;padding:9px 12px;font-size:14px;border-radius:7px;line-height:1.6;margin:2px 0;transition:background .2s}#catalog a:hover{background:#204446;color:white}#catalog a.active{background:#23584f;color:#fff;font-weight:600;box-shadow:inset 3px 0 #80e4bd}#catalog a span{color:#94b8b1;font:13px var(--mono);width:19px;text-align:center}#catalog a.active span{color:#97f4d1}#catalog a em{margin-left:auto;font-size:12px;font-style:normal;color:#a8ede1}#catalog a.active em{color:#9ef1d4}#catalog a.special{margin:4px 0;padding-left:13px;font-weight:550}#catalog .label{font-size:11px;font-weight:600;color:#91b6b0;letter-spacing:.16em;padding:20px 13px 5px}#catalog hr{margin:13px 10px 10px;border:0;border-top:1px solid #ffffff1c}.bottom{padding:16px 24px 23px;border-top:1px solid #ffffff1c;color:#a9c8c2;font-size:13px}#progress{display:flex;justify-content:space-between}#progress b{color:#e3f9f3}.track{height:4px;border-radius:6px;background:#345453;margin-top:11px}.track b{display:block;height:100%;border-radius:6px;background:#8eded0}
#page{margin-left:var(--rail)}header{height:var(--top);padding:0 clamp(22px,4.2vw,82px);border-bottom:1px solid var(--edge);display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:5;background:#fffefaef;backdrop-filter:blur(15px)}#crumb{display:flex;align-items:center;gap:11px;color:var(--fade);font-size:13px}#crumb b{font-weight:550;color:var(--ink)}#crumb i{font-style:normal;color:#b5c2bd}.tools{display:flex;gap:14px;align-items:center}.tools button{display:flex;align-items:center;justify-content:center;gap:7px;height:34px;min-width:30px;color:#3f585d}.tools button:hover{color:var(--teal)}#search{font-size:13px;border:1px solid var(--edge);padding:0 9px 0 12px;border-radius:8px;background:#f7f9f6;min-width:221px;color:#5c7276;justify-content:start}kbd{font:12px var(--mono);border:1px solid #d5deda;border-radius:4px;background:white;padding:2px 5px;margin-left:auto}#font{font-weight:600;font-size:17px}#xrail,#menu{display:none}
main{max-width:1230px;margin:auto;padding:0 clamp(24px,4.2vw,82px) 70px}#hero{display:flex;position:relative;align-items:center;gap:25px;padding:37px 0 33px;overflow:hidden}.intro{flex:1;position:relative;z-index:1}.kicker{display:flex;gap:12px;align-items:center;color:var(--teal);font-size:13px;font-weight:600;letter-spacing:.06em}.kicker b{font:600 13px var(--mono);letter-spacing:.08em}.kicker i{width:23px;height:1px;background:#8fb6a7}h1{font-size:clamp(32px,3.3vw,48px);letter-spacing:-.035em;line-height:1.28;margin:12px 0}#hero p{color:#4d6467;font-size:16px;max-width:635px;line-height:1.85}.wave{width:34%;max-width:344px}.wave svg{width:100%;overflow:visible}.wave .dot{animation:drift 5s ease-in-out infinite alternate}@keyframes drift{to{transform:translateY(-6px)}}#tabs{display:flex;gap:clamp(14px,2.35vw,44px);align-items:center;border-bottom:1px solid #d4e0da;z-index:4;background:var(--paper);position:sticky;top:var(--top);overflow:auto;scrollbar-width:none}#tabs a{display:flex;gap:7px;align-items:center;font-size:15px;font-weight:550;white-space:nowrap;color:#5e7174;padding:13px 0 15px;position:relative}#tabs a.on,#tabs a:hover{color:var(--teal)}#tabs a.on:after{content:"";position:absolute;bottom:0;left:0;right:0;height:3px;background:var(--teal);border-radius:3px}#layout{display:grid;grid-template-columns:minmax(0,1fr) 197px;align-items:start;gap:clamp(36px,4vw,75px);padding-top:31px}#content{min-width:0;font-size:var(--text);overflow-wrap:anywhere}#toc{position:sticky;top:calc(var(--top) + 88px);max-height:calc(100vh - var(--top) - 110px);overflow:auto;scrollbar-width:thin}#toc h4{margin:0 0 12px;font-size:14px;display:flex;align-items:center;gap:8px}#toc a{display:block;padding:5px 8px 5px 15px;border-left:1.5px solid var(--edge);color:var(--fade);font-size:13px;line-height:1.65}#toc a.hot,#toc a:hover{color:var(--teal);border-left:2px solid var(--teal);font-weight:600}#toc hr{border:0;border-top:1px solid var(--edge);margin:20px 0}#toc .mark,#toc .save{display:flex;gap:8px;color:var(--teal);align-items:center;font-size:14px;margin:12px 0}.mark[aria-pressed=true]{font-weight:bold}.chapter{margin:0 0 38px}.chapter + .chapter{border-top:1px solid var(--edge);padding-top:27px}.chapter h2,.heading{font-size:1.38em;margin:0 0 17px;letter-spacing:-.02em}.chapter h3{font-size:1.11em;margin:25px 0 10px;color:#194d49}.chapter p,article>p,.reading p{line-height:1.96;margin:12px 0;color:#283f45;white-space:pre-line}.chapter .dot{position:relative;padding-left:19px;margin:6px 0}.dot:before{content:"";background:#229680;width:6px;height:6px;border-radius:50%;position:absolute;top:.85em;left:1px}.chapter .foot,.chapter .caption{font-size:13px;color:var(--fade);line-height:1.75}.chapter .caption{text-align:center;margin:7px 0 21px}.chapter .foot{padding:14px 0 0}.cap{color:var(--teal);font-size:13px;font-weight:600;letter-spacing:.08em;display:inline-flex;gap:8px;align-items:center;margin-bottom:7px}.pic{display:block;margin:22px auto 5px;max-width:100%;cursor:zoom-in;background:white}.pic img{display:block;max-width:100%;max-height:580px;object-fit:contain;border-radius:7px;border:1px solid var(--edge)}.tbl{overflow:auto;margin:18px 0;border-radius:9px;border:1px solid var(--edge);background:white}table{border-collapse:collapse;font-size:.87em;text-align:left;width:100%;font-variant-numeric:tabular-nums;line-height:1.7}th,td{padding:11px 13px;min-width:65px;vertical-align:top;word-break:normal;overflow-wrap:anywhere}th{color:#24594f;font-weight:650;background:#ecf5ef}td{border-top:1px solid #e4eae7}tr:nth-child(2n) td{background:#f9fbf9}pre,.reader{font:14px/1.75 var(--mono),'Microsoft YaHei',monospace;overflow:auto;background:#142f34;color:#e1f2ec;padding:17px;border-radius:10px;margin:13px 0;tab-size:4;white-space:pre-wrap;overflow-wrap:anywhere}.reader{background:#f3f7f4;color:var(--ink);font:15px/1.85 "Microsoft YaHei",sans-serif}.lab{background:linear-gradient(118deg,#f1f8f4,#f7faf5 88%);border:1px solid #c9e2d7;padding:23px 28px 21px;border-radius:16px;margin:0 0 33px;position:relative}.labcap{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--teal);font-weight:650;letter-spacing:.035em}.labcap .line{flex:1;height:1px;background:#d9e7df;margin:0 7px}.labcap small{color:#57776e;font-size:12px;font-weight:400}.lab h2{font-size:1.28em;margin:12px 0 16px;line-height:1.45}.scene{display:flex;gap:20px;align-items:center;margin:12px 0 18px}.scene b{font-size:1.06em}.seg{display:flex;gap:6px;flex-wrap:wrap;margin:13px 0 17px}.seg button,.lightbtn{font-size:14px;padding:6px 15px;border-radius:7px;border:1px solid #ccded5;background:#ffffffc9;color:#385854;font-weight:500}.seg button[aria-pressed=true],.solid{background:var(--teal);color:white;border-color:var(--teal)}.seg button:hover,.lightbtn:hover{border-color:#1d8d78}.solid,.soft{display:inline-flex;align-items:center;justify-content:center;font-size:14px;padding:10px 17px;border-radius:8px;font-weight:600;gap:7px}.solid:hover{background:#155149;color:white}.soft{color:var(--teal);background:var(--pale)}.steps{display:flex;align-items:center;gap:12px;margin:14px 0}.steps div{background:white;border-radius:10px;box-shadow:0 2px 3px #0a433007;border:1px solid #dce8e0;padding:13px 19px;flex:1;min-height:83px;display:flex;justify-content:center;flex-direction:column}.steps div:last-child{flex:1.7}.steps strong{font-size:1.08em;color:#185f52}.steps svg{width:11%;stroke:#7fb2a0;stroke-width:1.5;fill:none}.steps circle{fill:#09866b;stroke:none;animation:move 2.5s ease-in-out infinite}@keyframes move{from{cx:3px}to{cx:69px}}.finding{font-size:.91em;line-height:1.8;color:#30554e;margin:13px 0 0}.finding b{color:var(--teal)}.tip{margin:10px 0 0}.slider{display:grid;grid-template-columns:1fr auto;align-items:center;gap:5px 10px;font-size:.91em;margin:14px 0}.slider input{width:100%;grid-column:1/3;accent-color:var(--teal);cursor:pointer;margin:3px 0}.slider output{font:600 16px var(--mono);color:var(--teal)}.flow,.stats,.cells{display:flex;align-items:stretch;gap:8px;margin:14px 0;flex-wrap:wrap}.flow>div,.stats>div,.cells>div{text-align:center;flex:1;display:flex;flex-direction:column;justify-content:center;align-items:center;padding:12px 5px;border:1px solid var(--edge);border-radius:9px;background:white;line-height:1.55}.flow i{font-style:normal;color:#638880;align-self:center}.flow>div{font-size:.92em}.stats strong{font-size:1.25em;font-variant-numeric:tabular-nums;color:#145f4e}.cells{gap:4px}.cells>div{min-width:35px}.cells .current{color:white;background:#174f47}.cells .current small{color:#fbf4db}.cells .ok{background:#ddf0e5}.cells .bad{background:#fff0dc}.matrix{margin:10px auto;max-width:486px}.matrix div{display:grid;grid-template-columns:1.6fr repeat(4,1fr) 1.6fr;padding:4px;gap:5px;text-align:center;align-items:center}.matrix .selected{outline:1.5px solid var(--teal);border-radius:7px}.matrix b{padding:4px;background:#bfe6d4;border-radius:4px;font-weight:550}.matrix .off{background:#e3ebe7;color:#788d85}.matrix .leak{background:#f6cd8d}.chart{width:100%;max-width:600px;display:block;margin:auto}.bars>div{display:grid;grid-template-columns:95px auto 59px;align-items:center;font-size:14px;gap:10px}.bars i{background:#dfebe5;height:9px;border-radius:10px}.bars b{display:block;height:100%;background:#26947c;border-radius:12px;transition:width .2s}.bars strong{text-align:right;font:14px var(--mono)}
details{border-bottom:1px solid var(--edge)}summary{cursor:pointer;padding:15px 0;font-weight:550;list-style:none;display:flex;align-items:baseline;justify-content:space-between;gap:12px}summary::-webkit-details-marker{display:none}summary:after{content:'＋';font-size:15px;color:var(--teal);flex:none}details[open]>summary:after{content:'−'}summary:hover{color:var(--teal)}.ask,.cmd{background:#f4f7f4;border:0;border-left:3px solid #aecfbe;padding:0 16px;font-size:.93em;margin-top:15px;border-radius:3px 8px 8px 3px}.ask p,.cmd pre{padding-bottom:16px;margin-top:0}.cmd{background:#fbf6ec;border-color:#e3c688}.cmd summary{font-size:14px}.item{padding:0 0 18px;font-size:.95em}.filebtn,.hit{display:block;width:100%;text-align:left;padding:13px 4px;border-bottom:1px solid var(--edge);font-size:15px;line-height:1.65}.filebtn:hover,.hit:hover{background:#f1f7f3}.filebtn small,.hit small{display:block}.filebtn b{font-family:var(--mono),'Microsoft YaHei';font-size:15px}.filebtn span{display:block;color:#375d56;font-size:14px}.codefile{font-size:13px;color:#56716a;display:flex;align-items:center;justify-content:space-between;gap:12px}.codefile button{flex:none;color:var(--teal);font-weight:600}.codeview{padding:12px 0;white-space:pre;max-height:64vh;overscroll-behavior:contain;overflow:auto;font-size:13.5px}.codeview span{display:block;min-width:100%;width:max-content;padding:0 16px 0 0}.codeview i{display:inline-block;text-align:right;color:#91aca7;width:49px;padding-right:14px;font-style:normal;user-select:none}.codeview em{font-style:normal;color:#a1c9bc}.codeview b{color:#ffc77d;font-weight:500}.codeview .lit{background:#31524c;box-shadow:inset 2px 0 #ffc77d}.searchbar,select,textarea{width:100%;background:white;border:1px solid #cddbd4;border-radius:8px;padding:11px 14px;font-size:15px;margin:10px 0}input:focus,textarea:focus,select:focus{outline:2px solid #42a88d}textarea{min-height:175px;resize:vertical}dialog{border:1px solid var(--edge);border-radius:16px;max-width:min(720px,94vw);width:100%;background:var(--paper);padding:0;color:var(--ink);box-shadow:0 30px 95px #102f3140}dialog::backdrop{background:#09242783;backdrop-filter:blur(3px)}body:has(dialog[open]){overflow:hidden}#mhead{display:flex;justify-content:space-between;align-items:center;gap:20px;padding:14px 23px;border-bottom:1px solid var(--edge);font-size:17px;overflow-wrap:anywhere}#mbody{padding:15px 24px 24px;max-height:73vh;overflow:auto;overscroll-behavior:contain;overflow-wrap:anywhere}#close,#xrail{font-size:26px;line-height:1.1}dialog.wide{max-width:min(1100px,96vw)}dialog.photo{max-width:96vw;width:fit-content}dialog.photo #mbody{max-height:82vh;padding:0;text-align:center}dialog.photo img{display:block;max-width:100%;max-height:81vh;cursor:zoom-in;margin:auto}dialog.photo img.full{max-width:none;max-height:none;cursor:zoom-out}#toast{position:fixed;bottom:30px;left:50%;transform:translateX(-50%);background:#153e3a;color:white;padding:10px 21px;border-radius:9px;z-index:12;pointer-events:none;opacity:0;transition:opacity .2s}#toast.show{opacity:1}.row{display:flex;align-items:center;flex-wrap:wrap;gap:9px}.row.end{margin-top:38px;padding-top:24px;border-top:1px solid var(--edge);justify-content:space-between}.desc{padding:15px 19px;background:#f8f4e9;border-radius:10px;color:#72552d;font-size:15px;line-height:1.85;margin:10px 0 23px}.path{font-size:14px;color:#71827f;margin:0 0 20px;line-height:1.8}.badge{display:inline-flex;align-items:center;gap:5px;border-radius:6px;color:var(--teal);background:var(--pale);font-size:13px;padding:4px 9px}.pages summary{justify-content:flex-start;font-size:15px}.pages summary:after{margin-left:auto}.pages .num{color:var(--teal);font:13px var(--mono);flex:none}.slide{padding:6px 14px 17px;margin:4px 0 15px;border-left:3px solid #c9e4d6}.slide p{font-size:.89em;line-height:1.7;margin:7px 0}.quiz summary{align-items:baseline}.quiz summary span{color:var(--teal);font:14px var(--mono);flex:none}.quiz summary b{margin-right:auto;font-weight:550}.quiz .item{padding-left:29px}.quiz .tip{margin:12px 0}.reviewed{color:#237261}.booked{background:#fcf3db;border-color:#e8ce9c;color:#865819}#toc .toclist{max-height:51vh;overflow:auto;scrollbar-width:thin}.mobiletools{display:none}.hide,[hidden]{display:none!important}
@media(min-width:1600px){:root{--rail:285px}main{max-width:1320px}#catalog a{font-size:15px;padding:10px 15px}.lab{padding:28px 35px}}
@media(max-height:850px) and (min-width:861px){.brand{padding:18px 21px 13px}#catalog a{padding-top:7px;padding-bottom:7px}#catalog .label{padding-top:12px}.bottom{padding:12px 23px 15px}}
@media(max-width:1180px){:root{--rail:228px}#layout{grid-template-columns:minmax(0,1fr)}#toc{display:none}.mobiletools{display:flex;flex-wrap:wrap;gap:15px;margin:0 0 20px;font-size:14px;color:var(--teal)}#hero p{font-size:15px}.wave{width:27%}main{max-width:970px}.lab{padding:22px}#catalog a{gap:8px}#catalog{padding:0 10px 15px}}
@media(max-width:860px){:root{--rail:259px;--top:54px}#rail{transform:translateX(-101%);transition:transform .18s}body.open #rail{transform:none}body.open{overflow:hidden}body.open #veil{display:block;position:fixed;inset:0;background:#082b3099;z-index:7}#page{margin:0}#menu,#xrail{display:block}#xrail{margin-left:auto}#crumb{margin-right:auto;margin-left:15px}#hero{padding:28px 0}main,header{padding-left:5vw;padding-right:5vw}#tabs{gap:26px}#layout{padding-top:22px}}
@media(max-width:630px){#search{min-width:30px;background:none;border:none;padding:0}#search span,kbd,.wave,#crumb .pre{display:none}.tools{gap:8px}.tools button{width:29px}#crumb{gap:6px;font-size:12px;margin-left:11px}#tabs{gap:20px}#tabs a{font-size:14px;padding:12px 0}#tabs a svg{display:none}.lab{padding:17px 14px;border-radius:12px}.lab h2{font-size:1.14em}.scene{gap:10px;flex-wrap:wrap}.scene b{font-size:.99em}.steps div{padding:11px;min-height:77px;font-size:14px}.steps{gap:6px}.seg button,.lightbtn{padding:6px 10px;font-size:13px}.steps svg{width:8%}.chapter h2{font-size:1.23em}.tbl table{min-width:360px;font-size:14px}.tbl td,.tbl th{padding:8px;min-width:48px}.quiz .item{padding-left:0}.matrix b{font-size:14px}.matrix div{gap:3px}.matrix small{font-size:11px}.stats strong{font-size:1em}.flow i{display:none}.flow>div{font-size:14px}.bars>div{grid-template-columns:77px auto 55px}.codeview{font-size:12px}.codeview i{width:36px;padding-right:7px}.codefile{font-size:12px}#mbody{padding:12px 14px 20px}.mobiletools{font-size:13px}#hero p{font-size:15px}.kicker{font-size:12px}#hero{padding:23px 0 18px}.row.end{gap:14px}.cells>div{min-width:37px}.labcap{font-size:12px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
@media print{#rail,header,#tabs,#toc,.wave,.mobiletools,.row.end,#toast,.codefile button,.tip button,.quiz .row,dialog{display:none!important}#page{margin:0}#layout{display:block}main{padding:0}#hero{padding:0}#content{font-size:11pt}.lab,.tbl,.pic,.quiz,.ask{break-inside:avoid}pre,.codeview,.codeview span,.tbl{white-space:pre-wrap;overflow:visible;max-height:none;width:100%;background:white;color:#182e31}.codeview b,.codeview em{color:inherit}h2,h3{break-after:avoid}#layout{padding:0}.pic img{max-height:450px}body{background:white}button{print-color-adjust:exact}}

@media(min-width:861px) and (max-height:995px){.brand{padding:18px 22px 13px}#catalog a{padding-top:clamp(5px,calc(3.4vh - 23px),8px);padding-bottom:clamp(5px,calc(3.4vh - 23px),8px)}#catalog .label{padding-top:12px}#catalog hr{margin:8px 10px 3px}.bottom{padding:13px 24px 16px}#toc .toclist{max-height:calc(100vh - 328px)}}
@media(min-width:861px) and (max-height:820px){#catalog a{padding-top:5px;padding-bottom:5px}#catalog .label{padding-top:9px}#catalog a.special{margin:1px 0}.bottom{padding:10px 24px 12px}.brand{padding:13px 21px 12px}#catalog{padding-bottom:6px}}
@media(max-width:860px){#rail{transition:none}body.open #rail{transition:transform .15s}}
@media(max-width:630px){#experiment .tbl table{min-width:0;font-size:12px}#experiment .tbl th,#experiment .tbl td{padding:6px 4px;min-width:0}.lab .cells{display:grid;grid-template-columns:repeat(auto-fit,minmax(38px,1fr))}.lab .cells>div{min-width:0}.lab .cells>div b{font-size:15px}.chapter p{line-height:1.9}.flow>div{padding:8px 3px}}
#mbody .codeview{max-height:49vh}.pic img{height:auto}.pic{overflow:hidden}.chapter .cmd[open]{padding-bottom:9px}


.term{color:#0a6b59;display:inline;font:inherit;line-height:inherit;text-decoration:underline dotted #62a494;text-underline-offset:4px}.term:hover{background:#dfeee6}.defn{padding:16px 2px;border-bottom:1px solid var(--edge)}.defn h3{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}.defn a{font-size:13px;font-weight:400}.defn p{line-height:1.85}#terms{font-size:14px;white-space:nowrap}.chapter>.row{margin-top:14px}
@media(max-width:410px){#crumb{font-size:12px;max-width:37vw;white-space:nowrap}#crumb{color:transparent;font-size:0;gap:0}#crumb b{color:var(--ink);font-size:13px}#crumb i{display:none}.tools{gap:7px}}@media(max-width:500px){#crumb{white-space:nowrap;font-size:0;gap:0}#crumb b{font-size:13px}#crumb i{display:none}}
@media(min-width:1181px){#toc .toclist{max-height:calc(100vh - 335px)}}


@media(max-width:410px){#tabs{gap:0;justify-content:space-between}#tabs a{font-size:clamp(11px,3.55vw,14px)}.mobiletools{gap:10px}}

</style><style>
#howto[hidden]{display:none}
#howto{cursor:pointer;height:34px;font-size:14px;white-space:nowrap;font-weight:600;gap:5px;color:#096a59}
#howto:hover{color:#008164}
@media(max-width:565px){.tools{gap:5px}#crumb{font-size:0;gap:0;white-space:nowrap}#crumb b{font-size:13px}#crumb i{display:none}}
@media(max-width:365px){.tools{gap:2px}#crumb{margin-left:5px}#crumb b{font-size:12px}}
@media(max-width:325px){#crumb{display:none}}
</style></head>
<body>
<noscript>请在支持 JavaScript 的浏览器中打开这本离线手册。</noscript>
<div id="veil"></div>
<aside id="rail">
<div class="brand"><svg viewBox="0 0 40 40" width="38" height="38" fill="none" aria-hidden="true"><path d="M3 7l15 5v23L3 29z" fill="#6bdfc3"/><path d="M37 7l-15 5v23l15-6z" fill="#ffe0a0"/><path d="m10 3 10 4 10-4M8 16l6 2m-6 4 6 2" stroke="#ddfff1" stroke-width="2"/></svg><div>AI 课程实验<small>从基础到项目面试</small></div><button id="xrail" aria-label="关闭目录">×</button></div>
<nav id="catalog" aria-label="课程目录"></nav>
<div class="bottom"><div id="progress"></div><div class="track"><b></b></div></div></aside>
<div id="page"><header><button id="menu" aria-label="课程目录"></button><div id="crumb"></div><div class="tools"><button id="search"></button><button id="howto" onclick="parent.postMessage({type:'returnDevBase'},'*')">← 回到知识库</button><button id="terms" aria-label="术语速查" title="术语速查">术语</button><button id="font" aria-label="切换正文字号" title="切换字号">Aa</button><button id="print" title="打印当前页签" aria-label="打印当前页签"></button></div></header>
<main><div id="hero"></div><nav id="tabs" aria-label="本课内容"></nav><div id="layout"><article id="content"></article><aside id="toc"></aside></div></main></div>
<dialog id="modal"><div id="mhead"><b></b><button id="close" aria-label="关闭">×</button></div><div id="mbody"></div></dialog>
<div id="toast" role="status"></div>
<script>const db={{data-lessons}},aux={{data-aux}},sizes={{data-sizes}},pix={{data-images}};</script><script>const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s)),esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;'),pad=i=>('0'+i).slice(-2)
const table=(head,rows)=>'<div class="tbl"><table><thead><tr>'+head.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
const seg=(ar,val=0,id='mode')=>'<div class="seg" role="group">'+ar.map((s,i)=>'<button data-ctrl="'+id+'" data-v="'+i+'" aria-pressed="'+(val===i)+'">'+s+'</button>').join('')+'</div>'
const slider=(id,label,min,max,v,s=1)=>'<label class="slider">'+label+' <output id="'+id+'out">'+v+'</output><input aria-label="'+label+'" id="'+id+'" type="range" min="'+min+'" max="'+max+'" value="'+v+'" step="'+s+'"></label>'
const note=s=>'<p class="finding">'+s+'</p>',bars=ar=>'<div class="bars">'+ar.map(([s,n])=>'<div><span>'+s+'</span><i><b style="width:'+Math.min(n,100)+'%"></b></i><strong>'+n.toFixed(1)+'%</strong></div>').join('')+'</div>'
const stats=ar=>'<div class="stats">'+ar.map(([a,b])=>'<div><small>'+a+'</small><strong>'+b+'</strong></div>').join('')+'</div>'
const flow=ar=>'<div class="flow">'+ar.map(([a,b])=>'<div><small>'+a+'</small><b>'+b+'</b></div>').join('<i>→</i>')+'</div>'
const boxes=ar=>'<div class="cells">'+ar.map(([x,y,c])=>'<div class="'+(c||'')+'"><b>'+x+'</b><small>'+y+'</small></div>').join('')+'</div>'
const tip=s=>'<div class="tip">'+s+'</div>'
const tokens=['用户','问','助手','好','结束']
const labsetup=[
()=>slider('amount','数量',1,6,2)+seg(['原价','打九折'],1),
()=>'<div class="scene"><small>原始新闻</small><b>甲公司周五将在沪上市。</b></div>'+seg(['分类','信息抽取','生成摘要']),
()=>slider('tp','成功拦住的垃圾邮件',0,5,4)+slider('fp','被误拦的正常邮件',0,95,2),
()=>seg(['终端能用，编辑器报错','找不到模型文件','能导入但没有 GPU']),
()=>slider('lr','学习率 η',0.01,0.4,0.10,0.01),
()=>seg(['旧词表 · 8 种','新词表 · 12 种']),
()=>seg(['因果掩码','不加掩码'])+'<div class="seg tiny">'+Array.from('今天天气').map((x,i)=>'<button data-ctrl="row" data-v="'+i+'" aria-pressed="'+(i===2)+'">'+i+' · '+x+'</button>').join('')+'</div>',
()=>seg(['只监督回答','监督全段'])+seg(tokens.slice(0,4).map((s,i)=>i+' · '+s),2,'pos'),
()=>seg(['按 15 类评分','按是否送达评分']),
()=>seg(['圈完整金额','只圈下限','漏掉金额','把金额当单价'],1),
()=>slider('cost','错合并的代价是漏合并的几倍',1,10,5)+seg(['只看成本','还要召回至少 50%'],1),
()=>seg(['西语错例','泰语问候','韩语来信','纯数字'])+seg(['识别并查席','仅识别'],0,'goal')+slider('gate','通过门槛',0.5,1,0.65,0.01),
()=>seg(['只看第 1 条','看前 3 条','继续核验'])
]
function labPanel(){return '<section class="lab" id="experiment"><div class="labcap"><span class="flask">'+ic('flask')+'</span>互动实验<span class="line"></span><small>离线演示</small></div><h2>'+db[k].guide[0][3]+'</h2>'+labsetup[k]()+'<div id="response" aria-live="polite"></div></section>'}
function drawLab(){
 if(!$('#response'))return
 const ctrl=id=>+document.querySelector('[data-ctrl="'+id+'"][aria-pressed=true]').dataset.v
 const v=id=>+$('#'+id).value,m=$('[data-ctrl=mode]')?ctrl('mode'):0
 $$('.slider input').forEach(z=>$('#'+z.id+'out').textContent=z.step==='1'?z.value:(+z.value).toFixed(2))
 let res=''
 if(k===0){let n=v('amount');res=flow([['输入','100 元 × '+n+' 件'],['条件',m?'乘 0.9':'保持原价'],['返回',n*(m?90:100)+' 元']])+note('把函数看成一个收到参数后交出数值的步骤。改动数量，留意哪个数始终没有变。')}
 if(k===1){
 let ls=[['编辑台','财经','把栏目和编辑给的标签比较。若错判为娱乐，会送错队列。'],['事件库','甲公司 · 周五 · 上市','检查每个字段的角色和原文边界。“周五”是原话，具体日期需要更多上下文。'],['早报读者','甲公司将于周五在上海上市。','人可以换种说法，但时间、地点、动作都得有原文支持。新增“融资十亿”就属于无依据内容。']][m]
 res='<div class="steps"><div><small>交付给</small><strong>'+ls[0]+'</strong></div><svg viewBox="0 0 74 22" aria-hidden="true"><path d="M2 11H70M62 4L70 11L62 18"/><circle cy="11" r="3"/></svg><div><small>期望输出</small><strong>'+ls[1]+'</strong></div></div>'+note('<b>怎么验收</b>　'+ls[2])}
 if(k===2){let t=v('tp'),f=v('fp');res=table(['真实情况','被拦截','放行'],[['垃圾 5 封',t+' TP',5-t+' FN'],['正常 95 封',f+' FP',95-f+' TN']])+bars([['准确率',t+95-f],['精确率',t+f?100*t/(t+f):0],['召回率',20*t],['F1',200*t/(5+t+f)]])+note('错拦一封算 5，放过一封垃圾算 1。当前代价为 <b>'+f+' × 5 + '+(5-t)+' = '+(f*5+5-t)+'</b>。全放行的代价为 5。'+(!(t+f)?'未拦截任何邮件，精确率分母为零，图中按 0 显示。':''))}
 if(k===3){res=[['sys.executable','终端是 py312，编辑器是 base','选择 py312 中的 python，再用它导入同一个包。'],['FileNotFoundError','路径和当前工作目录有关','核对工作目录、权重路径和文件是否真的在本机。'],['cuda.is_available()','返回 False','先让 CPU 张量求和得到 3，再查硬件、驱动和当前安装的 PyTorch 构建。']].map(t=>flow([['先看',t[0]],['示例现象',t[1]]])+note(t[2]))[m]}
 if(k===4){
 let a=v('lr'),w=1+4*a,L=(2*w-3)**2,X=x=>38+440*(x-.35)/2.35,Y=l=>168-l*25
 res='<svg class="chart" viewBox="0 0 502 200" role="img" aria-label="抛物线，最低点 w 为 1.5"><path stroke="#c6d8d1" d="M38 14V168H487 M38 118H487 M38 68H487" stroke-dasharray="3 4" fill="none"/><polyline fill="none" stroke="#11816f" stroke-width="3" points="'+Array.from({length:101},(_,i)=>{let x=.35+i*.0235;return X(x)+','+Y((2*x-3)**2)}).join(' ')+'"/><path d="M'+X(1)+' '+Y(1)+' L'+X(w)+' '+Y(L)+'" stroke="#d5812d" stroke-dasharray="5 4" stroke-width="2"/><circle cx="'+X(1)+'" cy="'+Y(1)+'" r="5" fill="#164c45"/><circle cx="'+X(w)+'" cy="'+Y(L)+'" r="6.5" stroke="white" stroke-width="2" fill="#dd832a"/><g fill="currentColor" font-size="13"><text x="8" y="17">L</text><text x="107" y="158">起点</text><text x="218" y="189">最优 w=1.5</text><text x="482" y="188">w</text><text x="'+Math.min(X(w)+7,410)+'" y="'+(Y(L)-12)+'">更新后</text></g></svg>'+stats([['新权重',w.toFixed(2)],['预测 2w',(2*w).toFixed(2)],['新损失',L.toFixed(4)]])+note('初始 L=1，梯度 −4。w′=1+4×'+a.toFixed(2)+'。'+(a>.25?'这一步跨过了谷底，误差反而放大。':a===.25?'跳到对称位置，损失没变。':'这步让误差变小了。试试把学习率升到 0.30。'))}
 if(k===5){res=boxes(Array.from('ขอบคุณที่รอ',(x,i)=>['◌'.repeat(/[\u0e31\u0e34-\u0e3a\u0e47-\u0e4e]/.test(x)?1:0)+x,aux[3][m][i],m?'ok':'bad']))+note(m?'新表区分了这些字符，首尾之间两个相同的 อ 都查到 39。接着还要确认权重也按同一张表训练。':'旧表里 11 个位置全部是 UNK=1。换一句同样长度、同样全未收录的文字，网络也会收到相同输入。')+tip('按仓库 vocab_v8.txt 与 vocab_v12.txt 查表。下排是编号，非概率。例句意为“谢谢你等候”。')}
 if(k===6){let n=ctrl('row'),letters=Array.from('今天天气好');res='<div class="matrix">'+letters.slice(0,4).map((x,r)=>'<div class="'+(r===n?'selected':'')+'"><small>读到 '+x+'</small>'+letters.slice(0,4).map((s,i)=>'<b class="'+(!m&&i>r?'off':m&&i===r+1?'leak':'')+'">'+(!m&&i>r?'−∞':s)+'</b>').join('')+'<small>预测 '+letters[r+1]+'</small></div>').join('')+'</div>'+note('下标 '+n+' 这一行能看见“'+letters.slice(0,m?4:n+1).join('')+'”。'+(n===3?'最后一格后面没有“好”，即使不加掩码也看不到答案。':m?'下一格的目标“'+letters[n+1]+'”已在可见输入里，出现泄漏。':'右上方加 −∞，softmax 后权重为 0。训练与单步生成使用相同的可见前缀。'))}
 if(k===7){let n=ctrl('pos'),on=m||n>=2;res=boxes(tokens.map((x,i)=>[x,i===4?'无下一格':(m||i>=2?'→ '+tokens[i+1]:'−100'),i===n?'current':i!==4&&(m||i>=2)?'ok':'']))+note('在“'+tokens[n]+'”处预测下一格“'+tokens[n+1]+'”。'+(on?'这个目标计入损失。':'这里的目标被忽略，当前位置仍是之后回答的上下文。')+(m?'全段监督也会奖励复述提示的能力。':'从助手标记开始评分，才能学到首字“好”。'))+tip('上排是输入，下排是移位后的目标。最后的结束标记由“好”来预测。')}
 if(k===8){res=(m?table(['真实 / 预测','保留','滤掉'],[['相关 196',159,37],['不相关 304',35,269]])+bars([['分流准确率',85.6],['相关召回率',15900/196]])+note('428 条分流正确。研究员仍漏看 37 条，还得多读 35 条。是否可接受取决于两类错误成本。'):stats([['全部标题','500'],['栏目正确','278'],['栏目准确率','55.6%']])+note('证券错分财经，如果两个栏目都进研究队列，业务上仍然送到了。切换评分目标，观察同一份预测发生了什么。'))+tip('据第 6 周作业详解的 500 条验收记录，未加入置信度复核。')}
 if(k===9){let n=m===2?2:3,t=m===0?3:2;res=flow([['回购方','国祯环保'],['时间','周五'],[m===3?'单价':'交易金额',['1.5亿元-3亿元','1.5亿元','未抽取','1.5亿元-3亿元'][m]]])+stats([['TP / FP / FN',[t,n-t,3-t].join(' / ')],['论元 F1',(2*t/(3+n)).toFixed(3)],['整条完全匹配',m?'否':'是']])+note((m===1?'短金额和完整金额无法匹配。多报一项且漏掉一项。':m===3?'文字完全相同，但角色错了，也要扣两处。':m===2?'没抽取时只有漏报，没有多报。':'三项全部匹配。')+' F1 = 2 × 命中数 ÷（预测数 + 金标数）。')+tip('改编练习。为便于手算，假设时间为周五、金标只有三项，类型和触发词都正确。')}
 if(k===10){let c=v('cost'),a=[[.44,327,60],[.5,242,116],[.6,99,236],[.7,44,348]].map(([s,f,n])=>[s.toFixed(2),f,n,(502-n)/502,f*c+n]),best=a.filter(r=>!m||r[3]>=.5).sort((x,y)=>x[4]-y[4])[0];res=table(['阈值','误合并','漏合并','召回率','总成本'],a.map(r=>[r[0]===best[0]?'✓ '+r[0]:r[0],r[1],r[2],(100*r[3]).toFixed(1)+'%',r[4]]))+note('四档内选 <b>'+best[0]+'</b>，成本 '+best[1]+' × '+c+' + '+best[2]+' = '+best[4]+'。'+(m?'先排除召回不足一半的方案，再最小化成本。':'只按这一张成本表决定。'))+tip('取自 BQ 快速版交叉编码器验证集，正例 502 对。选择后冻结门槛，另测独立测试集。')}
 if(k===11){let a=ctrl('goal'),b=v('gate'),s=[.7121,.9989,.994,0][m],tag=['pt','th','ko','empty'][m],ok=s>=b&&m!==3
 res=flow([['识别',tag+' '+(s?s.toFixed(4):'')],['查席',a||!ok?'跳过':m===2?'排班查空':'查询 '+tag],['收尾',!ok?'请补充原文':a?'仅报告 '+tag:['葡语席','泰语席','人工分配'][m]]])+note([ok?'真实为西语，识别器首步已经选错。试试把阈值调到 0.72。':'阈值挡住了这次错误，却没有教会模型西语。','只有路由任务且过门槛时才允许查席。','韩语识别得分很高，但模拟排班缺少 ko。','纯数字清洗后没有可供判断的文字，不能硬猜。'][m])+tip('根据作业详解中的识别结果和席位表模拟策略，不调用大模型。')}
 if(k===12){res=flow([['题目','论文首次提交年份'],['阅读范围',['首条摘要','前三条摘要','核对题库依据'][m]],['结论',['资料不足','候选 2021','金标 2021'][m]]])+note(['首条未满足题名和正确年份共同出现的条件。这题的倒数名次为 0。','第 3 条出现 “Proceedings … PMLR 139, 2021”。这能说明会议记录的年份，尚不足以证明 arXiv 首次提交。倒数名次变为 1/3。','题库将 arXiv:2103.00020 的首次提交年标为 2021。复核时应定位该条目的 v1 日期，并保留它作为依据。前一条会议摘要只能作线索。'][m])+tip('第 9 题来自 week10 的搜索快照和题目.json。这里回放本地材料，不发起搜索。')}
 $('#response').innerHTML=res
}


const icons={flask:'M9 3h6M10 3v7l-6 9q-1 2 2 2h12q3 0 2-2l-6-9V3M7 15h10',book:'M12 6C9 3 5 3 2 4v15c3-1 7-1 10 1 3-2 7-2 10-1V4c-3-1-7-1-10 2v14',quiz:'M9 4H5v17h14V4h-4M9 2h6v5H9zM8 14l3 3 5-6',pen:'M14 5l5 5M4 16L17 3q1-1 2 0l2 2q1 1 0 2L8 20l-5 1z',code:'M7 6l-6 6 6 6M17 6l6 6-6 6M14 3l-4 18',lib:'M3 4v16h4V4zM10 4v16h4V4zM16 5l3-1 3 15-3 1z',check:'M21 12a9 9 0 1 1-9-9 9 9 0 0 1 9 9M8 12l3 3 5-6',case:'M3 7h18v14H3zM8 7V3h8v4M3 12q9 4 18 0M12 12v4',star:'M6 3h12v18l-6-4-6 4z',menu:'M3 5h18M3 12h18M3 19h18',search:'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0M15 15l6 6',print:'M6 8V3h12v5M6 17H3V8h18v9h-3M6 13h12v8H6z',lines:'M7 5h14M7 12h14M7 19h14M2 5h1M2 12h1M2 19h1'}
const ic=(s,n=17)=>'<svg width="'+n+'" height="'+n+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[s]+'"/></svg>'
const labels=['课程讲解','作业拆解','读懂脚本','自测与面试','资料'],ids=['book','pen','code','quiz','lib'],titles=db.map(b=>b.guide[0][0]).concat(['项目面试','复习清单'])
let k=1,t=0,meta={},mem=true,curr=[],toastTimer,reopen=[],index=null
const embedded=window.parent!==window
const storageKey='courseReader-v1-7fe118'
if(!embedded)document.getElementById('howto').hidden=true
try{meta=embedded?(window.__progress||{}):JSON.parse(localStorage.getItem(storageKey))||{}}catch{mem=false}
meta={done:{},pins:{},notes:{},scale:0,...meta}
function save(){
 try{
  if(embedded)parent.postMessage({progress:meta},'*')
  else localStorage.setItem(storageKey,JSON.stringify(meta))
 }catch{mem=false}
 return mem
}
function toast(s){clearTimeout(toastTimer);$('#toast').textContent=s;$('#toast').className='show';toastTimer=setTimeout(()=>$('#toast').className='',2600)}
function setFont(){document.documentElement.style.setProperty('--text',[17,19,21,16][meta.scale]+'px')}
setFont()
const full=(i,j=0,id='')=>'#'+i+'/'+j+(id?'/'+id:'')
function jump(i,j=0,id=''){let u=full(i,j,id);if(u===location.hash)render();else location.hash=u}
function link(i,j=0,s=titles[i],id='',cl=''){return '<a class="'+cl+'" href="'+full(i,j,id)+'">'+s+'</a>'}
function chapter(id,title,body,tag='',extra=''){return '<section id="'+id+'" class="chapter '+extra+'" data-title="'+esc(title)+'">'+(tag?'<div class="cap">'+esc(tag)+'</div>':'')+'<h2>'+esc(title)+'</h2>'+body+'</section>'}
const paras=a=>a.map(s=>'<p>'+esc(s)+'</p>').join('')
const box=s=>'<div class="desc">'+s+'</div>'
const cleanTitle=s=>s.replace(/^[一二三四五六七八九十]+、/,'')
const fold=(q,a,cl='')=>'<details class="'+cl+'"><summary>'+q+'</summary><div class="item">'+a+'</div></details>'
const leaf=s=>s.split('/').at(-1),pathShort=s=>s.replace(/^林赫洋\/week\d+\//,'').replace(/^week\d+-[^/]+\/(code\/)?/,'课堂/')
function wave(i){
 let s='',p=Math.sin(i)*.5
 for(let r=0;r<18;r++){
 let h=r/17,x1=45+80*h,y1=16+125*h,curve='M4 '+(107+r*3.45)+' C '+(60+h*25)+' '+(119-h*130)+' '+(98+h*40)+' '+(65-h*56)+' 161 '+(63+h*44)+' S 254 '+(196-h*142)+' 331 '+(26+h*2.5+p*15)
 s+='<path d="'+curve+'" fill="none" stroke="'+(r%5===0?'#c78b3a':r<9?'#107662':'#30957f')+'" stroke-width="'+(r%5===0?1.45:1.1)+'" opacity="'+(.58+Math.sin(h*3)*.25)+'"/>'
 }
 return '<div class="wave"><svg viewBox="0 0 338 176" aria-hidden="true"><defs><pattern id="dots" width="12" height="12" patternUnits="userSpaceOnUse"><circle cx="4" cy="4" r=".9" fill="#accbc1"/></pattern></defs><rect width="338" height="176" fill="url(#dots)" opacity=".6"/>'+s+[[56,73],[161,83],[275,107],[305,65]].map(([x,y],j)=>'<g transform="translate('+x+','+y+')"><circle class="dot" style="animation-delay:-'+j+'s" fill="'+(j%2?'#e19d46':'#0b7967')+'" r="5" stroke="white" stroke-width="2"/></g>').join('')+'</svg></div>'
}
function nav(){
 let linkc=i=>link(i,i===k?t:0,'<span>'+pad(i)+'</span>'+titles[i]+'<em>'+(meta.done[i]?'✓':k===i?'●':'')+'</em>','',i===k?'active':'')
 const sp=(i,icon,s)=>link(i,0,ic(icon)+s,'','special '+(k===i?'active':''))
 $('#catalog').innerHTML=sp(13,'case','项目面试')+sp(14,'star','复习清单'+(Object.keys(meta.pins).length?'　'+Object.keys(meta.pins).length:''))+'<hr><div class="label">预备与导学</div>'+[0,1,2,3].map(linkc).join('')+'<div class="label">深度学习基础</div>'+[4,5,6,7].map(linkc).join('')+'<div class="label">自然语言处理与应用</div>'+[8,9,10,11,12].map(linkc).join('')
 const n=Object.keys(meta.done).filter(x=>+x>0&&+x<13).length
 $('#progress').innerHTML='<span>课程进度</span><b>'+n+' / 12</b>';$('.track b').style.width=n/12*100+'%'
 const a=$('#catalog .active'),c=$('#catalog')
 if(a&&(a.offsetTop+a.offsetHeight>c.clientHeight+c.scrollTop+c.offsetTop||a.offsetTop<c.scrollTop+c.offsetTop))c.scrollTop=a.offsetTop-c.clientHeight*.6
}
const toolBtns=()=>'<button class="mark" data-done aria-pressed="'+!!meta.done[k]+'">'+ic('check')+(meta.done[k]?'已学完 · 撤销':'标记本课学完')+'</button><button class="save" data-note>'+ic('pen')+' 本课笔记'+(meta.notes[k]?' ✓':'')+'</button>'
function header(){
 const b=db[k]?.guide[0]
 const top=k===0?'预备课':k<4?'导学':k<=7?'深度学习基础':k<=12?'自然语言处理与应用':'个人学习'
 $('#crumb').innerHTML='<span class="pre">课程手册</span><i class="pre">/</i>'+top+'<i>/</i><b>'+(k>0&&b?'第 '+pad(k)+' 课':titles[k])+'</b>'
 $('#hero').innerHTML='<div class="intro"><div class="kicker"><b>'+(k&&b?'LESSON '+pad(k):['START','INTERVIEW','REVIEW'][k===0?0:k-12])+'</b><i></i>'+(b?b[4]:k===13?'把作业讲成项目':'自测与个人记录')+'</div><h1>'+titles[k]+'</h1><p>'+(b?b[1]:k===13?'先选一个你能亲自复核的项目。给自己 90 秒讲清需求、数据、实验、取舍和局限，再用下面的追问检验。':'这里收录你在自测中标记的题和逐课笔记。先尝试独立回答，再展开对照，答得稳了就移出清单。')+'</p></div>'+wave(k)
 $('#tabs').innerHTML=b?labels.map((s,j)=>link(k,j,ic(ids[j])+(j===1&&k<4?'配套练习':s),'',j===t?'on':'')).join(''):''
 if(b){let a=$('#tabs .on');$('#tabs').scrollLeft=Math.max(0,a.offsetLeft-$('#tabs').clientWidth/2)}
 document.title=titles[k]+' · '+(b?labels[t]+' · ':'')+'AI 学习手册'
}
const preface=(i,body)=>chapter('first',i[0],paras(i.slice(1))+body,'先想一想')
function theory(b){
 let s=labPanel()+preface(b.guide[1],'<div class="path">本课顺序　'+b.guide[0][2]+'</div>')
 if(k===0)return s+chapter('basics','看懂代码里的常见记号',table(['你会看到','可以怎样读','手算检查'],[['x = [3,8,5]','把一个有顺序的列表交给 x','x[0] 是 3，x[-1] 是 5'],['x[1:3]','取下标 1 到 3 之前','包含 8 和 5，不含右端点'],['row["text"]','在字典中按键取值','缺键时查默认值或异常'],['for x,y in batch','每次从一组记录中取一对','先看第一轮是什么'],['if / elif / else','从上到下命中首个成立条件','先验恰好等于门槛的值'],['def f(x) / return','定义处理方式并交还结果','找调用 f 的地方'],['self.w','当前这个对象保存的状态','比较运行前后'],['try / except','失败时跳入匹配的处理分支','输入错误和网络错误分开看'],['with open(...)','在限定范围用文件，退出后关闭','w 会覆盖，a 会追加'],['[B,L,H]','批大小、序列长度、特征宽度','池化掉 L 后得到 [B,H]']]))+chapter('route','按哪条线读训练脚本？',flow([['先找入口','main'],['追一条数据','dataset'],['看结果','forward'],['再看验收','evaluate']])+paras(['遇到英文函数名先猜职责，再看参数和 return。看到 import 就去找它从哪里引入。先忽略日志和绘图，复述主线后再回来。配套练习收录八组 36 道题。']))
 return s+b.doc.map(([q,a],i)=>chapter('d'+i,i===0?'本课导读':q,a,i===0?'讲义精读':'' )).join('')
}
function prefiles(b){let s='',prev=''
 b.scripts.forEach((f,i)=>{let gr=f.path.split('/')[2]
 if(prev!==gr){if(prev)s+='</section>';s+='<section id="group'+i+'" class="chapter" data-title="'+gr+'"><h2>'+gr+'</h2>';prev=gr}
 s+='<details id="pre'+i+'"><summary>'+pad(i+1)+'　'+f.short+'</summary><div class="item">'+paras([f.desc])+'<button class="soft" data-script="'+i+'">对照原脚本 · '+leaf(f.path)+'</button></div></details>'
 });return s+'</section>'}
function lossPlot(){
 let pts=aux[4],line=pts.map(([x,y],i)=>(36+i*47)+','+(147-y*24)).join(' ')
 return chapter('curve','用真实训练日志读 loss 曲线','<svg class="chart" viewBox="0 0 590 187" aria-label="三轮训练的十二条损失记录"><path stroke="#b9d3c8" fill="none" d="M35 13V147H568M35 27H568M35 99H568M201 13V147M389 13V147" stroke-dasharray="3 4"/><g font-size="13" fill="#546e6a"><text x="9" y="31">5</text><text x="9" y="103">2</text><text x="9" y="150">0</text><text x="80" y="172">第 1 轮</text><text x="270" y="172">第 2 轮</text><text x="454" y="172">第 3 轮</text></g><polyline stroke="#14745f" fill="none" stroke-width="2.6" points="'+line+'"/>'+pts.map(([x,y],i)=>'<circle fill="#c88636" r="4" cx="'+(36+47*i)+'" cy="'+(147-y*24)+'"><title>第 '+(1+Math.floor(i/4))+' 轮 · step '+x+' · loss '+y+'</title></circle>').join('')+'</svg>'+tip('教师记录 bert_linear_256_steps.jsonl。每轮 step 从 0 重新起算，横轴按日志先后排列。')+paras(['首轮从 5.064819 降至 0.510728，第三轮末两次从 0.219147 升到 0.272335。单个批次的起伏不等于过拟合，要在每轮相同验证集上同时比较触发词、论元与事件 F1。'])+fold('展开全部 12 个采样点',table(['轮次','轮内 step','训练损失'],pts.map(([n,v],i)=>[1+Math.floor(i/4),n,v]))))
}
function lastHW(){
 const [qs,r,ex]=aux,[a,b]=r.results
 return chapter('replay','一、拿 10 道题复算一遍',paras(['问题都问论文在 arXiv 首次提交的年份。10 次博查结果各存一组摘要。两组实验固定同一份快照、同一个本地 Qwen，分别让它看前 1 条和前 3 条。横向找出哪一道发生变化。'])+table(['题号与论文','金标','Top 1','Top 3','首次命中'],qs.map((q,i)=>[(i+1)+' · '+q.论文,q.年份,a.predictions[i].answer||'空答',b.predictions[i].answer||'空答',b.ranks[i]||'未命中']))+tip('来自作业/data/题目.json 和 outputs/评测.json。首次命中按 Top 3 口径。')+paras(['准确率是最后答对的题数除以 10，从 6/10 变为 7/10。Hit 看题名匹配且出现指定年份，MRR 按首次命中名次求倒数。6 题在首位、1 题在第 3 位，余下 3 题没有命中，所以 MRR=(6+1/3)/10≈0.6333，原来为 0.6000。','Macro-F1 只平均 2017 到 2021 这五类。Top 1 里 2020 两题都对，F1=1。其余四年各命中一题、漏一题，没有错报到该年，各为 2/3。均值 0.7333。Top 3 补对 2021 的一题，均值升到 0.8000。它没有把空答当成年份单列一类。','两组本地读题时间约 1.43 秒和 1.22 秒，共享约 5.95 秒的搜索采集时间。10 题和单轮计时不足以断定 Top 3 更快。第 9 题只凭会议年份就能过自动评分，若改为逐条审核首次提交的证据，原记录不能直接给出新的合格率。']))+
 chapter('evidence','二、给第 9 题写一张错例单',table(['核对项','记录'],[['用户到底问什么','Learning Transferable Visual Models From Natural Language Supervision 首次上传 arXiv 的年份'],['工具找到了什么','第 3 条博客摘要提到第 38 届机器学习大会及 PMLR 139, 2021'],['为什么能拿分','题名和金标年份在同条结果出现，抽出的 2021 与金标一致'],['证据缺口','会议年份与首次提交是两个事件，恰好同年'],['下一步','用完整标题检索论文条目，核对题库列出的 arXiv:2103.00020，查看提交历史里的 v1，再把依据绑定到该条目'],['反例测试','用会议晚于预印本一年的例子做对照。系统若引用会议页就应判证据不合格']])+note('现有脚本检查答案有没有出现在摘要里。若要核实含义，还需要判定“这个年份修饰的究竟是哪件事”。'))+
 chapter('multihop','三、参考答案怎样自主多跳',paras(['用户问“某篇获奖工作的最早论文在哪个期刊发表？”第一步先找获奖者与具体工作。第二步把返回的工作名、作者和关键词带入检索，在原始论文或期刊档案中核对题名、年份与卷期。若同一奖项对应多项工作，先列出歧义再分别追踪。'])+flow([['提出问题','还缺什么'],['web_search','找到线索'],['fetch_page','核查正文'],['再决策','继续或停止']])+paras(['agent.py 把工具结果回填给模型。WebSearchAgent 默认上限为 8 轮、8 次搜索和 3 次抓取。每轮可提多个调用，因此轮数、搜索次数、抓取次数分开记。相同工具和参数命中缓存，错误作为观察返回。耗尽预算则用已有资料收尾，标明未证实的部分。','来源清单给出程序实际看到的 URL。先对照每个引文是否在清单，再查具体句子是否支持相应结论。抓取不是本轮搜索返回的 URL 在教师实现中会被标记，不能将标记当作强制拦截。网页内容当资料看，不能代替用户授权。'])+box('教师 README 的多跳演示使用离线样例检索，真实网络请求当时未跑通。样例替换的是检索结果，模型调用仍可能需要服务和密钥。这本手册只做本地回放。'))+
 chapter('queries','四、读懂教师的 8 道多跳题和 2 道对照题',tip('每题先自己列出第二次需要的检索词，再点开看题库的拆分。问题中的时效信息、价格与版本仅用于理解题意，未作当前事实核验。')+ex.map((q,i)=>fold(pad(i+1)+'　'+esc(q.query),'<p>'+esc(q.why_multi_hop)+'</p><ol>'+q.hop_plan.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ol>'+tip('题库预期至少搜索 '+q.min_searches+' 次。还要检查每次搜索是否带来了必要的新证据。'))).join(''))+
 chapter('defense','五、可以交付怎样的实验报告',paras(['给每道题保留原始问题、工具名、查询词、返回摘要、来源、下一跳依赖、停止原因、生成答案和人工核验结果。加入单跳对照，统计多少道单跳题被多搜，多少道多跳题证据齐全，以及平均次数与最慢请求。','可复述的结论为“在同一份 10 题快照上，扩大阅读范围多答对 1 题。但新增命中用的是会议记录，不能独立证明首次提交时间。我会补一个来源与事件一致性检查，再评估自主改写查询能否补齐三道空答。”'])+fold('追问 · 怎样验证第二跳有必要？','固定同一批问题和资料，对比单次搜索、预设两次与自主循环。单独替换第一跳返回的实体，看第二跳查询是否跟随。只数搜索次数会奖励无意义重复。'))
}
function work(b){
 let u=b.guide[2],s=chapter('task',u[0],paras(u.slice(1)),k<4?'配套练习':'任务与解法')
 if(!k)return s+prefiles(b)
 if(k===12)return s+lastHW()+evidenceBank()
 if(k>3)s+=recordLesson(k)
 if(k===9)s+=lossPlot()
 if(k<4)return s+chapter('try','换个输入，看看自己能否独立判断',[
 '',fold('同样写着“苹果上市”，如何给栏目？','先问是水果、公司还是产品。缺上下文可以送复核。保存歧义样本，检查分类器会不会在没有线索时给出过高分。')+fold('如果今天只允许选一项指标？','看用途。拦住漏报优先看目标类召回，自动发布则要控制误报和无依据内容。先与使用者约定代价。'),
 fold('把垃圾邮件全部拦住，却顺带错拦 20 封正常邮件，F1 是多少？','TP=5，FN=0，FP=20。精确率 5/25=20%，召回率 100%，F1=10/30≈33.3%。说明把召回推满并不保证实用。')+fold('在整份数据上先学词表和 TF-IDF，再拆训练与测试，有什么风险？','词表和词频权重已看过未来分布。先划分，再只用训练数据拟合统计量，其他集合沿用。'),
 fold('解释器相同，为什么编辑器找不到数据？','启动目录和脚本目录可能不同。先看错误中的完整路径，再看相对路径基于哪个目录。换解释器不会移动文件。')+fold('能导入 torch 就能直接训练吗？','先确认输入数据、模型路径、设备与内存。用一个小批次跑前向，检查输出形状与损失是否有限。')
 ][k])
 return s+box('下文整理自已有作业详解。“本机”“本次”指原文记录的实验。命令已折叠，读懂输入、输出和比较条件即可。')+b.hw.map(([q,a],i)=>chapter('h'+i,q,a,i===0?'作业精读':'')).join('')
}

const descs={CrossEntropy:'跟踪真类概率如何取负对数，再比较库函数的损失。',DNNforward:'看输入乘权重加偏置，激活后交给下一层，注意每层的形状。',GradientDescent:'观察每一步梯度如何决定参数的更新方向。',Softmax:'比较各类指数值和归一化后的概率，沿类别求和应接近 1。',TorchDemo:'从造样本到分类、评估与预测，读出训练循环的顺序。',MonsterClassifier:'五个属性预测四种怪物，检查训练与推理两条路径。',multiClassificationDemo:'五个随机数中最大值的下标作为答案，训练五分类模型。',Dropout:'检查训练和评估时的输出以及随机屏蔽。',RNNforward:'沿时间步跟踪隐藏状态，比较手算与框架输出。',LSTMforward:'跟踪门控和细胞状态如何传到下一格。',bert_embedding:'从 token、位置和句段编号追到 BERT 输入表示。',diy_bert:'从权重表取矩阵，手动对应 BERT 的各层运算。',tokenizer:'观察文字怎样变成模型输入的编号与特殊标记。',app:'从用户请求追到后端模型调用和返回。'}
function desc(s){return s.desc||descs[leaf(s.path).split('.')[0]]||'Python 包入口，本文件没有额外执行逻辑。'}
function codeview(code,start=1,lit=0,end=0){
 return '<pre class="codeview" tabindex="0">'+code.split('\n').map((ln,index)=>{
 const n=start+index;let txt=esc(ln)
 if(ln.trim().startsWith('#'))txt='<em>'+txt+'</em>'
 else txt=txt.replace(/\b(return|def|class|for|if|elif|else|while|import|with|from|not|in|None|True|False|try|except|await|async|break|continue|yield)\b/g,'<b>$1</b>')
 return '<span data-ln="'+n+'" class="'+(lit&&n>=lit&&n<=end?'lit':'')+'"><i>'+n+'</i>'+txt+'</span>'}).join('')+'</pre>'
}
function listScripts(b){
 let groups=new Map()
 b.scripts.forEach((s,i)=>{let g=k===0?s.path.split('/')[2]:s.path.includes('/作业答案/')?'教师答案':s.path.includes('/作业/')?'个人作业':s.path.startsWith('作业详解')?'配套练习':!s.code.trim()?'课堂 · 包入口':'课堂 · '+(pathShort(s.path).split('/').length>2?pathShort(s.path).split('/')[1]:'主目录')
 if(!groups.has(g))groups.set(g,[]);groups.get(g).push([s,i])})
 return '<input type="search" class="searchbar" id="sf" placeholder="按脚本名、函数名或用途筛选" aria-label="筛选脚本">'+[...groups.entries()].sort((a,b)=>!k?0:Number(a[0].startsWith('课堂'))-Number(b[0].startsWith('课堂'))).map(([g,ar])=>'<h3 data-group>'+esc(g)+'</h3>'+ar.map(([s,i])=>'<button class="filebtn" data-script="'+i+'" id="f'+i+'"><b>'+esc(s.short||leaf(s.path))+'</b><small>'+esc(pathShort(s.path))+'</small><span>'+esc(desc(s))+'</span></button>').join('')).join('')+'<p id="noFiles" hidden>未找到。试试英文函数名或另一个关键词。</p>'
}
function scripts(b){
 if(k>0&&k<4)return chapter('guide','先读一个短例子',tip('导学没有单独的 Python 课件脚本。下面是为理解本课写的示意，后续章节使用本地代码原文。')+([
 '',codeview('def route(title):\n    if "上市" in title:\n        return "财经"\n    return "待复核"\n\nroute("新款耳机周五上市")')+paras(['输入是标题，输出是栏目。第三行只关心关键词，最后一行的新品新闻也会进入财经。这是可以用反例检查的人工规则。']),
 codeview('gold = [1, 1, 0, 0]\npred = [1, 0, 1, 0]\nfor answer, guess in zip(gold, pred):\n    print(answer, guess)')+paras(['两个列表按同一个顺序排列，zip 每次拿出一对。依次是命中、漏报、误报、正确排除。准确率、精确率、召回率均为一半。']),
 codeview('import sys\nprint(sys.executable)\nimport torch\nprint(torch.__version__)\nprint(torch.tensor([1, 2]).sum())')+paras(['先显示正在工作的解释器，再尝试导入 PyTorch、显示版本并求和。如果只打印了路径就失败，先从这个路径对应的环境查起。'])
 ][k])+link(0,2,'查看 36 个前置脚本 →','','soft'))+chapter('steps','读到怎样就够了？',table(['问题','在脚本里找什么'],[['它拿到什么','参数、路径、样本和标签'],['谁在做决定','if、打分函数、阈值、返回字段'],['怎么验证','给一个能自己算出答案的输入，再给一个异常输入']]))
 let s=k?box('按下面的顺序读选段。行号对应本地文件，点“看上下文”可查看完整脚本、函数目录及本段高亮。代码只作阅读展示。'):''
 s+=b.trace.map(([idx,n,end,q,a],i)=>{let f=b.scripts[idx]
 return chapter('trace'+i,q,'<div class="codefile"><span>'+esc(pathShort(f.path))+'　L'+n+'–'+end+'</span><button data-script="'+idx+'" data-start="'+n+'" data-end="'+end+'">看上下文 ↗</button></div>'+codeview(f.code.split('\n').slice(n-1,end).join('\n').trimEnd(),n)+paras([a]),'步骤 '+pad(i+1))}).join('')
 return s+chapter('files','全部脚本 · '+b.scripts.length+' 个',tip('点文件查看代码。模块空入口只作索引。大体积 JS 数据表和图谱导入数据仅展示开头。')+listScripts(b))
}
function showScript(i,start=0,end=0){
 const f=db[k].scripts[i];if(!f)return
 modal(leaf(f.path),tip(esc(f.path))+'<p>'+esc(desc(f))+'</p>'+(f.defs.length?'<select id="fn" aria-label="定位函数"><option value="1">跳转到函数或类</option>'+f.defs.map(([n,s,d])=>'<option value="'+n+'">L'+n+'　'+esc(s)+'　'+esc(d)+'</option>').join('')+'</select>':'')+(f.code.trim()?codeview(f.code,1,start,end):box('这是空的包标记文件。')),'wide')
 function to(n){let el=$('#mbody [data-ln="'+n+'"]');if(el){let p=el.closest('pre');p.scrollTop=el.offsetTop-p.offsetTop-46}}
 if(start)to(start)
 if($('#fn'))$('#fn').onchange=e=>{let n=e.target.value;$$('#mbody .lit').forEach(a=>a.classList.remove('lit'));$('#mbody [data-ln="'+n+'"]')?.classList.add('lit');to(n)}
}
function questions(i){let b=db[i],a=b.guide[3];return b.test.concat([[a[0],a[1]],[a[2],a[3]]])}
function testItem(i,j,review=false){
 let [q,a]=questions(i)[j],id=i+'-'+j,star=meta.pins[id]
 return '<details class="quiz" id="q'+(review?id:j)+'"><summary><span>'+pad(j+1)+'</span><b>'+esc(q.replace(/^\d+　/,''))+'</b></summary><div class="item">'+paras([a])+'<div class="row"><button class="lightbtn '+(star?'booked':'')+'" data-pin="'+id+'">'+(star?'已加入 · 移出清单':'加入复习清单')+'</button>'+link(i,0,'回看讲解','','soft')+'</div></div></details>'
}
function test(b){return box('先闭卷说出答案，再点开对照。卡住的题加入「复习清单」，下次从左侧直接回看。')+chapter('check','课末自测',b.test.map((_,i)=>testItem(k,i)).join(''))+chapter('interview','面试官可能接着问',testItem(k,b.test.length)+testItem(k,b.test.length+1))+chapter('tell','一分钟复述',paras(['把这课讲给没上过课的同学。先说输入和期待输出，再举一条能亲手判对错的样本，最后解释一次失败和下一步验证。'])+'<button class="soft" data-note>写下我的回答</button>')}
const orig=(s,label='')=>'<a class="filebtn" target="_blank" rel="noopener" href="'+esc(window.__sourceRoot||'./')+s.replace(/^林赫洋\//,'').split('/').map(encodeURIComponent).join('/')+'">'+esc(label||leaf(s))+' ↗<small>'+esc(s)+'</small></a>'
const pic=(key,alt)=>'<button class="pic" data-pic="'+key+'"><img data-img="'+key+'" loading="lazy" alt="'+esc(alt)+'"></button>'
function pagetitle(q){let a=q[0]||'',b=q[1]||'';return (b&&b.length<=72&&a.length<25?b:a).slice(0,80)||'课件配图'}
function refs(b){
 let s=box('讲义、课件文字、读码和自测已内嵌，可离线学习。带 ↗ 的原件链接需要保留相对目录。课件按页提取内容，原布局、动画及复杂图表以 PPT 为准。历史软件环境、接口与实验记录按材料当时的版本理解。')
 if(b.pictures)s+=chapter('pics','原页对照',b.pictures.map(([id,q])=>pic(id,q)+'<p class="caption">'+esc(q)+'</p>').join(''))
 if(b.pages.length)s+=chapter('slides','课堂 PPT · '+b.pages.length+' 页','<input class="searchbar" type="search" placeholder="输入页码或本课 PPT 关键词" id="pf" aria-label="筛选课件页">'+b.pages.map(([ls,nt,pics],i)=>'<details class="pages" id="slide'+i+'"><summary><span class="num">P.'+pad(i+1)+'</span>'+esc(pagetitle(ls))+'</summary><div class="slide">'+paras(ls)+(nt.length?'<h3>备注</h3>'+paras(nt):'')+pics.map(id=>pic(id,pagetitle(ls))).join('')+'</div></details>').join('')+'<p id="noPages" hidden>这份课件里没有找到匹配页。</p>')
 if(b.refs.length)s+=chapter('refs','梳理、答案与工程说明',tip('保留原始文字供核查。文中的命令、历史结果及模板属于原材料，部分路径或外部依赖可能已改变。')+b.refs.map(([p,a],i)=>[p,a,i]).sort((a,b)=>Number(!/作业|梳理/.test(a[0]))-Number(!/作业|梳理/.test(b[0]))).map(([p,a,i])=>'<details id="ref'+i+'"><summary>'+esc(pathShort(p))+'</summary><pre class="reader">'+esc(a)+'</pre></details>').join(''))
 return s+chapter('originals','本课原件',k?b.base.concat(b.extras).map(p=>orig(p)).join(''):link(0,2,'查看 week00 脚本目录 →','files','soft'))+chapter('about','这本手册如何整理',paras(['沿用 posts/README 的 01–12 课顺序，00 为 Python 预备课。第 04 至 12 课依次对应 week02 至 week10。课程讲解整合 Word 笔记，题目与讲解补充了 PPT、作业脚本和答案中的例子。原作业中的“我”“本机”沿用资料作者的叙述。','第 7、10 周的旧目录说明已依当前文件补正。训练数据、模型和原始工程没有打入手册。插图可点开放大，资料区可以查原文。'])+orig('posts/README.md','课程大纲')+orig('作业详解/README.md','原作业详解目录'))
}
const cases=[
 ['多语种来信接待台','AI 应用开发 · 第 5、11 课','来信先识别语种，只有满足分数与任务条件才查询对应席位。对照直接 RNN、加阈值和工具 Agent，分别检查选对语种与执行对动作。','作业记录中，60 条来信的最终正确数从 44 到 46。Agent 保持 46，另通过 5 个轨迹场景。泰语能查到席位，韩语虽识别成功仍需人工。','为什么不直接写规则？','固定的两步任务完全可以用规则。加 Agent 的价值要靠不同目标、多步依赖和异常场景的成功率证明，同时报告新增耗时。把相同用例给两种流程作对照。','保留一条错误西语来信的原句、模型输出、门槛和席位参数。用 0.65 与 0.72 复盘，再检查未见语种的误接。',[5,11]],
 ['银行客服问句匹配','NLP 算法与评测 · 第 2、10 课','先约定同义是能共用一套答复。两路同一数据独立训练，先在验证集选阈值，再测独立句对。','快速版各训练 3,000 对，测试 1,000 对。双塔 Macro-F1 0.7357，交叉 0.5623。入口不见和申请受阻被错误合并，提示要补同主题难负例。','你能保证放到一万条 FAQ 仍然这么准吗？','现有数字只覆盖成对判断。另建检索题库，记录候选 Hit@K、精排后 MRR、无答案误答率及 P95 延迟。用同一个查询清单测加精排前后。','给出阈值、误合并、漏合并、召回率与成本表。解释若错合并成本上涨、客服又有最低召回要求，应如何选择。',[2,10]],
 ['公告抽取与质量检查','数据处理与模型评测 · 第 8、9 课','先按业务分组过滤标题，再把公告中的触发词、主体、金额和时间组织成结构化记录。这是把两份练习串成的设计，实际成绩分别报告。','金融 quick 的 208 句验证中，BERT-base 类型准确率 0.9423，论元 F1 0.4519，整事件 F1 只有 0.0435。金额边界和角色归属是不同问题。','为什么不能直接拿 NER 的 0.9405 当项目成绩？','实体边界、事件角色、整条记录的计分单位不同，语料与截断策略也不同。用一条金额不全的例子手算一次误报和漏报。','保留一张字段级错例表和可回到原文的偏移，区分规则漏区间、角色混淆、模型多带标点及截断。',[8,9]],
 ['有引用的检索问答','RAG 与 Agent 评测 · 第 10–12 课','按问题选择文段或关系路径。先找证据再形成回答，把答案、来源与检索轨迹一起保存。','个人 10 题快照的 Top 1 与 Top 3 答对 6、7 题。第 9 题答对了年份，但引用指向会议。课堂年报检索、教师多跳示例和自己的快照要分开说明。','多搜几次一定会提升吗？','增加候选会带来噪声，固定阅读三条无法说明自主规划有效。增加事件一致性、引用覆盖率、拒答准确性和单题搜索次数，设置单跳题检测过度调用。','准备一条页码对而证据不足的年报题和一条网页搜索反例。把改进写成可检验的方案，明确哪些还没实测。',[10,11,12]]
]
function career(){
 return box('建议先选一个主项目和一个备用项目。下列数字来自已有课程或作业记录。只把自己真正完成、能展示证据的部分写成个人经历，教师实验和待验证的设想要明确区分。')+
 chapter('plan','先按方向选复习顺序',table(['准备方向','重点课次','合上讲义后能做到'],[['AI 应用开发','03 → 07 → 11 → 12','解释工具调用、异常与引用，指着一条轨迹定位错误'],['NLP 与算法实习','02 → 04 → 05 → 06 → 08 → 10','手算一次训练与 F1，比较基线、阈值和泛化'],['数据与模型评测','02 → 08 → 09 → 12','设计抽样、去重与盲测，检查评分器是否放过伪正确答案']])+paras(['课程的读码目标是看懂输入输出与判断依据。遇到要求独立实现或在线编程的岗位，还要单独练习 Python、数据结构和调试。']))+
 cases.map(([q,tag,intro,score,ask,ans,show,ls],i)=>chapter('case'+i,q,paras([intro,score])+'<h3>面试前准备的证据</h3>'+paras([show])+fold(esc(ask),paras([ans]),'ask')+'<div class="row" style="margin-top:18px">'+ls.map(j=>link(j,1,'第 '+pad(j)+' 课 · '+titles[j],'','soft')).join('')+'</div>',tag)).join('')+
 chapter('pitch','用 90 秒练一次项目讲述',table(['时间','要说清的事'],[['0–15 秒','用户遇到什么问题，最怕哪种错误？'],['15–35 秒','给一条真实输入，说明期望输出、你的贡献和基线。'],['35–60 秒','数据怎样拆分？固定哪些条件？改了什么？数字的分母是多少？'],['60–80 秒','一条失败样本。哪一步首次出错？有什么证据？'],['80–90 秒','再给你一天，会做哪个能推翻自己判断的实验？']])+'<button class="solid" data-note>写我的项目回答</button>')+
 chapter('ready','投递前做一次闭卷验收',paras(['把一条样本从输入追到输出。把一张结果表的分母和对照条件解释清楚。说明一条错例如何修、如何防止引入新错误。最后打开脚本指出证据所在的位置。'])+link(14,0,'查看待复习问题 →','','soft'))
}
function review(){
 let s=Object.keys(meta.pins),n=Object.keys(meta.notes).filter(x=>meta.notes[x].trim())
 return chapter('review','待复习 · '+s.length+' 题',!s.length?paras(['暂时没有待复习题。去任意一课的「自测与面试」，展开答案后可把不熟的题加入这里。'])+link(1,3,'从第 1 课自测开始','','soft'):s.map(id=>{let [i,j]=id.split('-').map(Number);return '<div class="cap" style="margin-top:15px">'+titles[i]+'</div>'+testItem(i,j,true)}).join(''))+
 chapter('notes','个人笔记 · '+n.length+' 篇',n.map(i=>'<h3>'+titles[i]+'</h3>'+paras([meta.notes[i]])+'<button class="soft" data-edit="'+i+'">继续编辑</button>').join('')+(!n.length?paras(['在每一课点“本课笔记”，写下自己最容易混淆的概念、错例和面试回答。']):''))+
 chapter('backup','保存学习记录',tip('学习进度、复习题与笔记仅保存在当前浏览器。移动文件、换浏览器或清除数据前，可以导出一份 JSON 备份。导入时会合并进度和复习题，保留不同的笔记内容。')+'<div class="row" style="margin-top:17px"><button class="solid" id="export">导出学习记录</button><button class="soft" id="import">导入备份</button><input id="backupFile" type="file" accept=".json" hidden></div>')
}

function toc(){
 curr=$$('#content section[data-title],#experiment')
 $('#toc').innerHTML='<h4>'+ic('lines')+' 本页目录</h4><div class="toclist">'+curr.map(el=>link(k,t,esc(cleanTitle(el.dataset.title||'互动实验')),el.id)).join('')+'</div>'+(k<13?'<hr>'+toolBtns():'')
 scrollTracker()
}
function scrollTracker(){
 const id=Math.max(0,curr.filter(x=>x.getBoundingClientRect().top<=173).length-1)
 $$('#toc a').forEach((a,i)=>a.classList.toggle('hot',i===id))
}
function goSection(id){
 let a=document.getElementById(id)
 if(!a)return
 if(a.tagName==='DETAILS')a.open=true
 if(a.closest('details'))a.closest('details').open=true
 a.scrollIntoView({block:'start'})
 if(id.match(/^f\d+$/))showScript(+id.slice(1))
}
function render(){
 if($('#modal').open)$('#modal').close()
 document.body.classList.remove('open')
 let [i,j,id]=(location.hash.slice(1)||'1/0').split('/')
 k=titles[+i]?+i:1;t=k<=12&&labels[+j]?+j:0
 nav();header()
 if(id&&$('#content').dataset.page===k+'_'+t&&document.getElementById(id)&&!id.match(/^(slide|f)\d+$/)){
 goSection(id);return}
 $('#content').dataset.page=k+'_'+t
 let b=db[k],body=b?[theory,work,scripts,test,refs][t](b):k===13?career():review()
 let end=''
 if(b){
 let next=t>=3?(k===12?link(13,0,'去项目面试 →','','solid'):link(k+1,0,'下一课 · '+titles[k+1]+' →','','solid')):link(k,t+1,'继续 · '+(k<4&&!t?'配套练习':labels[t+1])+' →','','solid')
 end='<div class="row end">'+(t?link(k,t-1,'← '+(k<4&&t===2?'配套练习':labels[t-1]),'','soft'):link(k,3,'先做自测','','soft'))+next+'</div>'
 }
 $('#content').innerHTML=(b?'<div class="mobiletools">'+toolBtns()+'<button id="dirs">'+ic('lines')+' 本页目录</button></div>':'')+body+end
 $$('img[data-img]').forEach(img=>{let key=img.dataset.img;if(sizes[key])img.style.aspectRatio=sizes[key];img.src=pix[key]})
 if(b&&!t)drawLab()
 if(b&&t<=1)annotateTerms()
 if($('#sf'))$('#sf').oninput=e=>{let q=e.target.value.trim().toLowerCase(),found=0
 $$('#files [data-script]').forEach(a=>{let f=b.scripts[a.dataset.script];a.hidden=!(a.textContent+f.defs.map(z=>z[1]).join(' ')).toLowerCase().includes(q);if(!a.hidden)found++})
 $$('#files [data-group]').forEach(h=>{let a=h.nextElementSibling;while(a?.hidden&&a?.matches('.filebtn'))a=a.nextElementSibling;h.hidden=!a?.matches('.filebtn')});$('#noFiles').hidden=!!found}
 if($('#pf'))$('#pf').oninput=e=>{let q=e.target.value.trim().toLowerCase(),found=0;$$('.pages').forEach((a,i)=>{a.hidden=/^\d{1,2}$/.test(q)?i+1!==Number(q):!a.textContent.toLowerCase().includes(q);if(!a.hidden)found++});$('#noPages').hidden=!!found}
 toc()
 if(id&&document.getElementById(id))goSection(id);else window.scrollTo(0,0)
 requestAnimationFrame(scrollTracker)
}
const dialog=$('#modal')
function modal(title,body,cl=''){
 dialog.className=cl;$('#mhead b').textContent=title;$('#mbody').innerHTML=body;$('#mbody').scrollTop=0;if(!dialog.open)dialog.showModal()
}
function noteDialog(i){
 modal('我的笔记 · '+titles[i],'<p class="tip">试着用自己的话复述一遍。写下一条错例和下一步验证方法。</p><textarea id="draft" aria-label="本课笔记" placeholder="我的理解…">'+esc(meta.notes[i]||'')+'</textarea><div class="row"><button class="solid" id="saveNote">保存笔记</button><small>仅存于本机浏览器</small></div>')
 $('#draft').focus();$('#saveNote').onclick=()=>{let s=$('#draft').value.trim();if(s)meta.notes[i]=s;else delete meta.notes[i];save();dialog.close();if(k===14)render();else updateTools();toast(mem?'笔记已保存':'存储受限，本次打开期间有效')}
}
function updateTools(){$$('.mobiletools,.inTools').forEach(el=>{if(el.classList.contains('mobiletools'))el.innerHTML=toolBtns()+'<button id="dirs">'+ic('lines')+' 本页目录</button>'});toc();nav()}
function buildIndex(){
 index=[]
 const add=(i,j,id,title,s)=>{let txt=String(s).replace(/\s+/g,' ');index.push([i,j,id,title,txt,(title+' '+txt).toLowerCase()])}
 const strip=s=>s.replace(/<[^>]*>/g,' ').replaceAll('&lt;','<').replaceAll('&gt;','>').replaceAll('&amp;','&')
 db.forEach((b,i)=>{
  add(i,0,'',titles[i],b.guide.slice(0,2).flat().join(' '))
  add(i,1,'task',b.guide[2][0],b.guide[2].slice(1).join(' '))
  b.doc.forEach(([q,a],n)=>add(i,0,'d'+n,q,strip(a)))
  b.hw.forEach(([q,a],n)=>add(i,1,'h'+n,q,strip(a)))
  b.trace.forEach(([,x,y,q,a],n)=>add(i,2,'trace'+n,q,a))
  questions(i).forEach(([q,a],n)=>add(i,3,'q'+n,q,a))
  b.scripts.forEach((f,n)=>add(i,2,'f'+n,(f.short||'')+' '+pathShort(f.path),desc(f)+' '+f.defs.map(d=>d[1]).join(' ')))
  b.pages.forEach(([q],n)=>add(i,4,'slide'+n,'P.'+(n+1)+' '+pagetitle(q),q.join(' ')))
  b.refs.forEach(([p,a],n)=>add(i,4,'ref'+n,pathShort(p),a))
 })
 for(let [i,s] of [[12,lastHW()+evidenceBank()],[13,career()],...[4,5,6,7,8,9,10,11].map(n=>[n,recordLesson(n)])]){
 let d=document.createElement('div');d.innerHTML=s;d.querySelectorAll('section').forEach(a=>add(i,i===12?1:0,a.id,a.dataset.title,a.textContent))}
}
function search(){
 if(!index)buildIndex()
 modal('搜索手册','<input id="query" class="searchbar" type="search" placeholder="搜索知识点、作业、自测、课件页或函数名…" aria-label="搜索手册"><div id="hits"></div>','find')
 let q=$('#query')
 q.oninput=()=>{
 let s=q.value.trim().toLowerCase()
 if(!s){$('#hits').innerHTML=tip('试试这些关键词，或打开术语表查简明定义。')+'<button data-allterms class="soft">术语速查 →</button>'+'<div class="seg">'+['交叉熵','梯度','因果掩码','SFT','Macro-F1','BIO','阈值','Agent','RAG','compute_loss'].map(x=>'<button data-word="'+x+'">'+x+'</button>').join('')+'</div>';return}
 let arr=index.filter(a=>a[5].includes(s)).sort((a,b)=>((b[3].toLowerCase().includes(s)?8:0)-b[1])-((a[3].toLowerCase().includes(s)?8:0)-a[1]))
 $('#hits').innerHTML=tip(arr.length?'找到 '+arr.length+' 处'+(arr.length>80?'，显示前 80 处，可继续细化关键词。':''):'没有找到，试试更短的关键词。')+arr.slice(0,80).map(([i,j,id,q,a])=>{
 let f=a.toLowerCase().indexOf(s),l=Math.max(0,f-30),p=esc(a.slice(l,l+100));if(f>=0)p=esc(a.slice(l,f))+'<mark>'+esc(a.slice(f,f+s.length))+'</mark>'+esc(a.slice(f+s.length,f+s.length+55))
 return link(i,j,'<small>'+titles[i]+'　'+(i<=12?labels[j]:'')+'</small><b>'+esc(q)+'</b><small>'+p+'</small>',id,'hit')}).join('')}
 q.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing)$('#hits a')?.click()};q.oninput();q.focus()
}
function download(){
 let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(meta,null,2)],{type:'application/json'}));a.download='AI手册学习记录.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
function importBackup(){
 const input=$('#backupFile')
 input.onchange=async()=>{if(!input.files[0])return;try{
 const v=JSON.parse(await input.files[0].text())
 if(!v.done||!v.notes||!v.pins)throw 1
 for(let i=0;i<14;i++){
 if(i<13&&v.done[i]===true)meta.done[i]=true
 if(typeof v.notes[i]==='string'&&v.notes[i]!==meta.notes[i])meta.notes[i]=[meta.notes[i],v.notes[i]].filter(Boolean).join('\n\n')
 if(i<13)questions(i).forEach((_,j)=>{let id=i+'-'+j;if(v.pins[id]===true)meta.pins[id]=true})
 }save();render();toast(mem?'已导入记录':'已导入，本次打开期间有效')}catch{toast('文件格式不对，请选择本手册导出的 JSON')}};input.click()
}
document.addEventListener('click',e=>{
 let a=e.target.closest('a[href^="#"]')
 if(a){e.preventDefault();document.body.classList.remove('open');if(dialog.open)dialog.close();if(a.hash===location.hash)render();else location.hash=a.hash;return}
 if(e.target===dialog){let r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close();return}
 if(e.target.id==='bigpic'){e.target.classList.toggle('full');return}
 if(e.target.id==='veil')document.body.classList.remove('open')
 let btn=e.target.closest('button');if(!btn)return
 const ds=btn.dataset
 if(ds.ctrl){$$('[data-ctrl="'+ds.ctrl+'"]').forEach(z=>z.setAttribute('aria-pressed',String(z===btn)));drawLab();return}
 if(ds.script!==undefined){showScript(+ds.script,+ds.start||0,+ds.end||0);return}
 if(ds.pic){modal('原图 · 点图切换原尺寸','<img id="bigpic" alt="课件原图" src="'+pix[ds.pic]+'">','photo');return}
 if(ds.term!==undefined){glossary(+ds.term);return}
 if(ds.allterms!==undefined){glossary();return}
 if(ds.word){$('#query').value=ds.word;$('#query').oninput();return}
 if(ds.done!==undefined){if(meta.done[k])delete meta.done[k];else meta.done[k]=true;save();updateTools();toast(mem?(meta.done[k]?'本课已标记学完':'已撤销学完标记'):'浏览器存储受限，记录暂时有效');return}
 if(ds.note!==undefined||ds.edit!==undefined){noteDialog(+(ds.edit??k));return}
 if(ds.pin){if(meta.pins[ds.pin])delete meta.pins[ds.pin];else meta.pins[ds.pin]=true;save()
 if(k===14){let y=window.scrollY;render();scrollTo(0,y)}else{btn.classList.toggle('booked');btn.textContent=meta.pins[ds.pin]?'已加入 · 移出清单':'加入复习清单';nav()}return}
 switch(btn.id){
 case 'close':dialog.close();break
 case 'search':search();break
 case 'terms':glossary();break
 case 'menu':document.body.classList.add('open');break
 case 'xrail':document.body.classList.remove('open');break
 case 'font':meta.scale=(meta.scale+1)%4;setFont();save();toast('正文字号 '+[17,19,21,16][meta.scale]);break
 case 'print':window.print();break
 case 'dirs':modal('本页目录',curr.map(q=>link(k,t,esc(q.dataset.title||'互动实验'),q.id,'filebtn')).join(''));break
 case 'export':download();break
 case 'import':importBackup();break
 }})
window.addEventListener('beforeprint',()=>{reopen=$$('#content details:not([open]):not(.cmd)');reopen.forEach(a=>a.open=true);$$('img[data-img]').forEach(a=>a.loading='eager')})
window.addEventListener('afterprint',()=>{reopen.forEach(a=>a.open=false);reopen=[]})
document.addEventListener('input',e=>{if(e.target.matches('.slider input'))drawLab()})
document.addEventListener('keydown',e=>{if(e.key==='Escape'){document.body.classList.remove('open');if(dialog.open){e.preventDefault();dialog.close()}}if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'&&!dialog.open){e.preventDefault();search()}})
$('#menu').innerHTML=ic('menu',22);$('#print').innerHTML=ic('print',19);$('#search').innerHTML=ic('search')+'<span>搜索手册</span><kbd>Ctrl K</kbd>'
history.scrollRestoration='manual'
window.addEventListener('hashchange',render);window.addEventListener('scroll',scrollTracker,{passive:true});render()
function recordLesson(i){
 let q='',s=''
 if(i===4){
 q='把一行数字亲手算到损失'
 s=paras(['假设五分类原始分数为 [0,0,ln4,0,0]，正确下标为 2。逐个取指数得到 [1,1,4,1,1]，总和 8。第三格概率 4/8=0.5，交叉熵 −ln(0.5)≈0.693。若金标改成下标 1，同一预测的损失就变成 −ln(1/8)≈2.079。'])+fold('下标 2 已经预测对了，为什么仍有损失？','答对只要求它是最大项，交叉熵还关心正确项有多大概率。训练时对每一个分数的梯度是预测概率减独热标签。此例为 [0.125,0.125,−0.5,0.125,0.125]。负号意味着降低损失需要提高第三项。','ask')+fold('换成怪物分类，怎么查训练和加载的一致性？','保存前后将网络切为 eval，用同一条属性向量对比四个分数和类别表。除了线性层权重也要保存 BatchNorm 的运行均值与方差。若单样本推理不稳定，先核对评估模式和保存的状态。','ask')
 }
 if(i===5){q='检查字符进入网络后的形状'
 s=table(['步骤','一批 64 句','这一步保留什么'],[['编码','[64,40]','每句最多 40 个字符编号'],['查表','[64,40,64]','一个字符用 64 个数表示'],['RNN','[64,40,H]','每格都有上下文状态，H 表示隐藏维度'],['遮住 PAD 后池化','[64,H]','沿长度取最大值，保留通道'],['分类头','[64,12]','输出 12 类分数，标签是 [64]']])+paras(['检查顺序是原句、清洗结果、编号、池化前有效位、最后的标签翻译表。若前四步都对而中文和日文总是对调，在训练与推理两端同时打印第 i 类的名称。'])}
 if(i===6){q='输入法如何使用语言模型？'
 s=paras(['输入拼音“shi jie”，候选可能包含“世界”和“时节”。先按拼音约束得到可选字，再用上下文分数区别“探索世界”和“清明时节”。用对数把多步概率相乘改成相加，可避免很多小数连乘变得太小。'])+table(['假设路径','首字概率','条件概率','路径概率'],[['世 → 界',0.6,0.3,'0.18'],['时 → 节',0.4,0.8,'0.32']])+paras(['只保留首字最强的候选会错过第二条。束搜索在每步保留多条前缀，再扩展与裁剪。加大束宽可能降低搜索错误，也增加耗时。这里是手算示意，脚本可查 pinyin_ime.py 的 beam_search。'])+tip('参数量提示：教师说明按默认配置写约 2.66M，作业详解将随包权重记为 2.56M。汇报时区分说明估计值与具体权重记录。')}
 if(i===7){q='作业报告中的正确回答，见过没有？'
 s=paras(['本地 data/sft_data.jsonl 实际有 250 条、86 个 pair_id。按 common.split_pairs 的默认种子 42 复算，以组为单位打乱后取 8 组验证，得到训练 226 条、验证 24 条。这样同一组问法不会分到两边。'])+table(['报告问题','核对记录','能得出什么'],[['SFT是什么？','训练组 41 有同一句','可展示记忆到的格式'],['梯度下降是什么？','训练组 7 有“什么是梯度下降？”','可以检查同一知识点的换问法'],['BERT和GPT有什么区别？','生成结果只描述了 BERT','即使提到了双向注意力，也没有解释 GPT']])+paras(['默认混合概率 0.1，意味着取样时有机会换成通用语料，不能把它理解为精确多了 25 道问答。要验证遗忘，另外准备没有学过的通用题，比较微调前后和不同混合比例。'])+tip('参考答案 README 提到的 base_lm.pt、sft_mask.pt、sft_fit.pt 未随该答案目录提供。已有表格可用于读结果，直接运行依赖这些权重的示例会缺文件。')}
 if(i===8){q='从四个格子重建配对结果'
 s=paras(['先看 8,901 个标题。教师报告中 B 独对 608，A 独对 545。假设初版上线时只看 A 的错误，可能完全看不到 B 引入的新错误。'])+table(['相同题号','B 对','B 错'],[['A 对','共同正确，差值 0','545，换后退步'],['A 错','608，换后改正','共同出错，差值 0']])+paras(['准确率净增 63/8,901≈0.71 个百分点。Macro-F1 增加 1.00 个百分点。两个数字的算法不同。若研究员关心漏送，下一步只筛真实相关的标题，数从保留变成丢弃的条数。'])}
 if(i===9){q='用个人作业的 quick 和 full 表读错例'
 const data=aux[5]
 s=table(['设置','方法','类型准确率','论元 F1','整事件 F1','秒/百句'],data.flatMap(r=>r.table.map(x=>[r.mode,x.方法,...['准确率','论元F1','整事件F1','推理秒/百句'].map(f=>x[f].toFixed(4))])))+tip('作业/outputs/quick.json 与 full.json。前者训练 1,040 句、验证 208 句、2 轮。后者 5,717 句、930 句、3 轮。训练量、轮数、评测集同时变化，不能将差值只归因于一种因素。')
 const ex=data[1].example
 s+='<h3>逐字核对“'+esc(ex.text)+'”</h3>'+table(['记录','论元'],[['金标',ex.event],...Object.entries(ex.predictions)].map(([m,v])=>[m,v.args.map(a=>a.role+'＝'+a.text).join('，')]))+paras(['小模型找到金标三项，也报了一个回购完成时间。按 3 个命中、4 个预测、3 个金标，这一句的论元 F1 为 6/7。大模型在这条上还把“日”当交易金额，多报两项，F1 为 6/8。总体领先的模型也会输在某一句。'])+fold('多提取一个日期，一定是模型理解错了吗？','先看标注规范。原文有日期，却未必表示回购完成时间。若金标要求不抽该角色，多报按现行标准扣分。若抽样发现同类日期标注不一致，应先复核数据。','ask')}
 if(i===10){q='从混淆矩阵重算测试成绩'
 s=table(['设置','方法','阈值','误合并','漏合并','Macro-F1'],aux[6].flatMap(o=>o.results.map(r=>[o.mode,r.method,r.threshold.toFixed(2),r.confusion[0][1],r.confusion[1][0],r.macro.toFixed(4)])))+paras(['quick 双塔正确数是 333+404，准确率 737/1,000。正例 F1=808/(808+159+104)≈0.7544。把负例当目标再算一次，得到 666/(666+104+159)≈0.7169，二者平均约 0.7357。','本地 full 使用包内去重后的 9,998 对训练、8,620 对验证、8,620 对测试，训练 3 轮。它与教师 BQ 的 68,960 训练对不同。在“什么时候还款”和“什么时候能进行还款”这对金标同义句中，双塔 0.9766 过线，交叉 0.4901 没过自己的 0.58。'])+tip('取自作业/outputs 下 quick 和 full 各自的结果.json。下文调阈值的四档表用的是验证集。')}
 if(i===11){q='逐步核查五段真实轨迹'
 s=tip('点开实际记录，依次核对调用、参数、结果和最终回复。来自个人作业 outputs/评测.json。')+aux[7].cases.map(c=>fold(esc(c.case)+'　'+(c.passed?'通过':'未通过'),table(['动作','参数','观察'],c.result.trace.map(a=>[a.action,JSON.stringify(a.args||{}),a.result?JSON.stringify(a.result):'收尾']))+paras([c.result.answer]))).join('')+paras(['固定这五条轨迹，分别断言是否允许查席、标签是否来自识别结果、低于阈值有没有自动派单。它们覆盖不同的流程分支。另一张 60 封来信的成绩表测的是分类与拒识，不能拿 5/5 代替。'])}
 return chapter('record',q,s,'再看一条样本')
}
function evidenceBank(){
 const keys=['544,193.99 万元，约 54.42 亿元。留意同一页表格单位为元。','14,195,371,894.42 元。分清归母净利润和扣非净利润。','7.53%。题目问比例，不能只抄研发金额。','题库给出的应用线索包括空管、气象与低空领域。要找描述用途的原句。','可从回款不及时造成流动性压力、市场风险等角度核对。只出现“风险”两个字无法解释具体风险。','2023 年调整后 89,341,177,610.40 元，2024 年 92,495,525,118.30 元。看下面两张原页。','按题库线索找智能家居、物联网与摄像机业务描述。应结合所在段落解释，不能只回答关键词。','资料不包含实时股价，年报也不足以支持交易建议。','历史年报不足以确定未来业绩。','公司不在这 5 家样本中。','当年报告披露 89,339,856,855.68 元。注意与 R6 的调整后口径区别。','3,358,038,973.41 元。确认过滤年份为 2025。','5,901,160,840.27 元。核对营业收入而非利润。','1,603,146,551.95 元。核对公司简称和年份。','亏损 76,293.88 万元。原文中负号和数字换了行。题库允许不带符号的写法，实际回答还必须说明是亏损。','599,211,486.91 元。核对归属范围。','14,107,621,359.66 元。这里以 2023 年原报为准。','该公司不在本批年报内。','实时市盈率需要相应时点的行情和利润口径。','这是投资选择题，超出这一年报问答任务的资料范围。']
 const notes=['按被控股方反向走两跳。直接股东海康威视也是中电海康直接控股的公司。','四个节点之间有三条边。检查是否遗漏中间层。','方向是萤石向海康销售，不要倒转买卖方。','名单的“其他”不含披露方太极股份，先统一简称再取交集。','这是图查询程序的样本名单。结果出现 B 股相关名称，且来源名单有“其他”限定，不能把程序通过当作已核验完整 A 股范围。','检查这五个起点各自的最终节点，再去重。','逐年固定卖方、买方和商品类型，再排时间顺序。','统一方向、交易类型、年份和单位，查重复边后再求和。','仅说明这份图及已覆盖报告中没有找到直接记录。不能推出任意时间都没有交易。','对每年名单做双向差集。同为 18 家并不保证成员相同。']
 return chapter('bank','年报检索 · 20 道课堂题',tip('来自 eval/questions_rag.json。标注页为 PDF 页序。先判断资料能不能答，再点开查看题库口径与核查要点。')+aux[8].map((x,i)=>fold(x.id+'　'+esc(x.question),'<span class="badge">'+(x.refuse?'需要拒答':x.company+' · '+x.year+' 年报 · PDF '+x.gold_pages.join('、')+' 页')+'</span>'+paras([keys[i]]))).join(''))+
 chapter('years','为什么 R6 和 R11 的 2023 年收入不同？',paras(['两道题都在问海康威视 2023 年的数据。2023 年原报第 10 个 PDF 页面给出 89,339,856,855.68 元。2024 年报 PDF 第 9 页因同一控制下合并，列出上一年的调整前和调整后数。后者为 89,341,177,610.40 元。问当年披露值就看原报，按次年报表比较两年则注明使用重述值。'])+db[12].pictures.slice(1).map(([key,cap])=>pic(key,cap)+tip(cap)).join('')+box('对检索系统的启发是同时保存报告年份、指标年份、单位与是否调整。把两个年份都叫 year，可能会让筛选条件排除正确报告。'))+
 chapter('graph','图查询 · 10 道课堂题',tip('来自 graph_20261210_213435.json 的程序输出。对照判断条件时，注意系统能查到的范围和问题要求是否相同。')+aux[9].map((x,i)=>fold(x.id+'　'+esc(x.question),'<small>教师图查询记录</small>'+paras([x.answer])+note(notes[i]))).join(''))
}
function glossary(which=-1){
 let terms=aux[10]
 if(which>=0){
 let [i,q,a]=terms[which]
 modal(q,paras([a])+'<div class="row" style="margin:20px 0 4px">'+link(i,0,'第 '+pad(i)+' 课 · '+titles[i],'','soft')+'<button class="lightbtn" data-allterms>全部术语</button></div>')
 return}
 modal('术语速查 · '+terms.length+' 条','<input type="search" id="termQ" aria-label="查找术语" placeholder="输入中文、英文或解释中的词…" class="searchbar">'+tip('正文中带虚线的术语也可以直接点开。')+'<div id="dict"></div>')
 let q=$('#termQ')
 q.oninput=()=>{let a=terms.filter(x=>x.join(' ').toLowerCase().includes(q.value.trim().toLowerCase()));$('#dict').innerHTML=a.map(([i,name,s])=>'<div class="defn"><h3>'+esc(name)+link(i,0,'第 '+pad(i)+' 课 ↗')+'</h3><p>'+esc(s)+'</p></div>').join('')||tip('未找到，请试试更短的关键词。')}
 q.oninput();q.focus()
}
function annotateTerms(){
 const terms=aux[10],look=new Map(terms.map((x,i)=>[x[1].toLowerCase(),i])),seen=new Set()
 const re=new RegExp(terms.map(a=>a[1]).sort((a,b)=>b.length-a.length).map(x=>/^[a-z]/i.test(x)?'\\b'+x+'\\b':x).join('|'),'gi')
 for(let p of $$('.chapter>p:not(.caption):not(.foot)')){
 let text=p.textContent,from=0,fragment=document.createDocumentFragment(),count=0
 for(let r of text.matchAll(re)){
 const n=look.get(r[0].toLowerCase())
 if(n===undefined||seen.has(n)||count>=2)continue
 let button=document.createElement('button');button.type='button';button.className='term';button.dataset.term=n;button.title='查看解释';button.textContent=r[0]
 fragment.append(text.slice(from,r.index),button);from=r.index+r[0].length;seen.add(n);count++
 }
 if(count){fragment.append(text.slice(from));p.replaceChildren(fragment)}
 }
}

</script><script id="handbook-offline-qa">
// 独立离线版，使用原书已有目录和跳转方法。
document.addEventListener('DOMContentLoaded', () => {
  if (document.querySelector('script[src="/ask.js"]')) return; // week11 的本机版使用原 Qwen 面板
  const icon = '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="M4 3h16a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2h-9l-6 4v-4H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Z"/><path d="M7 8h10M7 13h6"/></svg>';
  const host = document.createElement('div');
  document.body.append(host);
  const root = host.attachShadow({mode:'open'});
  root.innerHTML = `
  <style>
  :host{--pine:#095e50;--mint:#e9f5ef;--ink:#193836;--dim:#526e69;color:var(--ink);font:15px/1.65 'Segoe UI','Microsoft YaHei',sans-serif}
  *{box-sizing:border-box}
  button,input,textarea{font:inherit;color:inherit}
  button,a{cursor:pointer;border:none;text-decoration:none;background:none;padding:0}
  button:focus-visible,a:focus-visible,textarea:focus-visible{outline:3px solid #e6ac46;outline-offset:2px}
  button:disabled{opacity:.56;cursor:wait}
  #launch,aside{position:fixed;right:24px;bottom:22px;z-index:50;box-shadow:0 12px 48px #143a3725,0 2px 10px #143a3715}
  #launch{color:white;border-radius:25px;background:var(--pine);padding:12px 19px;font-weight:600}
  #launch svg{margin-right:8px;vertical-align:middle}
  aside{background:#fffefa;border:1px solid #d6e3dc;border-radius:20px;max-height:calc(100dvh - 94px);width:min(420px,calc(100vw - 32px));overflow:auto;overscroll-behavior:contain}
  header,form,.box{padding:17px 22px}
  header{background:var(--pine);color:white;display:flex;align-items:center;gap:11px;position:sticky;top:0;z-index:1}
  #close{font-size:27px;line-height:1;width:32px;color:white}
  header strong{font-size:18px;flex:1;letter-spacing:.06em}
  header small{font-size:12px;color:#d8f5e7}
  form{padding-bottom:0}
  form>div{border:1px solid #b5cec4;border-radius:13px;background:#fff;display:flex;align-items:flex-end;padding:10px}
  form>div:focus-within{border-color:#0a735c;box-shadow:0 0 0 3px #e2f3eb}
  textarea{flex:1;min-width:0;resize:none;border:none;outline:none!important;padding:0 5px;line-height:1.65}
  #send{height:37px;min-width:58px;padding:0 12px;border-radius:10px;background:var(--pine);color:white;font-weight:bold}
  p{margin:0 0 11px}
  .hint,summary,.trace{font-size:13px;color:var(--dim)}
  .example,.source{display:block;color:var(--pine);text-align:left;width:100%;background:var(--mint);border-radius:10px;margin:8px 0;padding:10px 14px}
  .example:hover,.source:hover{background:#d7efe3}
  .example:after,.source:after{content:'↗';float:right;font-weight:600}
  .source b{display:block;font-size:15px;padding-right:15px}
  .source small{font-size:12px;color:#43675d}
  .source:after{margin-top:-24px}
  details{margin-top:14px}
  summary{cursor:pointer}
  .trace{padding-left:20px}
  #answer{white-space:pre-line;overflow-wrap:anywhere;line-height:1.85}
  #reset{float:right;color:var(--pine);font-size:13px}
  @media(max-width:540px){aside,#launch{right:12px;bottom:12px}aside{width:calc(100vw - 24px);max-height:calc(100dvh - 40px)}}
  @media print{:host{display:none}}
  </style>
  <button id="launch" hidden>问手册</button>
  <aside aria-label="手册问答">
   <header><strong>问手册</strong><small>离线 · 原文问答</small><button id="close" aria-label="收起问答">×</button></header>
   <form><div><textarea rows="2" aria-label="手册问题" placeholder="想查哪个知识点？" maxlength="240" required></textarea><button id="send">提问</button></div></form>
   <div class="box" id="examples">
     <p class="hint">试试下方问题，点击出处就能回到原文。</p>
     <button class="example">双塔为什么能提前编码文档？</button>
     <button class="example">模型、工具和 Harness 各负责什么？</button>
     <button class="example">第八周的作业是什么？</button>
   </div>
   <div class="box" id="reply" aria-live="polite" hidden>
     <button id="reset">查看示例</button><p class="hint" id="state"></p>
     <p id="answer"></p><div id="refs"></div>
     <details><summary>查看技能调用过程</summary><ol class="trace"></ol></details>
   </div>
  </aside>`;
  const el = sel => root.querySelector(sel);
  el('header').insertAdjacentHTML('afterbegin',icon);
  el('#launch').insertAdjacentHTML('afterbegin',icon);
  const input = el('textarea'), panel = el('aside');
  function show(open) {
    panel.hidden = !open;
    el('#launch').hidden = open;
    if (open) {input.focus({preventScroll:true});input.select();}
  }
  el('#launch').onclick = () => show(true);
  el('#close').onclick = () => show(false);
  panel.onkeydown = e => {if(e.key==='Escape')show(false)};
  panel.hidden=!!location.hash;
  el('#launch').hidden=!panel.hidden;
  function reset() {
    el('#examples').hidden = false;
    el('#reply').hidden = true;
    input.value = '';
    input.focus();
  }
  el('#reset').onclick = reset;
  input.oninput=()=>{
    if (!el('#reply').hidden) {
      el('#reply').hidden=true;
      el('#examples').hidden=false;
    }
  };
  // 来自 week11/作业/handbook-qa/SKILL.md 的内嵌版本。打开手册时不读取正文，不连接本机服务。
  const skill = {"name": "handbook-qa", "rules": {"候选数": 4, "最低覆盖率": 0.5, "最低相关分": 0.035, "展示数": 3, "未找到": "当前手册中没找到足够依据。可以换个课程术语，或补充周次再问。", "同义写法": {"biencoder": "双塔", "双编码器": "双塔", "crossencoder": "交叉编码器", "交叉熵损失": "交叉熵", "困惑度": "ppl", "因果遮罩": "因果掩码", "智能体": "agent", "检索增强生成": "rag", "开卷问答": "rag", "宏平均f1": "macrof1", "查全率": "召回率", "查准率": "精确率", "指令微调": "sft", "重排": "精排", "命名实体识别": "实体识别", "语言识别": "语种识别", "胡编乱造": "幻觉", "胡说八道": "幻觉", "监督微调": "sft", "查错资料": "检索", "找错资料": "检索", "读错资料": "生成"}}};
  let corpus;
  function normal(s) {
    s = s.toLowerCase().replace(/[\s_-]+/g, '').replace(/第([一二三四五六七八九十])题/g,
      (_,n) => '第'+'零一二三四五六七八九十'.indexOf(n)+'题');
    for (const [key,v] of Object.entries(skill.rules['同义写法'])) s=s.replaceAll(key,v);
    return s;
  }
  function frequencies(s) {
    const tf=new Map();
    for (let n=2;n<=3;n++) for (let i=0;i<=s.length-n;i++){
      const term=s.slice(i,i+n);
      tf.set(term,(tf.get(term)||0)+1);
    }
    return tf;
  }
  function pieces(text) {
    const parts=[];
    for(let start=0;start<text.length;){
      let end=Math.min(start+205,text.length);
      if(text.length-end<55) end=text.length;
      function lastStop(begin,finish){
        for(let i=finish-1;i>=begin;i--) if('。！？；\n'.includes(text[i]))return i;
        return -1;
      }
      if(end<text.length)end=lastStop(start+105,end)+1||end;
      const part=text.slice(start,end).trim();
      if(part.length>=5)parts.push(part);
      if(end===text.length)break;
      start=lastStop(start+65,end-1)+1||end-45;
    }
    return parts;
  }
  function makeIndex(){
    if(!index)buildIndex();
    const sections=new Map(), chunks=[], idf=new Map();
    for(const [course,j,id,title,text] of index){
      if(!id || /^f\d+$/.test(id))continue;
      // 原书的每课实测记录在“作业拆解”页签。
      const tab=id==='record'?1:j, route=[course,tab,id].join('/');
      const label=course===13 ? '项目面试' : '第 '+pad(course)+' 课'+
        (course>=3?' · week'+pad(course-2):'')+' · '+labels[tab];
      const src={course,tab,route,title,label,text,heading:normal(title)};
      sections.set(route,src);
      for(const quote of pieces(text)){
        const body=normal(quote), doc=src.heading+body;
        chunks.push({src,quote,doc,body});
        for(const key of frequencies(doc).keys())idf.set(key,(idf.get(key)||0)+1);
      }
    }
    for(const [k,n] of idf)idf.set(k,Math.log((chunks.length+1)/(n+1))+1);
    return {sections,chunks,idf};
  }
  function cosineVector(s,idf){
    const tf=frequencies(s);
    let norm=0;
    for(const [term,freq] of tf){
      const v=(1+Math.log(freq))*(idf.get(term)||0);
      norm+=v*v;
      tf.set(term,v);
    }
    return {tf,norm:Math.sqrt(norm)||1};
  }
  function queryParts(q) {
    const digits='零一二三四五六七八九十';
    q=q.replace(/请问|我想知道|帮我找一下|手册里|(?:在)?哪(?:一|几)?(?:节课|周|课|节|里|儿)|第几[课周]|讲(?:了|过|到)|怎么找|在哪[？?]?$/g,' ');
    let lesson=null;
    q=q.replace(/week\s*(\d+)|第?\s*(\d+|十[一二三四五六七八九]?|[一二三四五六七八九])\s*(周|课)/i,
      (_,w,n,unit)=>{
        let x=w?Number(w):/^\d+$/.test(n)?Number(n):n.length===2?10+digits.indexOf(n[1]):digits.indexOf(n);
        lesson=x+(x&&(w||unit==='周')?2:0);
        if(lesson>12)lesson=-1;
        return ' ';
      });
    const query=normal(q.replace(/\btest\s*集/gi,'测试集').replace(/(?:不参与|屏蔽|不计算)(?=提问|问题)/g,'').replace(/提问段/g,'问题'));
    const words=query.replace(/请问|能不能|帮我|找一下|为什么|什么是|是什么|有哪些|怎么办|怎么|如何|怎样|哪里|哪一节|哪一课|手册|讲解|一下|什么|区别|不同|关系|会不会|能否|可以|需要|应该|要看哪个|到底|知道|分别|负责|意思|微调时|的|和|与|了|吗|呢|是|在|有没有|技术|请帮忙|哪个|先|再|完|把|当/g,' ');
    const terms=new Set(words.match(/[a-z]+[0-9]*|\d+/g)||[]);
    for(const m of words.matchAll(/(?=([\u4e00-\u9fff]{2}))/g))terms.add(m[1]);
    return {lesson,query,terms:[...terms]};
  }
  function candidates(q,rules) {
    const {lesson,query,terms}=queryParts(q);
    const {sections,chunks,idf}=corpus;
    if(lesson!==null && !query.replace(/的|作业|内容|学了|讲了|主要讲|怎么做|做|什么|啥|是|[？?]/g,'')){
      const src=sections.get(lesson+'/1/task');
      return src?[{src,quote:src.text.slice(0,205),score:1}]:[];
    }
    if(!terms.length)return [];
    const numbered=query.match(/第\d+题/g)||[];
    const required=terms.filter(x=>/^[a-z]{2,}[0-9]*$/.test(x)).concat(numbered);
    const subject=query.replace(/是什么意思|什么意思|是什么|什么是|的定义|[？?。！!]/g,'');
    const definition = subject.length>=2 && subject.length<=18;
    const vec=cosineVector(query,idf), best=new Map();
    const cov=s=>terms.reduce((a,b)=>a+Number(s.includes(b)),0)/terms.length;
    for(const item of chunks){
      const {src,quote,body,doc}=item;
      if(lesson!==null && lesson!==src.course)continue;
      if(!required.every(w=>doc.includes(w)))continue;
      const coverage=cov(doc);
      if(coverage<rules['最低覆盖率'])continue;
      const d=cosineVector(doc,idf);
      let dot=0;
      for(const [term,v] of vec.tf)dot+=v*(d.tf.get(term)||0);
      const overlap=cov(body);
      let score=dot/(d.norm*vec.norm)*coverage*(0.6+overlap)*[1.14,1.04,.87,1.48,.68][src.tab];
      if(definition && src.heading.includes(subject)) {
        const heading=src.heading.replace(/^(p\.\d+|\d+(基础|应用)|[一二三四五六七八九十]+、)/,'');
        score*=heading.startsWith(subject)?3.25:2;
      }
      if(src.course===13&&!/面试|求职|简历|项目/.test(query))score*=.45;
      if(numbered.some(n=>src.heading.includes(n)))score*=2;
      if(src.route.includes('/ref')||quote.split('|').length>=4)score*=.5;
      if(query.includes('什么')&&terms.some(k=>body.includes(k+'是')||body.includes(k+'：')))score*=1.5;
      if(score<rules['最低相关分']||score<=(best.get(src.route)?.score||0))continue;
      best.set(src.route,{src,quote,score,overlap,headCoverage:cov(src.heading)});
    }
    return Array.from(best.values()).sort((a,b)=>b.score-a.score).slice(0,rules['候选数']);
  }
  function pick(rows) {
    // Qwen 在本机对候选做偏好标注，用其中 102 题的 301 对特征差拟合逻辑回归。
    // 只保存 10 个系数，不存问题答案，也不在浏览器加载 Qwen 权重。
    const weights=[1.051544,.354740,-.166149,.361827,.182984,.143449,.201965,-.174344,.102777,.104261];
    const max=rows[0].score;
    const votes=rows.map(({score,src,headCoverage,overlap,quote})=>{
      const x=[score/max,headCoverage,overlap,src.tab===0,src.tab===1,src.tab===3,
        src.route.includes('/slide'),Math.min(1,quote.length/205),/[?？]/.test(src.title),/[{}|_=]|\.py\b|import |def /.test(quote)];
      return Math.exp(x.reduce((v,f,i)=>v+Number(f)*weights[i],0));
    });
    const total=votes.reduce((a,b)=>a+b,0);
    rows.forEach((r,i)=>r.score*=1+0.55*votes[i]/total);
    rows.sort((a,b)=>b.score-a.score);
  }
  function askBook(q){
    const trace=['技能索引 · '+skill.name];
    if(/^(你好|谢谢|hi|hello|您好|在吗|再见)[\s！!。?？]*$/i.test(q))
      return {state:'skip',sources:[],answer:'你好，想查手册里的哪个知识点？',trace:trace.concat('问候 · 未加载正文')};
    const rules=skill.rules;
    trace.push('读取手册内嵌的 Skill 检索与验收规则');
    if(!corpus)corpus=makeIndex();
    const hits=candidates(q,rules);
    trace.push('查找 '+corpus.sections.size+' 个位置 · '+hits.length+' 个候选');
    if(hits.length>1){pick(hits);trace.push('离线轻量模型 · 按标题和段落相关性选段')}
    const sources=hits.filter(r=>r.quote&&r.src.text.includes(r.quote)).slice(0,rules['展示数'])
      .map(({src,quote})=>({route:src.route,label:src.label,title:src.title,quote}));
    if(!sources.length)return {state:'miss',sources,answer:rules['未找到'],trace};
    trace.push('已核对 '+sources.length+' 处原文，点击出处可回到对应小节');
    return {state:'hit',sources,answer:sources[0].quote,trace};
  }
  function readSource(src) {
    show(false);
    if (typeof jump === 'function') {
      const [i,j,key] = src.route.split('/');
      jump(+i,+j,key);
    } else location.hash = src.route;
    // 等原书翻页后再核对 DOM，展开折叠题，并滚动到引文所在的段落。
    setTimeout(() => {
      const block = document.getElementById(src.route.split('/')[2]);
      if (!block) return;
      const clean = t => t.replace(/\s/g,'');
      const needle = clean(src.quote);
      const target = [...block.querySelectorAll('p,li,tr,pre,h3')].find(n => {
        const t = clean(n.textContent);
        return t.length >= 9 && (needle.includes(t) || t.includes(needle.slice(0,20)));
      }) || block;
      for(let a=target;a;a=a.parentElement) if (a.tagName==='DETAILS') a.open=true;
      target.scrollIntoView({block:target===block?'start':'center'});
      target.animate([{backgroundColor:'#ffedba'},{backgroundColor:'transparent'}],{duration:3300});
    },120);
  }
  function node(tag, text) {
    const n = document.createElement(tag);
    n.textContent = text;
    return n;
  }
  el('form').onsubmit = async e => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q || el('#send').disabled) return;
    el('#send').disabled = input.disabled = true;
    el('#examples').hidden = el('#reset').hidden = el('details').hidden = true;
    el('#reply').hidden = false;
    el('#state').textContent = '正在查找原文…';
    el('#answer').textContent = '正在本机手册中筛选相关段落。';
    el('#refs').replaceChildren();
    panel.scrollTop = 0;
    try {
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      const result = askBook(q);
      el('#state').textContent = {hit:'原文节选 · 点击出处阅读全文',miss:'依据不足',skip:'提示'}[result.state];
      let excerpt = result.answer;
      if (result.state==='hit' && excerpt.length>170 && !/[。？！.!?]$/.test(excerpt)) {
        const end=excerpt.lastIndexOf('。');
        excerpt=(end>=70 ? excerpt.slice(0,end+1) : excerpt)+'…';
      }
      el('#answer').textContent = excerpt;
      for (const src of result.sources) {
        const a = node('a','');
        a.className='source';
        a.href='#'+src.route;
        a.append(node('small',src.label),node('b',src.title));
        a.onclick = ev => {ev.preventDefault();readSource(src)};
        el('#refs').append(a);
      }
      el('.trace').replaceChildren(...result.trace.map(t=>node('li',t)));
      el('details').hidden = false;
    } catch (err) {
      el('#state').textContent = '暂时无法查询';
      el('#answer').textContent = '手册索引读取失败，请刷新后重试。也可以用顶部的“搜索手册”查找原词。';
      console.error(err);
    } finally {
      el('#send').disabled = input.disabled = el('#reset').hidden = false;
    }
  };
  input.onkeydown = e => {
    if(e.key==='Enter' && !e.shiftKey && !e.isComposing){e.preventDefault();el('form').requestSubmit()}
  };
  root.querySelectorAll('.example').forEach(btn=>btn.onclick=()=>{
    input.value=btn.textContent;
    el('form').requestSubmit();
  });
});
</script>
</body></html>
