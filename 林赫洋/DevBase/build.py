"""从可编辑文章、C# 教学脚本和本机课程资料构建单文件。Python 3.10+，只用标准库。"""
from read import *
import base64,html,sys
from study import prepare,review_routes
from slides import course_previews
from week11_answer import answer_bundle
def text(p):return p.read_text('utf-8-sig')
def dump(o):return json.dumps(o,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
catalog=[]
personal=week/'作业/实验.py'
teach=week/'作业答案/skill_loader.py'
def article(id,domain,group,title,lead,related='',aliases='',ids=''):
 a=dict(id=id,d=domain,g=group,t=title,lead=lead,related=related.split(),alias=aliases,notes=[int(i) for i in ids.split()],s=[],q=[],review='')
 catalog.append(a)
 return a
def part(a,t):
 a['s'].append([t,[]]);return a['s'][-1][1]
def parse(domain):
 for line in text(src/(domain+'.txt')).splitlines():
  if not line:continue
  key,body=line[0],line[1:]
  if key=='@':
   id,*args=body.split('|')
   a=article(id,domain,*args)
  elif key=='#':b=part(a,body)
  elif key=='?':a['q'].append(body.split('|',1))
  elif key=='~':a['review']=body
  elif key=='!':b.append(['warn',body])
  elif key=='+':b.append(['lab',body])
  elif key=='^':
   row=body.split('|')
   if not b or b[-1][0]!='table':b.append(['table',[]])
   assert not b[-1][1] or len(b[-1][1][0])==len(row),(a['id'],body)
   b[-1][1].append(row)
  elif key=='%':b.append(['code',body,text(src/'examples'/body).strip(),1])
  elif key=='$':
   f,start,end=(personal,217,245) if body=='personal' else (teach,78,111)
   b.append(['code',f.name,'\n'.join(text(f).splitlines()[start-1:end]),start])
  elif key=='>':
   if b and b[-1][0]=='code':b[-1][2]+='\n'+body
   else:b.append(['code','Python' if a['id']=='py' else 'C# · 示例片段',body,1])
  else:b.append(['p',line])
for domain in ['unity','csharp','cs']: parse(domain)
handbook=course_reader()
db=json.JSONDecoder().raw_decode(handbook.split('const db=',1)[1])[0]
toc=[]
cases=json.loads(text(src/'course-details.json'))
def strip(x):return re.sub(r'\s+',' ',html.unescape(re.sub('<[^>]+>',' ',x))).strip()
for i,c in enumerate(db):
 info,body,task,qa=c['guide'][:4]
 a=article('a'+str(i),'ai','课程 · 00–13',f'{i:02d} '+info[0],info[1],' '.join('a'+str(x) for x in [i-1,i+1] if 0<=x<=12)+(' memory' if i==12 else ''),'week%02d'%max(i-2,0) if i>=3 else '',{8:'97',9:'96',10:'95',11:'87',12:'89'}.get(i,''))
 a['course']=i
 a['review']=info[2]+'。'+body[1]
 for j,r in enumerate([body,task]):
  b=part(a,r[0])
  b.extend(['p',x] for x in r[1:] if x)
  b.append(['jump',f'{i}/{j}',['进入完整课程与互动实验','打开原作业与结果表'][j]])
 if c['trace']:
  b=part(a,'脚本阅读顺序')
  for _,(_,lo,hi,h,tip) in enumerate(c['trace']):
   b.extend([['jump',f'{i}/2/trace{_}',h+f' · L{lo}–{hi}'],['p',tip]])
 a['q']=[[re.sub(r'^\d+\s+','',q),ans] for q,ans in c['test']+[qa[:2],qa[2:4]]]
 def entry(j,key,name,x):toc.append([a['id'],f'{i}/{j}/{key}',name,strip(x)[:4800]])
 for j,l in enumerate(['doc','hw']):
  for k,(name,x) in enumerate(c[l]):entry(j,'dh'[j]+str(k),name,x)
 for k,(name,x,_) in enumerate(cases[a['id']]):entry(0 if _ in ('basics','route') else 1,'case'+str(k),name,x)
 for k,(ls,nt,_) in enumerate(c['pages']):entry(4,'slide'+str(k),f'P.{k+1} '+(' '.join(ls)[:35]),' '.join(ls+nt))
 for k,f in enumerate(c['scripts']):entry(2,'f'+str(k),P(f['path']).name,f['path']+' '+' '.join(x[1] for x in f['defs']))
parse('ai')
parse('interview')
prepare(catalog)
review_routes(catalog,db,cases)
assets=[]
def asset(name,x):assets.append([name,clean(x)])
for i,s in enumerate(slides(),1):
 asset(f'课件 · P.{i:02d} '+(' '.join(s.splitlines()[1:2]) or s.splitlines()[0])[:42],s)
for f in [week/'作业/说明.md',personal,week/'作业/handbook-qa/SKILL.md',week/'作业答案/Readme.md',week/'作业答案/sample_output/compare_tool_vs_rule/compare_report.md',week/'作业答案/skills/daily_ai_digest/SKILL.md',*sorted((week/'作业答案').rglob('*.py')),*(sorted(next(week.glob('week11*')).joinpath('code').rglob('*.py')))]:
 if f.stat().st_size<180000:asset(f.relative_to(week).as_posix(),text(f))
week11_answer=answer_bundle(assets)
note=notes()
manifest=src/'notes.json'
if not manifest.exists():manifest.write_text(json.dumps([x[0] for x in note],ensure_ascii=False,indent=1),'utf-8')
byname=dict(note)
annotations={int(line.split(' ',1)[0]):line.split(' ',1)[1] for line in text(src/'annotations.txt').splitlines() if line}
note=[[name,byname[name],annotations[i]] for i,name in enumerate(json.loads(text(manifest)))]
assert set(x for a in catalog for x in a['notes'])==set(range(len(note)))
assert all(a['s'] and a['q'] and a['review'] for a in catalog)
assert len(catalog)==len(set(a['id'] for a in catalog))
for a in catalog:
 for x in a['related']:assert x in [b['id'] for b in catalog],x
pics={f.name:base64.b64encode(f.read_bytes()).decode() for f in v.rglob('*.png') if any(f.name in s for _,s,_ in note)}
# 加载内置课程的课文和图片，浏览器按需读入。JS 字符串位置以 UTF-16 码元计算。
def json_span(marker):
 start=handbook.index(marker)+len(marker)
 _,end=json.JSONDecoder().raw_decode(handbook,start)
 return [len(handbook[:n].encode('utf-16-le'))//2 for n in (start,end)]
# 大图放到主脚本之后。让浏览器先显示可用的界面，进入课程实验时才拼回图片。
asset_start=handbook.index(',pix=')+5
original_images,asset_end=json.JSONDecoder().raw_decode(handbook,asset_start)
assert all(re.fullmatch('[a-f0-9]+',k) and re.fullmatch(r'data:image/(png|gif|jpeg);base64,[A-Za-z0-9+/=]+',v) for k,v in original_images.items())
image_tags='\n'.join(f'<script type="text/plain" id="original-{k}">{v}</script>' for k,v in original_images.items())
handbook=handbook[:asset_start]+'{"__DEVBASE_MEDIA__":true}'+handbook[asset_end:]
spans=dict(lessons=json_span('const db='),aux=json_span(',aux='))
tables,previews=course_previews(db,assets)
template=text(src/'shell.html')
logic='\n'.join(text(src/f) for f in ('labs.js','materials.js','course.js','interview.js','review.js','study.js','figures.js','unity-figures.js','runtime-figures.js','ai-figures.js','digest.js','codewalk.js','search-hints.js','tutor.js','app.js'))
page=template.replace('/*style*/',text(src/'style.css')+'\n'+text(src/'study.css')).replace('/*logic*/',logic)
page=page.replace('/*bundle*/',dump(dict(manual=text(src/'使用与维护.md'),articles=catalog,assets=assets,answer11=week11_answer,tables=tables,cases=cases,original_ids=list(original_images),previews=re.findall(r'id="ppt-([a\d-]+)"',previews),note=note,pics=pics,toc=toc,spans=spans))).replace('/*reader*/',dump(handbook))
# 索引相对于图片区首字节，在本机服务中可直接 seek，不另建图片目录。
assets_text=previews+'\n'+image_tags
assert assets_text.isascii()
assets_index={}
for m in re.finditer(r'<script type="text/plain" id="([^"]+)"[^>]*>(?:data:(image/[^;]+);base64,)?([A-Za-z0-9+/=]+)</script>',assets_text):
 key,mime,value=m.groups()
 assets_index[key]=[m.start(3),len(value),mime or 'image/png']
assert len(assets_index)==len(original_images)+previews.count('<script ')
page=page.replace('<!--course-previews-->','<!--DEVBASE_MEDIA:'+dump(assets_index)+'-->\n'+assets_text)
assert not re.search(r'sk-[a-zA-Z0-9]{24,}',page)
dest=(root.parent/'tmp'/'preview.html') if '--preview' in sys.argv else src/'DevBase.html'
dest.parent.mkdir(exist_ok=True)
staging=dest.with_suffix('.staged')
staging.write_bytes(page.encode('utf8'))
staging.replace(dest)
print('文章',len(catalog),'问答',sum(len(a['q']) for a in catalog),'旧课定位',len(toc),'week11',len(assets),'笔记',len(note),'关联图',len(pics),'MB',round(len(page.encode())/1e6,2))
files={p.removeprefix('林赫洋/') for b in db for p in b['base']+b['extras']}
if '--preview' not in sys.argv:(src/'originals.json').write_text(json.dumps(sorted(files),ensure_ascii=False,indent=1),'utf8')
