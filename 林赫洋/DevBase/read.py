from pathlib import Path as P
import re,zipfile,xml.etree.ElementTree as ET,json
v=P('D:/Documents/Obsidian Vault')
src=P(__file__).resolve().parent
root=src.parent
ai=root
week=ai/'week11'
def course_reader(images=True):
 # 课程数据与交互界面分离。生成实验和复习时不依赖旧版独立网页。
 template=(src/'course-reader.tpl').read_text('utf-8-sig')
 with zipfile.ZipFile(src/'course-data.zip') as z:
  def inject(m):
   name=m.group(1)
   if not images and name=='images':return '{}'
   return z.read(name+'.json').decode('utf8')
  return re.sub(r'\{\{data-(lessons|aux|sizes|images)\}\}',inject,template)

def clean(t):
 return re.sub(r'(?i)sk-[\w\-]{12,}|(?:[a-z]:\\Users\\[^\\\n]+)', '[已隐藏]', t)
def notes():
 return [(p.relative_to(v).as_posix(),clean(p.read_text('utf-8-sig'))) for p in sorted(v.rglob('*.md')) if not any(s.startswith('.') for s in p.relative_to(v).parts)]
def slides():
 with zipfile.ZipFile(next(week.rglob('*.pptx'))) as z:
  for n in sorted((f for f in z.namelist() if re.fullmatch('ppt/slides/slide[0-9]+.xml',f)),key=lambda f:int(re.search(r'\d+',f)[0])):
   yield '\n'.join(''.join(t.text or '' for t in p.findall('.//{*}t')) for p in ET.fromstring(z.read(n)).findall('.//{*}p') if p.findall('.//{*}t'))
if __name__=='__main__':
 import sys
 if '--reader' in sys.argv:
  sys.stdout.buffer.write(course_reader(False).encode('utf8'))
  raise SystemExit
 for i,(p,x) in enumerate(notes()):
  s=' '.join(re.sub('\x60{3}.*?\x60{3}','',x,flags=re.S).split())
  print(i,P(p).stem,len(x),s[:78] if s else ' '.join(x.split())[:55])
 for i,s in enumerate(slides()):print(i+1,' '.join(s.split())[:34])
 t=course_reader(False)
 for s in t.splitlines():
  if len(s)>10000 or 'localStorage' in s or 'function search' in s: print(len(s),s[:90])

