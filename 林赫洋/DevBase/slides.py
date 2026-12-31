"""Reuse the 430 existing course pages. No new weeks are discovered here."""
from pathlib import Path
import base64, hashlib, os, re, zipfile, xml.etree.ElementTree as ET
from read import root

def linekey(s):
    return re.sub(r'\s+', '', s)

def tab_ranges(page, paras):
    # Only insert a table where its complete text matches the searchable lines.
    keys=[linekey(x) for x in paras]
    out=[]
    def place(grid):
        if len(grid)<2 or len(grid[0])<2 or any(len(row)!=len(grid[0]) for row in grid):return
        flat=[linekey(cell) for row in grid for cell in row if linekey(cell)]
        if not flat:return
        for start,text in enumerate(keys):
            if text!=flat[0]:continue
            if keys[start:start+len(flat)]!=flat:continue
            if any(a<=start<b or start<=a<start+len(flat) for a,b,_ in out):return
            out.append([start,start+len(flat),grid])
            return
    for table in page.findall('.//{*}tbl'):
        place([[''.join(cell.itertext()).strip() for cell in row.findall('{*}tc')] for row in table.findall('{*}tr')])
    # Some slides were built from lines of aligned text boxes, not table objects.
    groups=[]
    for sp in page.findall('.//{*}sp'):
        pos=sp.find('.//{*}off')
        value=''.join(sp.itertext()).strip()
        if not value or pos is None:continue
        x,y=int(pos.get('x')),int(pos.get('y'))
        if not groups or abs(y-groups[-1][0])>26000:groups.append((y,[]))
        groups[-1][1].append((x,value))
    pos=0
    while pos<len(groups):
        y,first=groups[pos]
        k=pos+1
        if len(first)>=2 and all(first[j][0]<first[j+1][0] for j in range(len(first)-1)):
            while k<len(groups):
                new_y,new=groups[k]
                if len(new)!=len(first) or not 30000<new_y-groups[k-1][0]<850000:break
                if any(abs(a[0]-b[0])>370000 for a,b in zip(first,new)):break
                k+=1
            if k-pos>=3:
                place([[v for x,v in group] for _,group in groups[pos:k]])
        pos=k
    return sorted(out)

def course_previews(db,assets):
    cache=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'DevBase'/'course-previews'
    tables={}
    images=[]
    original=None
    for n in range(4,14):
        if n==13:
            f=next((root/'week11').glob('week11*/week11*.pptx'))
            pages=[x[1].splitlines() for x in assets if x[0].startswith('课件 · P.')]
        else:
            f=root/next(x for x in db[n]['base'] if x.endswith('.pptx')).removeprefix('林赫洋/')
            pages=[x[0] for x in db[n]['pages']]
        prefix=f'a{n}'
        folder=cache/prefix
        digest=hashlib.sha256(f.read_bytes()).hexdigest()
        rev=folder/'revision.txt'
        cached=rev.is_file() and rev.read_text().strip().lower()==digest
        with zipfile.ZipFile(f) as z:
            for i,lines in enumerate(pages,1):
                key=f'{prefix}-{i}'
                xml=ET.fromstring(z.read(f'ppt/slides/slide{i}.xml'))
                if ranges:=tab_ranges(xml,lines):tables[key]=ranges
                path=folder/f'{i}.png'
                tag=f'<script type="text/plain" id="ppt-{key}" data-version="{digest}">'
                if cached and path.exists():
                    raw=path.read_bytes()
                    assert raw[:8]==b'\x89PNG\r\n\x1a\n' and len(raw)>1000,key
                    encoded=base64.b64encode(raw).decode('ascii')
                else:
                    # Keep offline re-builds working if the machine no longer has PowerPoint.
                    if original is None:
                        source=root/'DevBase'/'DevBase.html'
                        original=source.read_text('utf8') if source.is_file() else ''
                    start=original.find(tag)
                    if start<0:continue
                    start+=len(tag)
                    encoded=original[start:original.index('</script>',start)]
                    assert re.fullmatch('[A-Za-z0-9+/=]+',encoded)
                images.append(tag+encoded+'</script>')
    if len(images)!=430:print('课件预览部分缺失，请在 Windows 本机运行 DevBase/slide-previews.ps1 重新生成。')
    print('课件预览',len(images),'匹配表格',sum(map(len,tables.values())))
    return tables,'\n'.join(images)

