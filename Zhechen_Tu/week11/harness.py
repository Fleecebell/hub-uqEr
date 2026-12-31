"""Small skill runner with a local model and one registered read-only tool."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen
import yaml

ROOT = Path(__file__).resolve().parent
NAME = 'check-course-weeks'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('question')
    p.add_argument('--snapshot', type=Path)
    p.add_argument('--save', type=Path)
    p.add_argument('--port', type=int, default=11434)
    args = p.parse_args()
    folder = ROOT/'skills'/NAME
    content = (folder/'SKILL.md').read_text(encoding='utf8')
    _, header, instructions = content.split('---', 2)
    meta = yaml.safe_load(header)
    assert meta['name'] == NAME
    task = dict(skill=meta, rules=instructions.strip(), request=args.question)
    body = dict(model='qwen2.5:1.5b', stream=False, format='json',
                options=dict(temperature=0, num_predict=100),
                messages=[dict(role='system',content='根据技能说明判断用户是否要查漏。只输出 JSON。适用时输出 {"tool":"check","through":截止周整数}，不适用或周数不明时输出 {"tool":"skip"}。'),
                          dict(role='user',content=json.dumps(task,ensure_ascii=False))])
    req = Request(f'http://127.0.0.1:{args.port}/api/chat', json.dumps(body).encode(),
                  {'Content-Type':'application/json'})
    with urlopen(req,timeout=45) as resp:
        reply = json.load(resp)
    plan = json.loads(reply['message']['content'])
    log = dict(skill=meta['name'], sha256=hashlib.sha256(content.encode()).hexdigest(),
               model=reply['model'], question=args.question, plan=plan)
    n = plan.get('through')
    if plan.get('tool')!='check' or type(n) is not int or not 1<=n<=99:
        log['status']='skip'
    else:
        cmd=[sys.executable,str(folder/'scripts/check.py'),'--through',str(n)]
        if args.snapshot:
            cmd.extend(['--snapshot',str(args.snapshot)])
        if args.save:
            cmd.extend(['--save',str(args.save)])
        result=json.loads(subprocess.check_output(cmd,text=True,timeout=110))
        log.update(result,mode='snapshot' if args.snapshot else 'live')
        log['attention']=[r for r in result['rows'] if r['status']!='主分支已有']
    print(json.dumps(log,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
