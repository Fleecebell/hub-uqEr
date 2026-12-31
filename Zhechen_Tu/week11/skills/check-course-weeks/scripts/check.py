"""Read main tree and actual PR files, not free-form PR titles."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess

REPO = 'nlp-bpQPh/hub-uqEr'
USER = 'tuzhechen2005'
FOLDER = 'Zhechen_Tu'


def gh(*args):
    return json.loads(subprocess.check_output(['gh', *args], text=True, timeout=45))


def fetch():
    main = gh('api', f'repos/{REPO}/contents/{FOLDER}?ref=main')
    prs = gh('pr', 'list', '-R', REPO, '--author', USER, '--state', 'all',
             '--base', 'main', '--limit', '200', '--json', 'number,state,files,changedFiles')
    if len(prs) >= 200:
        raise RuntimeError('PR 列表可能不完整')
    records = []
    for pr in prs:
        if len(pr['files']) != pr['changedFiles']:
            raise RuntimeError('PR 文件列表不完整')
        weeks = set()
        for file in pr['files']:
            m = re.match(r'^Zhechen_Tu/week(\d{2})/', file['path'])
            if m:
                weeks.add(int(m[1]))
        records.append(dict(number=pr['number'], state=pr['state'], weeks=sorted(weeks)))
    return dict(utc=datetime.now(timezone.utc).isoformat(), repo=REPO, author=USER,
                main=[x['name'] for x in main if x['type']=='dir'], prs=records)


def check(data, through):
    if data['repo'] != REPO or data['author'] != USER or not 1 <= through <= 99:
        raise ValueError('快照或周数与课程不匹配')
    rows = []
    for n in range(1, through+1):
        week = f'week{n:02}'
        related = [p for p in data['prs'] if n in p['weeks']]
        if week in data['main']:
            status = '主分支已有'
        elif any(p['state']=='OPEN' for p in related):
            status = '待审批'
        elif related:
            status = '需复查'
        else:
            status = '未找到'
        rows.append(dict(week=week, status=status, prs=[p['number'] for p in related]))
    return rows


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--through', type=int, required=True)
    p.add_argument('--snapshot', type=Path)
    p.add_argument('--save', type=Path)
    a=p.parse_args()
    data=json.loads(a.snapshot.read_text()) if a.snapshot else fetch()
    rows=check(data,a.through)
    if a.save:
        a.save.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(dict(utc=data['utc'],rows=rows),ensure_ascii=False))
