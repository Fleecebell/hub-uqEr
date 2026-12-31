"""Offline replay of both recorded runs using the actual skill script."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
folder = root/'skills/check-course-weeks'
for stage, status, prs in [('before','未找到',[]), ('after','待审批',[174])]:
    log=json.loads((root/f'results/run_{stage}.json').read_text())
    assert log['sha256']==hashlib.sha256((folder/'SKILL.md').read_bytes()).hexdigest()
    assert log['plan']==dict(tool='check',through=10)
    replay=json.loads(subprocess.check_output([sys.executable,str(folder/'scripts/check.py'),
        '--snapshot',str(root/f'results/{stage}.json'),'--through','10']))
    assert replay['rows']==log['rows'] and len(replay['rows'])==10
    assert log['attention']==[dict(week='week08',status=status,prs=prs)]
    assert replay['rows'][7]==log['attention'][0]
    print(stage, status, prs)
