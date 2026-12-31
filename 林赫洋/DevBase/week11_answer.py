"""把第 11 周参考答案补入原有资料表。保持旧地址和题目编号。"""
import json,re
from read import week

def answer_bundle(assets):
    folder=week/'作业答案'
    prefix='作业答案/'
    ids={name[len(prefix):]:i for i,(name,_) in enumerate(assets) if name.startswith(prefix)}
    assert len(ids)==15
    for f in sorted(folder.rglob('*'),key=lambda p:p.as_posix()):
        if not f.is_file() or f.suffix.lower() not in ('.md','.json','.txt','.py'):continue
        name=f.relative_to(folder).as_posix()
        if name in ids:continue
        if f.suffix=='.txt' and name!='requirements.txt':continue
        # 限于随答案提交的样例，排除在用户电脑上运行后产生的状态和临时文件。
        if name!='requirements.txt' and not name.startswith(('sample_output/','skills/daily_ai_digest/references/','examples/','skills/daily_ai_digest/data/')):continue
        body=f.read_text('utf-8-sig')
        if name=='skills/daily_ai_digest/data/seen_items.json':
            assert not json.loads(body)['items'],'正式状态文件有用户记录，不应随样例发布'
        body=re.sub(r'(?i)(?<![a-z])sk-[\w-]{12,}', '[已隐藏]',body)
        body=re.sub(r'D:\\+badou\\+课后作业\\+week11_ai_digest_skill\\+', './',body,flags=re.I)
        if f.suffix=='.json':json.loads(body)
        ids[name]=len(assets)
        assets.append([prefix+name,body])
    assert len(ids)==61,len(ids)
    def pick(directory,pattern):
        names=[k for k in ids if k.startswith(directory+'/') and re.fullmatch(pattern,k[len(directory)+1:])]
        assert len(names)==1,(directory,pattern,names)
        return ids[names[0]]
    def at(i):return json.loads(assets[i][1])
    def group(path):
        return dict(raw=pick(path,r'raw_[^/]+\.json'),pool=None if path==live else pick(path,r'candidates_[^/]+\.json'),
                    digest=pick(path,r'digest_[^/]+\.md'),state=pick(path,r'state/seen_items\.json'))
    live='sample_output/real_live_digest'
    compare='sample_output/compare_tool_vs_rule'
    real=group(live)
    real['first']=ids[min(k for k in ids if k.startswith(live+'/candidates_') and k.endswith('.json'))]
    real['trace']=pick(live,r'traj_.+\.json')
    trajectory=at(real['trace'])
    run=trajectory['steps']
    # 用实际传给审计脚本的候选快照，分页时会留下两个同批次文件。
    target=run[-2]['args']['args']
    name=target[target.index('--candidates')+1].replace('\\','/').split('/')[-1]
    real['pool']=ids[live+'/'+name]
    pool=at(real['pool'])
    assert at(real['first'])['items']==pool['items']
    stats=pool['meta']['stats']
    assert [stats[k] for k in ('input_raw_total','after_merge_unique','in_pool')]==[239,228,40]
    raw=at(real['raw'])['items']
    assert len(raw)==239 and [x['source'] for x in (raw[37],raw[141])]==['arxiv','hf']
    assert raw[37]['url']==raw[141]['url'] and '2612.39625' in raw[37]['url']
    assert pool['items'][0]['canonical_key']=='arxiv:2612.39625' and pool['items'][7]['canonical_key']=='arxiv:2612.39379'
    assert real['first']!=real['pool']
    seen=at(real['state'])['items']
    assert 'arxiv:2612.39625' in seen and 'arxiv:2612.39379' not in seen
    assert len(seen)==17 and all(v['url'] in assets[real['digest']][1] for v in seen.values())
    assert len(run)==11 and len(trajectory['tool_calls_detail'])==10 and run[7]['error']=='invalid_json'
    assert all('returncode=0' in t['output_preview'] for t in run[-2:])
    report=at(ids[compare+'/compare_live.json'])
    cases=[]
    for row in report['live_tool_vs_rule']:
        groupname=row['id']+'_'+row['mode']
        files=group(compare+'/compare_live_runs/'+groupname)
        meta=at(files['pool'])['meta']
        record={k:row[k] for k in ('id','mode','question','how_loaded','did_audit','n_tool_calls','n_rounds','elapsed_s')}
        record.update(files=files,hours=meta['hours'],start=len(at(files['raw'])['items']),
                      pool=len(at(files['pool'])['items']),marked=len(at(files['state'])['items']))
        cases.append(record)
    assert [r['hours'] for r in cases if r['id']=='L3']==[48,36]
    assert len(cases)==8 and all(x['did_audit'] for x in cases)
    checks=report['trigger_ablation']['configs']
    # 只提取样例问题的字面量。不执行作业脚本。
    tests=re.findall(r'\("([PN]\d+)", "([^"]+)", (True|False),',assets[ids['compare_loading.py']][1])
    assert len(tests)==20
    for cfg in checks:
        terms=cfg['triggers'].split(',')
        def matches(q):
            if cfg['id']=='C3':return any(t.lower() in re.sub(r'\s+','',q).lower() for t in terms)
            return any(t in q for t in terms)
        assert [n for n,q,y in tests if y=='True' and not matches(q)]==cfg['fn_ids']
        assert [n for n,q,y in tests if y=='False' and matches(q)]==cfg['fp_ids']
    return dict(ids=ids,real=real,cases=cases,checks=checks,tests=tests)

