"""教学扩展。原文章和自测保持原来的下标，新增题只追加。"""
from read import src
import json, re

def rows(file):
    for n,line in enumerate((src/file).read_text('utf-8-sig').splitlines(),1):
        if line.strip() and not line.startswith('//'):
            yield n,line.split('|')

def prepare(catalog):
    articles={a['id']:a for a in catalog}
    used=set()
    for num,fields in rows('recall.txt'):
        assert len(fields)==6,(num,len(fields))
        key,question,checks,variant,answer,ix=fields
        a=articles[key]
        assert key not in used and 0<=int(ix)<len(a['s']),key
        used.add(key)
        assert len(checks.split('~'))==3 and all(fields),key
        a['recall']=dict(prompt=question,checks=checks.split('~'),variant=variant,answer=answer,section=int(ix))
        if a['d']!='interview':
            # 旧版第 13 课的变式题固定为 memory-2，避免复习进度错位。
            a['q'].insert(2 if key=='memory' else len(a['q']),[variant,answer])
    assert set(articles)==used,(set(articles)-used)
    for a in catalog:
        assert all(len(pair)==2 and all(pair) for pair in a['q']),a['id']
    customize(articles)
    course_language(articles)

def customize(articles):
    # (文章, 小节, 原块前的位置, 图名)，按学习顺序放到相关说明旁。
    for key,section,pos,kind in [
        ('profiler',0,1,'prof'), ('batch',0,1,'batch'), ('ui',2,1,'canvas'),
        ('render',1,1,'layers'), ('camera',0,1,'camera'), ('panel',2,0,'virtual'),
        ('dict',1,1,'buckets'), ('queue',0,1,'echo'), ('delegateLab',1,1,'closure'),
        ('async',1,0,'async'), ('protocol',0,0,'protocol'), ('algo',0,0,'algo'),
        ('a2',1,1,'matrix'), ('a4',0,1,'gradient'), ('a4',1,1,'entropy'),
        ('a5',0,2,'mask'), ('a6',1,0,'causal'), ('a7',0,1,'labels'),
        ('a9',0,1,'boundary'), ('a10',0,1,'rank'), ('a11',1,1,'traceFlow'),
        ('a12',1,1,'evidence'), ('model',1,1,'conv'),
        ('gc',0,3,'lifetime'), ('net',1,1,'packet'), ('echo',1,1,'echo')
    ]:
        articles[key]['s'][section][1].insert(pos,['lab',kind])


def review_routes(catalog,lessons,cases):
    articles={a['id']:a for a in catalog}
    for _,(line,) in rows('review-map.txt'):
        aid,*refs=line.split()
        a=articles[aid]
        if a['d']!='interview':refs.insert(2 if aid=='memory' else len(refs),str(a['recall']['section']))
        assert len(refs)==len(a['q']),(aid,len(refs),len(a['q']))
        a['routes']=[]
        for ref in refs:
            key,slot=ref.split('.') if '.' in ref else (aid,ref)
            article=articles[key]
            if slot.isdigit():
                assert 0<=int(slot)<len(article['s']),(key,slot)
            else:
                (k,n),=re.findall(r'([a-z]+)(\d+)',slot)
                c=lessons[article['course']]
                items=dict(case=cases[key],h=c['hw'],d=c['doc'],slide=c['pages'],f=c['scripts'])
                assert 0<=int(n)<len(items[k]),(key,slot)
            a['routes'].append(key+'/0/'+slot)
    assert all('routes' in a for a in catalog)


def course_language(articles):
    # 用一条可迁移的结论结束本课，不再重复导语。
    takeaways=[
        '从入口找调用，把实参代进函数。看见打印结果以后，再核对返回值和被改动的共享数据。',
        '先说明输入、预期输出与判错标准，再选规则或模型。用同词不同义的反例，检查系统是否真的读懂了任务。',
        '先划分数据再拟合，用验证集选阈值。评价分类器要同时看漏掉的目标、错拦的正常样本，以及各自的代价。',
        '装好了包不等于项目可以运行。按解释器路径、依赖位置、数据路径、最小运算四步缩小问题范围。',
        '前向算预测，损失衡量差距，反传算梯度，优化器更新权重。比较两次训练时只改一个因素，评估用同一批数据。',
        '先把字符映射到词表，再查向量、编码、汇聚、分类。补齐位不能参与最大值竞争，未知字符仍然是有效输入。',
        '训练时如果能读到将要预测的字，漂亮的 PPL 也会误导。固定前缀、改末字，检验前面各位置的输出是否被改变。',
        '因果掩码管能读什么，损失掩码管哪些目标计分。验证时按题目分组隔离训练数据，还要检查实际生成的回答。',
        '细分类错了，投递仍可能正确。用同一批标题做成对比较，同时数业务漏送和误送，才能解释换模型的价值。',
        '抽取成功需要角色、类型和边界按约定同时匹配。先把片段放回原句，再分别报告字段级和整条记录的效果。',
        '第一阶段决定候选里有没有正解，第二阶段决定排到哪里。选阈值时把误合并和漏合并分开算。',
        '模型提出动作，程序验证并执行，工具回传观察。检验一次任务时同时看分类结果、调用参数和停止原因。',
        '答对了数字，还得检查引用是否支持题设的事件、年份与口径。一次多读几条摘要不能证明系统能规划多跳检索。'
    ]
    fix={
        '下面每行都能展开对应脚本，读到能解释返回值和失败情况即可。':'打开「八组练习」，在下拉框切换题组。展开题目可对照脚本，重点是返回值和失败情况。',
        '下方实验用普通梯度下降':'图中用普通梯度下降',
        '下面详解中另一轮的错误方向不同。':'「作业详解」中另一轮的错误方向不同。',
        '下面 500 条业务重算源于作业详解':'「作业详解」中 500 条业务重算的结果',
        '下面按这个独立任务做一次完整复盘。':'对照「作业详解」复盘这个独立任务。再看「个人作业」里的事件抽取，两者的计分单位不同。',
        '资料页可以放大核查。':'可从「20 道年报题」核对 R1 的目标口径和标注页。',
        '学习顺序建议先跟着下面的第 9 题复核引用，再读多跳样例。':'先看「第 9 题」中引用为什么不足，再打开「多跳题与对照组」。',
        '下方原资料可查逐页文字、两个项目脚本与报告':'点开课首的「全部资料」可以查课件、两个项目的脚本与报告'
    }
    for i,tip in enumerate(takeaways):
        a=articles['a'+str(i)]
        a['review']=tip
    for a in articles.values():
        if a['d']!='ai':continue
        for t,blocks in a['s']:
            for v in blocks:
                if v[0]=='p':
                    for old,new in fix.items():v[1]=v[1].replace(old,new)

