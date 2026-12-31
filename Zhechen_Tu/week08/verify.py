import csv, json
from pathlib import Path

out=Path(__file__).parent/'results'
rows=list(csv.DictReader((out/'predictions.csv').open()))
metrics=json.loads((out/'metrics.json').read_text())
assert len(rows)==4316 and len(metrics)==6
assert [int(r['dev_index']) for r in rows]==list(range(len(rows)))
for method,m in metrics.items():
    cm=[[0,0],[0,0]]
    for r in rows:
        cm[int(r['label'])][int(r[method])]+=1
    assert cm==m['confusion']
    (tn,fp),(fn,tp)=cm
    assert abs(m['f1']-2*tp/(2*tp+fp+fn))<1e-9
    assert abs(m['accuracy']-(tn+tp)/len(rows))<1e-9
    print(method,round(m['accuracy'],4),round(m['f1'],4),round(m['weighted_f1'],4))
