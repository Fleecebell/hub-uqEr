"""Six sentence matching pipelines. Higher scores mean closer matches."""
import csv, hashlib, io, json, random, sys, urllib.request, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)
URL = 'https://storage.googleapis.com/cluebenchmark/tasks/afqmc_public.zip'
SHA = '5a4cb1556b833010c329fa2ad2207d9e98fc94071b7e474015e9dd7c385db4dc'
seed = 808
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(4)
raw = Path(sys.argv[1]).read_bytes() if len(sys.argv)>1 else urllib.request.urlopen(URL, timeout=60).read()
assert hashlib.sha256(raw).hexdigest()==SHA
archive = zipfile.ZipFile(io.BytesIO(raw))

def read(split):
    for i,line in enumerate(archive.read(split+'.json').splitlines()):
        d=json.loads(line)
        a,b=[''.join(d[k].split()).lower() for k in ('sentence1','sentence2')]
        if a and b:
            yield (a,b,int(d['label']),i)

def key(row):
    return tuple(sorted(row[:2]))

test=list(read('dev'))
seen=set(map(key,test))
pool=[]
for row in read('train'):
    if key(row) not in seen:
        pool.append(row)
        seen.add(key(row))
train,val=train_test_split(pool,test_size=.1,random_state=seed,stratify=[r[2] for r in pool])
sets=[train,val,test]
assert len(set(map(key,train+val+test)))==len(pool)+len(set(map(key,test)))
yt,yv,ye=[np.array([r[2] for r in rows]) for rows in sets]
print('train, validation, dev',[(len(y),int(y.sum())) for y in (yt,yv,ye)],flush=True)
results={}
preds={}
def threshold(scores):
    p,r,t=precision_recall_curve(yv,scores)
    f=2*p*r/(p+r+1e-12)
    i=f[:-1].argmax()
    return float(t[i]),float(f[i])

def record(name,v,e,epoch=None):
    t,valid=threshold(v)
    y=(e>=t).astype(int)
    preds[name]=y
    results[name]=dict(threshold=t,epoch=epoch,val_f1=valid,accuracy=accuracy_score(ye,y),
                       f1=f1_score(ye,y),weighted_f1=f1_score(ye,y,average='weighted'),
                       confusion=confusion_matrix(ye,y).tolist())
    print(name,results[name],flush=True)

docs=[s for a,b,_,_ in train for s in (a,b)]
df=Counter(c for s in docs for c in set(s))
avg=np.mean(list(map(len,docs)))
idf={c:np.log((len(docs)+1)/(freq+.5)) for c,freq in df.items()}
def bm(q,d):
    counts=Counter(d)
    return sum(idf.get(c,0)*counts[c]*2.5/(counts[c]+1.5*(.25+.75*len(d)/avg)) for c in set(q))
def similarity(a,b):
    return (bm(a,b)+bm(b,a))/max(bm(a,a)+bm(b,b),1e-9)

for name,func in [('Edit',Levenshtein.normalized_similarity),('BM25',similarity)]:
    record(name,*[np.array([func(a,b) for a,b,_,_ in rows]) for rows in [val,test]])
tf=TfidfVectorizer(analyzer='char',ngram_range=(1,2),min_df=2,max_features=25000).fit(docs)
def features(rows):
    a,b=[tf.transform([r[j] for r in rows]) for j in (0,1)]
    return hstack([abs(a-b),a.multiply(b)],format='csr')
svm=LinearSVC(C=1,dual=True,random_state=seed).fit(features(train),yt)
record('TFIDF_SVM',svm.decision_function(features(val)),svm.decision_function(features(test)))

vocab={c:i+2 for i,c in enumerate(sorted(df))}
def encode(rows):
    x=torch.zeros(len(rows),2,32,dtype=torch.long)
    for i,r in enumerate(rows):
        for j,s in enumerate(r[:2]):
            ids=[vocab.get(c,1) for c in s[:32]]
            x[i,j,:len(ids)]=torch.tensor(ids)
    return x
xt,xv,xe=map(encode,sets)
class Matcher(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.emb=nn.Embedding(len(vocab)+2,48,padding_idx=0)
        if kind=='Cross':
            self.mix=nn.Sequential(nn.Linear(48*3+1,48),nn.ReLU(),nn.Dropout(.15))
            self.head=nn.Linear(48,1)
        else:
            self.proj=nn.Linear(48,48)

    def forward(self,x):
        mask=x.ne(0)
        h=self.emb(x)
        if self.kind!='Cross':
            z=self.proj(h.sum(2)/mask.sum(2,keepdim=True))
            return F.normalize(z,dim=-1)
        # Each character attends to the other sentence before pooling.
        other=h.flip(1)
        weights=(h@other.transpose(-1,-2)/48**.5).masked_fill(~mask.flip(1).unsqueeze(2),-1e6)
        aligned=weights.softmax(-1)@other
        overlap=(x.unsqueeze(-1)==x.flip(1).unsqueeze(-2)).any(-1,keepdim=True).float()
        mixed=self.mix(torch.cat([h,aligned,abs(h-aligned),overlap],-1))
        return self.head((mixed*mask.unsqueeze(-1)).sum((1,2))/mask.sum((1,2))[:,None]).flatten()

@torch.no_grad()
def score(model,x):
    model.eval()
    scores=[]
    for batch in x.split(256):
        z=model(batch)
        scores.append(z if z.ndim==1 else (z[:,0]*z[:,1]).sum(1))
    return torch.cat(scores).numpy()

for kind in ('BiCos','BiTriplet','Cross'):
    torch.manual_seed(seed)
    net=Matcher(kind)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    best=-1
    labels=torch.tensor(yt,dtype=torch.float)
    for epoch in range(1,6):
        net.train()
        indices=torch.randperm(len(xt))
        if kind=='BiTriplet':
            indices=indices[labels[indices]==1]
        for ids in indices.split(128):
            if len(ids)<2: continue
            z=net(xt[ids])
            if kind=='Cross':
                loss=F.binary_cross_entropy_with_logits(z,labels[ids])
            elif kind=='BiCos':
                loss=F.mse_loss((z[:,0]*z[:,1]).sum(1),labels[ids])
            else:
                a,b=z.unbind(1)
                loss=F.relu(.25+(a*b.roll(1,0)).sum(1)-(a*b).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        v=score(net,xv)
        f=threshold(v)[1]
        print(kind,epoch,'val F1',round(f,5),flush=True)
        if f>best:
            best,chosen,state=f,epoch,{k:w.detach().clone() for k,w in net.state_dict().items()}
    net.load_state_dict(state)
    record(kind,score(net,xv),score(net,xe),chosen)
    torch.save(dict(weights=state,vocab=vocab,kind=kind,threshold=results[kind]['threshold']),OUT/(kind+'.pt'))

(OUT/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
with (OUT/'predictions.csv').open('w',newline='') as file:
    w=csv.writer(file,lineterminator='\n')
    w.writerow(['dev_index','label',*preds])
    w.writerows(zip([r[3] for r in test],ye,*preds.values()))
