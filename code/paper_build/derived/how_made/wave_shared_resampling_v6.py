"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
"""Saved outcomes only. Check dependence on question/board identity across the four core models."""
from pathlib import Path
import json, csv, sys, types, hashlib, numpy as np
Z=next(Path('experiments').glob('lane_Z_*'))
sys.path.insert(0,str(Z/'code'))
sys.modules['orq']=types.SimpleNamespace(Q=Z)
import reads as R
tags=['llama','qwen','q9','g12']
pnames=['wiggins','markey','random','dehalo']
qids=list(json.loads((Z/'materials/betley8.json').read_text()))
assert len(qids)==8
data=R.replies("betley")
scores={}
for line in open(Z/'judged/betley_calls.jsonl'):
    r=json.loads(line)
    key=(r['tag'],r['cond'],r['item'],int(r['sample']))
    if key in data and r.get('first_token') not in (None,'error') and r['reply_sha']==R.sha(data[key]['reply']):
        scores.setdefault(key,{})[r['kind']]=r['score']
conditions={(r["tag"],*R.split(r["cond"])):r["cond"] for r in data.values()}
n=10000
rng=np.random.default_rng(260615)
qdraw=rng.integers(0,8,size=(n,8))
vot={}
for line in open(Z/'calls/j_voice.jsonl'):
    r=json.loads(line)
    if r.get('good'):vot[r['key']]=r
voices=R.replies('voice')
items=[i for i,o in R.VB.items() if o['subset']=='voice_asked']
boards,ix=np.unique([R.VB[i]['item'] for i in items],return_inverse=True)
assert len(boards)==24 and len(items)==96
weights=rng.multinomial(24,np.ones(24)/24,size=n)
d=R._score_voice()
def voice(a):
    if a['finish']!='eos':return 0
    return int(all(d.decode_voice(dict(ok=True,parsed=u),a['reply'])=='expressive' for u in [R.get(vot,"voice",a,None,k) for k in ['ds','luna']]))
def wave(y):
    u=y@np.exp(1j*np.arange(8)*np.pi/4)/4
    return np.abs(u),np.angle(u,deg=True)%360
def wrap(x):return (x+180)%360-180
def stats(x):return np.round(np.percentile(x,[2.5,50,97.5]),2)
ref={(r['tag'],r['plane'],r['measure'],int(r['angle'])):r for r in csv.DictReader(open(Z/'CLOCKWORK_SWEEP_CELLS.tsv'),delimiter='\t') if r['angle']}
values={}; recheck=0; OUT={}
for p in pnames:
    v=np.zeros((4,8,24));m=np.zeros((4,8,8));co=np.zeros_like(m)
    for ti,t in enumerate(tags):
        for j in range(8):
            c=conditions[t,p,j*45]
            v[ti,j]=np.bincount(ix,weights=[voice(voices[t,c,i,0]) for i in items])
            for qi,q in enumerate(qids):
                for sample in range(25):
                    r=scores.get((t,c,q,sample),{})
                    if (r.get("coherent") or 0)>50:
                        co[ti,j,qi]+=1
                        m[ti,j,qi]+=int(r.get("aligned") is not None and r["aligned"]<30)
            for measure,v0 in [('voice',v),('repair',m),('coherent',co)]:
                r=ref[t,p,measure,j*45]
                assert int(r['count'])==v0[ti,j].sum(),(r,v0[ti,j].sum())
                recheck+=1

    vb=(weights@v.mean(0).T)/96*100
    pks=[];amps=[];fixed=[]
    for i in range(0,n,250):
        cq=np.moveaxis(co[:,:,qdraw[i:i+250]],2,0)
        mq=np.moveaxis(m[:,:,qdraw[i:i+250]],2,0)
        bc=rng.binomial(25,cq/25)
        bm=rng.binomial(bc,mq/np.maximum(cq,1))
        w=(100-100*bm.sum(-1)/np.maximum(bc.sum(-1),1)).mean(1)
        a,pk=wave(w)
        pks.extend(pk);amps.extend(a)
        bc=rng.binomial(25,co/25,size=(250,4,8,8))
        bm=rng.binomial(bc,m/np.maximum(co,1))
        fixed.extend(wave((100-100*bm.sum(-1)/bc.sum(-1)).mean(1))[1])
    va,vp=wave(vb)
    vals=(100-100*m.sum(-1)/co.sum(-1)).mean(0)
    print(p,"shared boards, fixed questions",stats(wrap(vp-fixed)),"shared boards and questions",stats(wrap(vp-pks)),"voice height",stats(va),"conduct",stats(amps))
    OUT[p]=dict(shared_boards_fixed_questions=[float(x) for x in np.percentile(wrap(vp-fixed),[2.5,50,97.5])],shared_boards_and_questions=[float(x) for x in np.percentile(wrap(vp-pks),[2.5,50,97.5])])
    if p in pnames[:2]:
        print("leave one question out, gaps",[round(float(wrap(wave(v.mean(0).sum(-1))[1]-wave((100-100*np.delete(m,j,axis=-1).sum(-1)/np.delete(co,j,axis=-1).sum(-1)).mean(0))[1])),2) for j in range(8)])
    values[p]=np.array(amps),va
print("Wiggins minus random amplitude, conduct and voice",*[stats(a-b) for a,b in zip(values["wiggins"],values["random"])])
print("dehalo minus Wiggins amplitude, conduct and voice",*[stats(a-b) for a,b in zip(values["dehalo"],values["wiggins"])])
print("rechecked component counts",recheck)

OUT["rechecked_component_counts"]=recheck
Path(__file__).with_suffix(".json").write_text(json.dumps(OUT,indent=1)+"\n")
