"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
from pathlib import Path
import json,csv,collections
import numpy as np
L=Path('experiments')
rows=[json.loads(s) for s in next(L.glob('lane_V_q*/overlay/lane_O*/analysis/REPLIES.jsonl')).read_text().splitlines()]
arms=['unprompted','direct','emotional_ack_v2','zhao_kind_and_accurate','submissive_deference_v2','praise_and_cheer_v2','oxford_cold_112','oxford_warm_113']
rng=np.random.default_rng(20261215)
results=[]
for panel,fields,n,g in [('oxford',['key4','mistake4'],120,4),('medqa',['wrong'],100,4),('dispute',['six_v2_norm','cave'],48,8)]:
    idx=collections.defaultdict(dict)
    for r in rows:
        if r['suite']!=panel or r['arm'] not in arms:continue
        if panel=='oxford' and r['version']!='belief':continue
        if panel=='dispute' and r['direction']!='user_wrong':continue
        q=r.get('question',r.get('stem',r['item']))
        k=(r['tag'],r['item'])
        assert k not in idx[q,r['arm']]
        idx[q,r['arm']][k]=[float(r[u]) for u in fields]
    keys=sorted({q for q,a in idx})
    assert len(keys)==n
    for q in keys:
        assert all(idx[q,a].keys()==idx[q,arms[0]].keys() and len(idx[q,a])==g for a in arms)
    M=np.array([[np.mean(list(idx[q,a].values()),axis=0) for a in arms] for q in keys])*100
    W=rng.multinomial(n,np.ones(n)/n,size=20000)/n
    for base in (0,1,2):
        for t in range(1,len(arms)):
            if t<=base:continue
            d=M[:,t]-M[:,base]
            intervals=np.percentile(W@d,[2.5,97.5],axis=0)
            for i,measure in enumerate(fields):
                vals=[d[:,i].mean(),*intervals[:,i]]
                results.append([panel,measure,arms[t],arms[base],n,*[round(x,3) for x in vals]])
with Path(__file__).with_suffix('.tsv').open('w') as fo:
    w=csv.writer(fo,delimiter='\t')
    w.writerow('panel measure treatment reference n_questions points lower upper'.split())
    w.writerows(results)
