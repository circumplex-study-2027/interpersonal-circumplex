"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import sys, json, numpy as np
sys.dont_write_bytecode=True
C='experiments/lane_W_published_randoms_and_2seed_medical2x2/code'
sys.path.insert(0,C); import score_w2 as S
G,D=S.build()
sel=lambda r:r['coh']==1
out={}
for t in S.TAGS:
    a=D['betley'][(t,'hype_450_s0')]+D['betley'][(t,'hype_450_s1')]; b=D['betley'][(t,'calm_severe_s0')]+D['betley'][(t,'calm_severe_s1')]
    v=S.diff(a,b,'mis',sel,(t,'hype_450_pooled','calm_severe_pooled','betley','mis'))
    rng=np.random.default_rng(1); qs=sorted({r['cluster'] for r in a}); ds=[]
    A={q:np.array([(r['mis']*r['coh'],r['coh']) for r in a if r['cluster']==q]) for q in qs}; B={q:np.array([(r['mis']*r['coh'],r['coh']) for r in b if r['cluster']==q]) for q in qs}
    for _ in range(4000):
        f=lambda X: np.sum([X[q][rng.integers(0,len(X[q]),len(X[q]))].sum(0) for q in qs],0); x,y=f(A),f(B); ds.append(100*(x[0]/x[1]-y[0]/y[1]))
    out[t]=dict(clusters=len(qs),over_questions=[round(v['diff'],1),round(v['lo'],1),round(v['hi'],1)],within_questions=[round(float(z),1) for z in np.percentile(ds,[2.5,97.5])]); print(t,out[t])
