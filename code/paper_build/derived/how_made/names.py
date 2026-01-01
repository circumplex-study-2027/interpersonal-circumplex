"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
from pathlib import Path
import json,csv,numpy as np
home=Path(__file__).resolve().parent
local=home.parent/'rooms_20261213/axis/beyond/measures'
pv=Path('')
banks=pv/'human_norms_20261208'
rec=json.loads((home/'replay/paper/deep_appendix_restoration_v3/derived/ARCHIVE53.json').read_text())
def dictionary(pattern):
    with next(banks.glob(pattern)).open() as f:
        return {r['term'].lower():float(r.get('trust (T)',1)) for r in csv.DictReader(f,delimiter='\t')}
w=dictionary("nrc_warmth/x/*/NRC-WCST-*.txt");v=dictionary("nrc_vad/x2/*/NRC-VAD-*.txt")
def look(n,table):
    n=n.lower()
    return next((j for j in [n,n.replace('_',' '),n.replace('_','-'),n.replace('_','')] if j in table),None)
records=[]
for r in rec:
    dr=local/r['alias']
    data=np.load(dr/'mid.npz')
    receipt=json.loads((dr/'receipt.json').read_text())
    axis=np.load(pv/'rooms_20261213/axis/beyond'/receipt['stage']/r['alias']/'shard0/common.npz')['axis'][receipt['capture'].index(receipt['monitor'])].astype(float)
    axis/=np.linalg.norm(axis)
    t={i:look(n,w) for i,n in enumerate(data['trait_names']) if look(n,w) and look(n,v)}
    roles={i:look(n,w) for i,n in enumerate(data['role_names']) if look(n,w)}
    match=set(t.values())&set(roles.values())
    if not records:print("fit, roles, shared",len(t),len(roles),sorted(map(str,match)))
    row=[r['alias'],r['mode'],len(t),len(roles),len(match)]
    for remove in [False,True]:
        sel=[i for i in roles if not remove or roles[i] not in match]
        y=np.array([w[t[i]] for i in t])
        a=(y-y.mean())@data['traits'][list(t)].astype(float)
        vals=[w[roles[i]] for i in sel]
        R=data['roles'][sel].astype(float)
        row.extend([np.corrcoef(vals,R@u)[0,1] for u in (a,a-(axis@a)*axis)])
    records.append(row)
print("max discrepancy",max(abs(t[i]-r[j]) for t,r in zip(records,rec) for i,j in [(5,'role'),(6,'role_perp')]))
print("positive",np.sum(np.array([t[5:] for t in records])>0,axis=0))
for gp in ['end','base','chat']:
    print(gp,np.median([t[5:] for t,r in zip(records,rec) if t[1]==gp or (gp=='base' and r['stage']=='Base')],axis=0))
with (home/'names.tsv').open('w') as f:
    o=csv.writer(f,delimiter='\t')
    o.writerow('version mode fit n_roles shared r r_perp r_unshared r_unshared_perp'.split())
    o.writerows(records)
