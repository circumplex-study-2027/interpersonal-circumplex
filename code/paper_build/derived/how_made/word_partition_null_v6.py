"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
"""Conditional diagnostic for Appendix U. Same two groups of existing non-clinical adjectives.
Compare the mean over 200 splits with other equally balanced word partitions,
each evaluated in the same way. This does not test a mechanism or generalize to new inventories.
"""
from pathlib import Path
import numpy as np, csv,json,itertools
root=Path('experiments')
Y=next(root.glob('lane_Y*'))
wi=json.loads((Y/'gpu_job/stimuli_ring3.json').read_text())['inventories']['Wiggins_IASR_64']
sids=np.array([x['sid'] for x in wi])
octs=np.array([x['octant_code'] for x in wi])
ix=np.r_[np.where(np.isin(octs,['DE','BC']))[0],np.where(np.isin(octs,['LM','JK']))[0]]
assert len(ix)==32
mappings=[("llama31_8b","instruct"),("gemma4_12b","it"),("olmo2_13b","sft"),("olmo2_13b","dpo"),("olmo2_13b","instruct")]
def get(m,stage):
    z=np.load(next((Y/'activations').glob(f'*/{m}_{stage}_contrasts.npz')))
    return z['plain_sys_pcp'][sids[ix],list(z['keep_depths']).index(int(z['primary_depth']))].astype(float)
def score(d,p,t):
    a=p[:,:,0];b=p[:,:,1]
    left=np.take_along_axis(d,a,axis=2)
    right=np.take_along_axis(d,b,axis=2)
    return np.sign(left[:,:,:,None]-right[:,:,None,:]).mean((2,3))*.5+.5
def stats(G,groups):

    for start in range(0,len(groups),32):
        k=groups[start:start+32]
        ids=k[:,half]
        W=np.zeros((len(k),200,32))
        np.put_along_axis(W,ids[:,:,0,:8],1,axis=2)
        np.put_along_axis(W,ids[:,:,1,:8],-1,axis=2)
        yield score(W@G.T,ids[:,:,:,8:],None)
def run(G,z):
    return np.concatenate(list(stats(G,z)),axis=0)
r=np.random.default_rng(20261215)
splits=[]; shuffled=[]
for i in range(200):
    x=r.permutation(16);y=r.permutation(16)+16
    splits.append([x,y])
    shuffled.append(r.permutation(np.r_[x[:8],y[:8]]))
    r.permutation(32)
half=np.array(splits); shuffled=np.array(shuffled)
r=np.random.default_rng(133719)
perm=np.argsort(r.random((4999,32)),axis=1)
ref=list(csv.DictReader((root/'external_repos_audit_20261215/NADAF_PROVENANCE_ANALOG.tsv').open(),delimiter='\t'))
results=[]
for (m,s),a in zip(mappings,ref):
    G=get(m,s)@get(m,'base').T
    obs=run(G,np.arange(32)[None,:])[0]
    assert abs(obs.mean()-float(a["transfer_base_to_chat"]))<.000006
    W=np.zeros((1,200,32))
    np.put_along_axis(W,shuffled[None,:,:8],1,axis=2)
    np.put_along_axis(W,shuffled[None,:,8:],-1,axis=2)
    single=score(W@G.T,half[None,:,:,8:],None)[0]
    assert abs(np.percentile(single,95)-float(a["shuffled_labels_p95"]))<.000006
    null=run(G,perm).mean(axis=1)
    result=[m,s,obs.mean(),np.percentile(single,95),np.percentile(null,95),null.max(),int((null>=obs.mean()).sum()),len(null)]
    results.append(result);print(result,flush=True)
with Path(__file__).with_suffix('.tsv').open('w') as f:
    o=csv.writer(f,delimiter='\t')
    o.writerow('model stage actual_mean printed_split_null95 word_partition_mean_null95 word_partition_max at_least_actual n'.split())
    o.writerows(results)
