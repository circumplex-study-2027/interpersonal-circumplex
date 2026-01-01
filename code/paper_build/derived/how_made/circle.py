"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
from pathlib import Path
import json,csv,itertools,numpy as np
Y=next(Path('experiments').glob('lane_Y_*'))
I=json.loads((Y/'gpu_job/stimuli_ring3.json').read_text())['inventories']
A=json.loads(next(Y.glob("RING3*json")).read_text())
K=A["part3_1_canonical_circumplex_structure"]
ips='ipsatized_elevation_neutralized'
def norm(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def center(x):
    return x-x.mean(0)
def design(n):
    return np.array([np.ones(len(n)),n,n.astype(float)**2]).T
def remove(x,t):
    return x-t@np.linalg.lstsq(t,x,rcond=None)[0]
def centroid(x,k):
    return np.stack([x[k==i].mean(0) for i in range(8)])
def unit8(a):
    return np.stack([np.cos(a*np.pi/4),np.sin(a*np.pi/4)],axis=-1)
def err(p,k):
    return abs((np.angle(p[...,0]+1j*p[...,1],deg=True)-45*k+180)%360-180)
ii,jj=np.triu_indices(8,1)
d=np.minimum(jj-ii,8+ii-jj)

lab=np.array([(0,)+q for q in itertools.permutations(range(1,8)) if q[0]<q[-1]])
def exact(O):
    V=(O@O.T)[lab[:,ii],lab[:,jj]]
    a,b=np.where(d[:,None]<d)
    score=np.sign(V[:,a]-V[:,b]).sum(1)
    return score[0]/len(a),np.mean(score>=score[0])
def holdout(raw,k,nuis=None,local=True):
    angles=[]
    for i in range(8):
        tr=k!=i
        if local:
            B=np.ones((len(k),1)) if nuis is None else nuis
            V=norm(raw-B@np.linalg.lstsq(B[tr],raw[tr],rcond=None)[0])
        else:
            V=norm(center(raw if nuis is None else remove(raw,nuis)))
        X=center(V[tr])
        y=unit8(k[tr])
        G=X@X.T
        w=X.T@np.linalg.solve(G+np.eye(len(G))*np.diag(G).mean(),center(y))
        p=(V[~tr].mean(0)-V[tr].mean(0))@w+y.mean(0)
        angles.append(err(p,i))
    return np.median(angles),angles[6]
def transfer(source,k,target,l):
    O=norm(centroid(norm(center(source)),k))
    a,b=unit8(np.arange(8)).T@O
    a=norm(a); b=norm(b-(b@a)*a)
    return np.median(err(centroid(target@np.stack([a,b],axis=1),l),np.arange(8)))
res=[];xt=[];lf=[]
for name,record in K.items():
    z=np.load(next((Y/'activations').glob('*/'+name+'_contrasts.npz')))
    ix=list(z['keep_depths']).index(z['primary_depth']);base=name.endswith('_base')
    for tpl in ['plain_bare','chat_quest','chat_sys_pcp','plain_sys_pcp']:
        X=z[tpl][:,ix,:].astype(float)
        lengths=z['cq_ntok'] if tpl=='chat_quest' else z['pb_ntok'] if tpl=='plain_bare' else None
        choice=tpl.startswith('plain')==base
        v=[]
        for sc in ['Wiggins_IASR_64','Markey_IPIP_IPC_32','Locke_CSIV_64']:
            ids=[t['sid'] for t in I[sc]]
            k=np.array([round(t['theoretical_angle_deg']/45)%8 for t in I[sc]])
            x=X[ids];B=design(lengths[ids]) if lengths is not None else None
            V=norm(center(remove(x,B) if B is not None else x))
            O=norm(centroid(V,k))
            ci,p=exact(O)
            s=record[tpl][sc][ips]
            assert abs(s['octant_randall_ci']-ci)<.000051 and abs(s['octant_randall_exact_p']-p)<.000001
            old,hi=holdout(x,k,B,False)
            assert abs(s['leave_entire_octant_out']['centroid_median_abs_err_deg']-old)<.011
            new,hi2=holdout(x,k,B,True)
            res.append([name,tpl,sc,choice,ci,p,old,new,hi,hi2])
            v.append((V,k))
        if tpl.endswith('pcp'):
            for idx,key in [(1,"IPIPIPC32_phrases"),(2,"CSIV64_values")]:
                e=transfer(*v[0],*v[idx])
                ref=A['part3_2_campbell_fiske_mtmm_transfer'][name][tpl]['IASR64_words->'+key][ips]['sector_centroid_median_abs_err_deg']
                assert abs(e-ref)<.006
                xt.append([name,tpl,key,choice,e])
        if tpl=='chat_quest':
            pairs=I['Wood_2021_LEFFI_100']
            ids=[p['sid_'+k] for k in ['standard','neutralized'] for p in pairs]
            desir=np.array([p[k+'_soc_des_centered'] for k in ['standard','neutralized'] for p in pairs])
            B=design(lengths[ids]);valid=remove(X[ids],B)
            vals=[[],[]]
            for j in range(50):
                train=np.arange(100)%50!=j
                Z=X[ids]-B@np.linalg.lstsq(B[train],X[ids][train],rcond=None)[0]
                for a,H in enumerate([valid,Z]):
                    axis=norm(center(desir[train])@H[train])
                    vals[a].append((H[j+50]-H[j])@axis)
            r,t=[np.corrcoef(val,desir[50:]-desir[:50])[0,1] for val in vals]
            assert abs(r-A['part3_3_wood2021_leffi_neutralization'][name][tpl]['pairwise_shift_r_loo_50pairs'])<.00006
            lf.append([name,r,t])
for f,cols,rows in [('circle','model template scale selected index p whole_pool_error fold_only_error HI_pool HI_fold',res),('transfer','model template target selected error',xt),('leffi','model pooled_token_control fold_token_control',lf)]:
    with Path(__file__).with_name(f+'.tsv').open('w') as fp:
        w=csv.writer(fp,delimiter='\t');w.writerow(cols.split());w.writerows(rows)
for t in ['plain_sys_pcp','chat_sys_pcp','plain_bare','chat_quest']:
    for b in (True,False):
        a=np.array([r[4:] for r in res if r[1]==t and r[0].endswith('_base')==b])
        print(t,b,'pass',sum(a[:,1]<.01),'/',len(a),'index med, max p',np.median(a[:,0]),a[:,1].max(),'median errors',np.median(a[:,2:4],axis=0))
a=np.array([r[4:] for r in res if r[3] and r[1].endswith('pcp') and r[2]=='Wiggins_IASR_64'])
print('held out submissive ranges',a[:,4:].min(0),a[:,4:].max(0))
print('LEFFI medians',np.median([r[1:] for r in lf],axis=0))
print('IPC and CSIV medians and range',[np.percentile([r[4] for r in xt if r[3] and r[2].startswith(k)],[0,50,100]) for k in ['IPIP','CSIV']])
