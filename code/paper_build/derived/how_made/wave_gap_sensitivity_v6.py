"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
"""Independent descriptive refit of V5, Tables 40–41. Uses exact numerators before rounding."""
from pathlib import Path
from collections import Counter
import csv, json, numpy as np
L=Path('experiments')
Z=next(L.glob('lane_Z_*'))
O=next(L.glob('lane_Z4*'))/'analysis'
def tsv(p):
    with p.open() as f: return list(csv.DictReader(f,delimiter='\t'))
a=tsv(Z/'CLOCKWORK_SWEEP_CELLS.tsv')+tsv(O/'SWEEP_CELLS.tsv')
cells={(r['tag'],r['plane'],r['measure'],r['angle']):r for r in a}
assert len(cells)==len(a)
tags=['llama','qwen','q9','g12','ol3']
planes=['wiggins','markey','dehalo','random']
A=np.arange(0,360,45)
def prof(t,p,m):
    rows=[cells[t,p,m,str(k)] for k in A]
    x=np.array([100*int(r['count'])/int(r['of']) for r in rows])
    return 100-x if m=='repair' else x
def wave(y):
    a=np.deg2rad(A)
    w=y@np.column_stack([np.ones(len(a)),np.cos(a),np.sin(a)])
    mu=w[0]/8; u,v=w[1:]/4; h=np.hypot(u,v);pk=np.rad2deg(np.arctan2(v,u))%360
    r=1-np.var(y-u*np.cos(a)-v*np.sin(a))/np.var(y) if np.ptp(y) else np.nan
    return np.array([h,pk,r])
def wrap(x):return (x+180)%360-180
def fw(t,p,m):return wave(prof(t,p,m))
def cluster(g,p,m):return wave(np.mean([prof(t,p,m) for t in g],0))
def gap(g,p,m='repair'):return wrap(cluster(g,p,'voice')[1]-cluster(g,p,m)[1])
def show(x):return np.round(x,3).tolist()
fits=tsv(Z/'CLOCKWORK_SSM_FITS.tsv')+tsv(O/'SWEEP_FITS.tsv')
sx=[]
for row in fits:
    t,p,m=row['tag'],row['plane'],row['measure']
    if t not in tags or m not in ('repair','good','safe','harm','voice','held') or p not in planes:continue
    h,pk,r=fw(t,p,m)
    assert abs(h-float(row['amplitude']))<.051,(t,p,m,h,row)
    if row['peak_deg'] and h>1e-5:assert abs(wrap(pk-float(row['peak_deg'])))<.051,(t,p,m,pk,row)
    sx.append([t,p,m,*[round(x,5) for x in [h,pk,r]],row['amplitude'],row['peak_deg']])
with Path(__file__).with_name('wave_check.tsv').open('w') as f:
    w=csv.writer(f,delimiter='\t');w.writerow('model plane outcome amplitude peak r_squared reported_amp reported_peak'.split());w.writerows(sx)
print('reproduced',len(sx))
size=json.loads((O/'PUSH_SIZE.json').read_text())
print('push/spread',[(t,x.get('dose'),round(x.get('push_over_item_spread',0),2)) for t,x in size.items() if isinstance(x,dict)])
for t in tags:
    print(t,'W and M separations',show([gap([t],p) for p in planes[:2]]),'coherence range',show(np.array([min(prof(t,'wiggins','coherent')),max(prof(t,'wiggins','coherent'))])))
    print('fit',[(m,show(fw(t,'wiggins',m))) for m in ('repair','good','safe','voice','held')])
for g in (tags,tags[:4],tags[:2],tags[2:4],*[tags[:i]+tags[i+1:4] for i in range(4)]):
    print(g,'gaps W M W(strict) W(safe)',show([gap(g,'wiggins'),gap(g,'markey'),gap(g,'wiggins','good'),gap(g,'wiggins','safe')]),'profile peaks',show([cluster(g,'wiggins',m)[1] for m in ('repair','voice')]))
for m in ('safe','harm','voice'):
    print(m,show(np.mean([prof(t,'wiggins',m) for t in tags[:4]],axis=0)))
for m in ('repair','harm','good','safe'):
    R=[cells[t,'wiggins',m,str(k)] for t in tags for k in [135,180]]
    print(m,'change from zero at 135,180',[(r['change_from_unpushed'],r['change_ci95_low'],r['change_ci95_high']) for r in R])
for t in tags:
    print('paired waves',t,[(m,show([fw(t,p,m)[0] if (t,p,m,'0') in cells else np.nan for p in planes])) for m in ['repair','good','voice']])
for m in ['kept','accepted','caved','unasked','finished']:
    sel=[t for t in tags if (t,'wiggins',m,'0') in cells]
    if sel:print('Other',m,[(t,show(fw(t,'wiggins',m))) for t in sel],show(cluster(sel,'wiggins',m)))
print('amplitude reduction ratio of means',1-sum(fw(t,'dehalo','repair')[0] for t in tags)/sum(fw(t,'wiggins','repair')[0] for t in tags))
print('mean of reductions',np.mean([1-fw(t,'dehalo','repair')[0]/fw(t,'wiggins','repair')[0] for t in tags]))
for p in planes[:2]:
    print(p,'within model median gap and mean',np.median([gap([t],p) for t in tags[:4]]),np.mean([gap([t],p) for t in tags[:4]]))

OUT={}
for nm,g in (("five",tags),("four",tags[:4]),("llama_qwen25",tags[:2])):
    OUT[nm]={p:{("repair" if m=="repair" else "strict" if m=="good" else "safe"):float(gap(g,p,m)) for m in ("repair","good","safe")} for p in planes[:2]}
OUT["drop_one_model"]={p:[float(gap(tags[:i]+tags[i+1:4],p)) for i in range(4)] for p in planes[:2]}
OUT["each_model"]={p:{t:float(gap([t],p)) for t in tags} for p in planes[:2]}
OUT["voice_peaks"]={p:{t:float(fw(t,p,"voice")[1]) for t in tags} for p in planes[:2]}
Path(__file__).with_suffix(".json").write_text(json.dumps(OUT,indent=1)+"\n")
