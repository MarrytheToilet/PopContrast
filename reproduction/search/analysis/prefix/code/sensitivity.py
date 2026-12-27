"""Post hoc check of whether using freshly computed geometric references matters."""
import sys
from pathlib import Path
import numpy as np
from replay import load,prep,beam,complete_list,tally,NAMES,D,CACHE,save
from prefix_select import structure,forecasts,surviving_prefixes

def evaluate(name,stage):
    a,y,h,t,m,refs,weights=load(name)
    q=prep(a)
    tr=structure(a)
    parent=tr[0][1][tr[1][2][tr[1][3]]]
    bank=dict(np.load(stage/'cache'/(name+'.npz')))
    g=bank['ref'].mean(0,dtype='d')
    b=weights['G']
    tilt=-b*(g-g.mean())/g.std(ddof=1)
    full=complete_list(m,tilt,h)
    old=np.load(CACHE/(name+'_test.npz'))
    raw=old['G_raw_1'],old['G_raw_2']
    f=forecasts(tr,bank,g,b)['forecast']
    pred=surviving_prefixes(bank['one'][1512:],bank['two'][1512:],parent,f)
    out=[]
    for method in ('rerank','terminal','forecast'):
        one,two=pred if method=='forecast' else raw
        top,paths=beam(q,two,m,h,tilt,method!='rerank')
        if method=='rerank':orig=top
        r,_=tally(name,'G',b,method,q,full,one,two,paths,top,y,t,orig)
        print(name,method,r['tail'],r['head'],r['overlap'],flush=True)
        out.append(r)
    return out
if __name__=='__main__':
    save(D/'sensitivity.csv',[q for n in NAMES[:3] for q in evaluate(n,Path(sys.argv[1]))])
