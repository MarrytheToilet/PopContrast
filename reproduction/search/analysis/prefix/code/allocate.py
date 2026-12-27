"""Redistribute the 40 non-root decoder rows while holding the final cut at 20."""
from pathlib import Path
import sys
import numpy as np
from replay import load, prep, complete_list, beam, tally, save, NAMES, D, CACHE
from prefix_select import structure, argsort_width

ALLOCATIONS=(10,15,20,25,30)

def allocations(name,path):
    a,y,h,t,m,refs,weights=load(name)
    tr=structure(a)
    p=tr[0][1][tr[1][2][tr[1][3]]]
    inputs=prep(a)
    with np.load(path/'cache'/(name+'.npz')) as bank:
        one,two=[bank[k][1512:] for k in ['one','two']]
    z=refs['G'].astype('d')
    g=-weights['G']*(z-z.mean())/z.std(ddof=1)
    adjust={'Raw':np.zeros_like(g),'G':g}
    full={ref:complete_list(m,v,h) for ref,v in adjust.items()}
    out=[]
    for d in ALLOCATIONS:
        first=argsort_width(one,d)
        sel=np.zeros_like(one,dtype=bool)
        sel[np.arange(len(one))[:,None],first]=True
        second=[]
        for lo in range(0,len(one),128):
            sl=slice(lo,lo+128)
            valid=sel[sl][:,p]
            assert np.min(valid.sum(1))>=40-d
            scores=np.where(valid,two[sl],-np.inf)
            second.append(argsort_width(scores,40-d))
        second=np.concatenate(second)
        if d==20:
            old=np.load(CACHE/(name+'_test.npz'))
            for k,v in enumerate((first,second),1):
                assert np.array_equal(old[f'G_raw_{k}'],v)
        for ref,mode in [('Raw','rerank'),('G','rerank'),('G','terminal')]:
            top,paths=beam(inputs,second,m,h,adjust[ref],mode=='terminal')
            r,_=tally(name,ref,weights.get(ref,0.),mode,inputs,full[ref],first,second,paths,top,y,t,top)
            r.pop('gains')
            r.pop('losses')
            out.append(dict(first=d,second=40-d,**r))
            print(name,d,ref,mode,r['overlap'],r['tail'],flush=True)
    return out

if __name__=='__main__':
    save(D/'allocations.csv',[q for n in NAMES[:3] for q in allocations(n,Path(sys.argv[1]))])
