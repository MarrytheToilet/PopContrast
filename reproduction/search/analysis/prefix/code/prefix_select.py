"""Terminal-aware prefix forecasts from training windows, never test targets.
All arrays use the lexicographic code order, except full arrays over catalog items.
"""
from pathlib import Path
import csv
import json
import numpy as np

BASE=Path(__file__).resolve().parent
BETA=(0.,.1,.25,.5,.75,1.,1.5,2.)


def structure(tokens):
    arrays=[]
    for depth in [1,2,3]:
        unique,index=np.unique(tokens[:,:depth],axis=0,return_inverse=True)
        index=index.ravel()
        sort=np.argsort(index,kind='stable')
        start=np.flatnonzero(np.r_[True,np.diff(index[sort])!=0])
        arrays.append((unique,index,sort,start))
    return arrays


def forecasts(tree,bank,ref,weight):
    """All prefixes have at least one descendant. Leaf adjustment is exact."""
    z=(ref.astype('d')-ref.mean(dtype='d'))/ref.std(dtype='d',ddof=1)
    tilt=-weight*z
    output={}
    current=bank['ref'].astype('d')
    for layer,(code,index,sort,start) in enumerate(tree[:2]):
        def mx(x):
            return np.maximum.reduceat(x[...,sort],start,axis=-1)
        def total(x):
            return np.add.reduceat(x[sort],start)
        prefix=bank[['one','two'][layer]][:len(current)].astype('d')
        base=prefix.mean(0)
        # Prefix normalization is the per-depth form of G with its original coefficient.
        # This prefix control and the prior-mass control are defined for G.
        scores={
          'raw':np.zeros(len(code)),
          'bound':mx(tilt),
          'mass':np.log(total(np.exp(ref.astype('d')+tilt))/total(np.exp(ref.astype('d')))),
          'direct':-weight*base/ref.std(dtype='d',ddof=1),
          'best_mean':mx(current.mean(0)+tilt)-base,
          'best_raw':mx(current).mean(0)-base,
          'forecast':mx(current+tilt).mean(0)-base,
        }
        for kind,a in scores.items():
            output.setdefault(kind,[]).append(a)
    return output


def argsort_width(v,k):
    # Stable order of equal scores, including the boundary.
    return np.argsort(-v,axis=1,kind='stable')[:,:k]


def surviving_prefixes(one,two,parent,bonus,width=20):
    """Match a finite beam with the score of each child evaluated only under surviving parents."""
    first=argsort_width(one+bonus[0],width)
    keep=np.zeros(one.shape,bool)
    keep[np.arange(len(one))[:,None],first]=True
    second=[]
    for lo in range(0,len(one),128):
        sl=slice(lo,lo+128)
        linked=keep[sl][:,parent]
        value=np.where(linked,two[sl]+bonus[1],-np.inf)
        assert np.min(linked.sum(1))>=width
        second.append(argsort_width(value,width))
    return first.astype(np.int16),np.concatenate(second).astype(np.int16)


def run(name,split='test'):
    src=BASE/'input'/name
    data=np.load(src/'inputs.npz')
    refs=np.load(src/'references.npz')
    tree=structure(data['item_tokens'])
    sel=tree[1][2][tree[1][3]]
    parent=tree[0][1][sel]
    bank=dict(np.load(BASE/'cache'/(name+'.npz')))
    sl=slice(1512,None) if split=='test' else slice(512,1512)
    one,two=bank['one'][sl],bank['two'][sl]
    assert len(one)==len(data[split])
    paths={}
    tables={}
    with (BASE/'input/validation.csv').open() as f:
        chosen={r['ref']:float(r['beta']) for r in csv.DictReader(f)
                if r['chosen']=='1' and r['name']==name}
    for ref in ('G','A','Empty'):
        for kind,vals in forecasts(tree,bank,refs[ref],chosen[ref]).items():
            if ref!='G' and kind not in ('forecast','bound','best_mean'):continue
            label=ref+'_'+kind
            first,second=surviving_prefixes(one,two,parent,vals)
            paths[label+'_1']=first
            paths[label+'_2']=second
            for j,val in enumerate(vals,1):
                tables[label+'_'+str(j)]=val
    p=BASE/'selected'
    p.mkdir(exist_ok=True)
    np.savez_compressed(p/(name+'_'+split+'.npz'),**paths)
    np.savez_compressed(p/(name+'_offsets.npz'),**tables)
    print(name,split,chosen,flush=True)


if __name__=='__main__':
    import sys
    for n in sys.argv[1:] or json.loads((BASE/'input/provenance.json').read_text()):
        run(n)
