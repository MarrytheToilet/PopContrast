"""Evaluate held-out search policies using the archived full SID scores as a shared scoring function."""
import csv,sys
from pathlib import Path
import numpy as np
from prefix_select import structure

BASE=Path.cwd()
B=BASE/'results/benchmark'
F=B/'sigir_followup'
LOCK=F/'audit_locked_20261227'
CACHE=F/'prefix_20261227'
D=Path(__file__).resolve().parent.parent
OLD=D.parent/'locked'
NAMES=['beauty','sports','toys','beauty_11','beauty_12']
def read(f):
    with f.open() as inp:return list(csv.DictReader(inp))
def save(f,rows):
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def load(name,part='test'):
    src=LOCK/'private_inputs'/name
    ds=name.split('_')[0]
    d=np.load(B/'data'/(ds+'.npz'))
    ix=np.load(src/'indices.npz')[part]
    y=d[part+'_target'][ix]
    h=d[part+'_history'][ix]
    a=d['item_tokens']
    tail=~d['head_mask'].astype(bool)[y]
    m=np.load((LOCK if '_' in name else F)/(name+'_'+part+'_ex.npy'),mmap_mode='r')
    refs=np.load(src/'references.npz')
    weights={r['ref']:float(r['beta']) for r in read(OLD/'validation.csv')
             if r['chosen']=='1' and r['name']==name}
    # Teacher-forced identical codes in different batches may differ by ~1e-5.
    # Use one raw score per code. Preserve archived item references.
    code,idx,order,start=structure(a)[-1]
    tied=order[start][idx]
    dup=np.flatnonzero(tied!=np.arange(len(a)))
    if len(dup):
        assert np.max(np.abs(m[:,dup]-m[:,tied[dup]]))<1e-4
        m=np.array(m)
        m[:,dup]=m[:,tied[dup]]
    assert np.array_equal(refs["G"],refs["G"][tied])
    return a,y,h,tail,m,refs,weights

def complete_list(m,tilt,h):
    out=np.empty((len(h),10),dtype='i')
    for lo in range(0,len(h),128):
        sl=slice(lo,lo+128)
        mat=m[sl]+tilt
        u,pos=np.nonzero(h[sl]>=0)
        mat[u,h[sl][u,pos]]=-np.inf
        cut=np.partition(mat,-10)[:,-10]
        # Include boundary ties, then resolve by ID.
        for j,v in enumerate(mat):
            ids=np.flatnonzero(v>=cut[j])
            out[lo+j]=ids[np.argsort(-v[ids],kind='stable')[:10]]
    return out

def groups(parent):
    order=np.argsort(parent,kind='stable')
    count=np.bincount(parent)
    ptr=count.cumsum()-count
    return order,ptr,count

def extend(prefix,group):
    """Ragged expansion. Inputs are contiguous ordinal IDs for unique SID paths."""
    order,ptr,count=group
    n=count[prefix]
    off=n.cumsum(1)-n
    out=np.full((len(prefix),n.sum(1).max()),-1,dtype='i')
    for k in range(n.max()):
        i,j=np.nonzero(n>k)
        out[i,off[i,j]+k]=order[ptr[prefix[i,j]]+k]
    return out

def prep(a):
    tr=structure(a)
    p1,p2,p3=[v[1] for v in tr]
    representative=tr[-1][2][tr[-1][3]]
    path_per_pre=groups(p2[representative])
    item_per_path=groups(p3)
    return p1,p2,p3,representative,path_per_pre,item_per_path

def beam(inputs,second,m,h,tilt,terminal,width=20):
    p1,p2,p3,representative,down,item=inputs
    choices=extend(second,down)
    owner=np.arange(len(m))[:,None]
    reps=representative[choices]
    vals=m[owner,reps].astype('d')
    if terminal: vals+=tilt[reps]
    vals[choices<0]=-np.inf
    # Tie order by lexicographic complete SID, then broadcast to every item with that SID.
    best=np.lexsort((choices,-vals),axis=1)[:,:width]
    paths=choices[owner,best]
    if (paths<0).any():
        item=(*item[:2],np.r_[item[2],0])
        paths[paths<0]=len(item[2])-1
    ids=extend(paths,item)
    val=m[owner,ids]+tilt[ids]
    val[ids<0]=-np.inf
    allids=owner*len(tilt)
    excluded=(h+allids)[h>=0]
    val[np.isin(ids+allids,excluded,kind='sort')]=-np.inf
    take=np.lexsort((ids,-val),axis=1)[:,:10]
    top=np.where(np.isfinite(val[owner,take]),ids[owner,take],-1)
    return top,paths

def hit(top,y):
    return (top==y[:,None]).any(1)
def tally(name,ref,beta,method,inputs,catalog,first,second,paths,top,y,tail,base):
    pos=(top==y[:,None])
    good=pos.any(1)
    target=hit(catalog,y)
    raw=hit(base,y)
    p1,p2,p3=inputs[:3]
    def stage(ids):
        a=(p1[ids][:,:,None]==first[:,None,:]).any(2)
        b=(p2[ids][:,:,None]==second[:,None,:]).any(2)
        c=(p3[ids][:,:,None]==paths[:,None,:]).any(2)
        assert np.all(a|~b) and np.all(b|~c)
        return [~a,a&~b,b&~c,c]
    e=stage(catalog)
    agree=(catalog[:,:,None]==top[:,None,:]).any(2)
    assert np.array_equal(e[-1],agree)
    first_loss=[int(x.sum()) for x in e]
    req=stage(y[:,None])
    assert np.array_equal(req[-1][:,0]&target,target&good)
    losses=[int((x[:,0]&target&tail).sum()) for x in req[:3]]
    row=dict(name=name,ref=ref,beta=beta,method=method,n=len(y),n_tail=int(tail.sum()),
       full_tail=int((target&tail).sum()),full_only=int((target&~good&tail).sum()),
       beam_only=int((good&~target&tail).sum()),tail=int((good&tail).sum()),
       head=int((good&~tail).sum()),total=int(good.sum()),
       gains=int((good&~raw&tail).sum()),losses=int((~good&raw&tail).sum()),
       missing1=losses[0],missing2=losses[1],missing3=losses[2],
       overlap=first_loss[3],pruned1=first_loss[0],pruned2=first_loss[1],pruned3=first_loss[2],
       identical=int(agree.all(1).sum()),dcg=float((pos@np.reciprocal(np.log2(np.arange(2,12)))).sum()))
    assert row['full_only']==sum(losses)
    return row,good

def replay(name):
    a,y,h,tail,m,refs,weights=load(name)
    inputs=prep(a)
    saved=dict(np.load(CACHE/(name+'_test.npz')))
    records=[]
    predictions={}
    for ref in ['Raw','G','Empty','A']:
        beta=weights.get(ref,0.)
        z=refs['G' if ref=='Raw' else ref].astype('d')
        tilt=-beta*(z-z.mean())/z.std(ddof=1)
        full=complete_list(m,tilt,h)
        kinds=['rerank'] if ref=='Raw' else ['rerank','terminal','forecast','best_mean','bound']
        if ref=='G':kinds+=['mass','direct','best_raw']
        for kind in kinds:
            key='G_raw' if kind in ('rerank','terminal') else ref+'_'+kind
            first,second=[saved[key+'_'+j] for j in ('1','2')]
            top,paths=beam(inputs,second,m,h,tilt,kind!='rerank')
            if kind=='rerank': base=top
            row,good=tally(name,ref,beta,kind,inputs,full,first,second,paths,top,y,tail,base)
            if kind=='rerank':
                old=next(r for r in read(OLD/'locked.csv') if r['name']==name and r['ref']==ref
                         and r['A']=='full' and r['B']=='20' and r['group']=='tail')
                for k,prev in [('tail','after'),('full_only','only_before'),('beam_only','only_after')]:
                    assert row[k]==int(old[prev]),(name,ref,k,row,old)
            predictions[ref+'_'+kind]=good
            if ref=='G' or kind=='rerank':
                print(name,ref,kind,row['tail'],row['head'],row['full_only'],row['beam_only'],
                      [row['missing1'],row['missing2'],row['missing3']],row['overlap'],flush=True)
            records.append(row)
    np.savez_compressed(CACHE/(name+'_hits.npz'),tail=tail,**predictions)
    save(CACHE/(name+'_summary.csv'),records)
if __name__=='__main__':
    for n in (sys.argv[1:] or NAMES):
        replay(n)
