"""Check raw beam parity and compute the width-50 reference on the same requests."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from replay import load, CACHE,F, B, LOCK, prep, beam, hit, complete_list, save, NAMES,OLD,read

def pathfile(name,w):
    if name not in NAMES[:3] or (name=='sports' and w==50):return LOCK/f'{name}_w{w}.npz'
    if w==20:return B/'isd_confirmation'/name/'test_raw_candidates.npz'
    return B/'sigir_checks'/f'{name}_test_w{w}.npz'

def lists(name,w,h,m,tilt,y):
    src=np.load(pathfile(name,w))
    assert np.array_equal(src['targets'],y)
    ix=np.load(LOCK/'private_inputs'/name/'indices.npz')['test']
    assert np.array_equal(src['indices'],ix)
    count=np.diff(src['offsets'])
    ids=np.full((len(h),int(count.max())),-1,'i')
    row=np.repeat(np.arange(len(h)),count)
    ids[row,np.arange(len(row))-src['offsets'][row]]=src['items']
    owner=np.arange(len(h))[:,None]
    v=m[owner,ids]+tilt[ids]
    v[(ids<0)|((ids[:,:,None]==h[:,None,:]).any(2))]=-np.inf
    best=np.lexsort((ids,-v),axis=1)[:,:10]
    return np.where(np.isfinite(v[owner,best]),ids[owner,best],-1),ids

def audit(name):
    a,y,h,t,m,refs,weights=load(name)
    state=prep(a)
    z=refs['G'].astype('d')
    tilt=-weights['G']*(z-z.mean())/z.std(ddof=1)
    full=complete_list(m,tilt,h)
    routes=np.load(CACHE/(name+'_test.npz'))
    docs=[]
    k=138 if name in NAMES[:3] else 42
    finite={}
    for method in ['rerank','terminal','forecast','direct']:
        p='G_raw_2' if method in ('rerank','terminal') else 'G_'+method+'_2'
        pred,leaves=beam(state,routes[p],m,h,tilt,method!='rerank')
        for i,ids in enumerate(pred[:k]):
            if method!='direct':finite[method+str(i)]=ids[ids>=0].tolist()
        docs.append(pred)
    for w in [20,50]:
        top,ids=lists(name,w,h,m,tilt,y)
        good=hit(top,y)
        row=next(x for x in read(OLD/'locked.csv') if x['name']==name and x['ref']=='G'
                 and x['A']=='full' and x['B']==str(w) and x['group']=='tail')
        assert int((good&t).sum())==int(row['after'])
        if w==20:
            raw=top
            parity=int((docs[0]!=top).any(1).sum())
            assert np.array_equal(hit(docs[0],y),hit(top,y))
        else: docs.append(top)
    keep=[(full[:,:,None]==p[:,None,:]).any(2) for p in docs]
    row={'name':name,'raw_list_discrepancies':parity,'wide_tail':int((good&t).sum()),
        'wide_head':int((good&~t).sum()),'wide_agreement':int(keep[-1].sum()),
        'wide_exact':int(keep[-1].all(1).sum()),
        'forecast_better_lists':int((keep[2].sum(1)>keep[0].sum(1)).sum()),
        'forecast_worse_lists':int((keep[2].sum(1)<keep[0].sum(1)).sum())}
    data=np.load(CACHE/(name+'_hits.npz'))
    for comp in ['G_terminal','G_direct','G_best_raw']:
        x=data[comp];q=data['G_forecast']
        row[comp+'_gain']=int((q&~x&t).sum())
        row[comp+'_loss']=int((~q&x&t).sum())
    (CACHE/(name+"_local.json")).write_text(json.dumps(finite,sort_keys=True))
    fp=hashlib.sha256(json.dumps(finite,sort_keys=True).encode()).hexdigest()
    row.update(finite_examples=k,local_digest=fp)
    print(name,parity,fp,flush=True)
    save(CACHE/(name+'_audit.csv'),[row])

if __name__=='__main__':
    for name in sys.argv[1:] or NAMES: audit(name)
