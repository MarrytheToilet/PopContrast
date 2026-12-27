"""Run a real finite beam without reading the full-catalog score cache.
Compare ordinary post-ranking, terminal selection, and an offline continuation forecast.
"""
import csv, json, time, sys, math, statistics
from pathlib import Path
import numpy as np
import torch
from experiments.benchmark.common import load_model, tokens_for_histories, seed_all, sha256
from experiments.benchmark.search import encode
from prefix_select import structure

BASE=Path(__file__).resolve().parent

def layout(a):
    tree=structure(a)
    arrays=[]
    for i,(keys,idx,order,start) in enumerate(tree):
        rep=order[start]
        if i==0:
            children=[np.arange(len(keys))]
        else:
            parent=tree[i-1][1][rep]
            bounds=np.searchsorted(parent,np.arange(len(tree[i-1][0])+1))
            children=[np.arange(l,r) for l,r in zip(bounds[:-1],bounds[1:])]
        arrays.append((keys,rep,children))
    return arrays,[x for x in np.split(tree[2][2],tree[2][3][1:])]

@torch.inference_mode()
def decode(model,a,arrays,items,h,tilt,bonuses,mode,beam=20):
    """All prefix bonuses are ephemeral. Only raw scores are propagated."""
    x,mask=tokens_for_histories(h[None],a,'cuda')
    enc=encode(model,x,mask)
    parent,base=np.zeros(1,'i'),np.zeros(1)
    route=[]
    for d,(tokens,rep,children) in enumerate(arrays):
        ids=np.zeros((len(parent),d+1),'int64')
        if d: ids[:,1:]=arrays[d-1][0][parent]
        out=model(encoder_outputs=(enc.expand(len(parent),-1,-1),),
                  attention_mask=mask.expand(len(parent),-1),
                  decoder_input_ids=torch.as_tensor(ids,device='cuda'),use_cache=False)
        logp=out.logits[:,-1].float().log_softmax(-1).cpu().numpy()
        child=[children[i] for i in parent]
        owner=np.repeat(np.arange(len(child)),[len(q) for q in child])
        idx=np.concatenate(child)
        raw=base[owner]+logp[owner,tokens[idx,-1]]
        ranking=raw
        if mode!='rerank' and d==2: ranking=raw+tilt[rep[idx]]
        if mode=='forecast' and d<2: ranking=raw+bonuses[d][idx]
        keep=np.lexsort((idx,-ranking))[:beam]
        parent,base=idx[keep],raw[keep]
        route.append(parent)
    ids=np.concatenate([items[p] for p in parent])
    values=np.repeat(base,[len(items[p]) for p in parent])+tilt[ids]
    ok=~np.isin(ids,h)
    ids,values=ids[ok],values[ok]
    return ids[np.lexsort((ids,-values))[:10]],route

def run(name,n):
    src=BASE/'input'/name
    assert sha256(src/'checkpoint.pt')==json.loads((BASE/'input/provenance.json').read_text())[name]['checkpoint']
    data=np.load(src/'inputs.npz')
    a,h=data['item_tokens'],data['test']
    model=load_model(src/'checkpoint.pt').eval()
    arrays,items=layout(a)
    g=np.load(src/'references.npz')['G'].astype('d')
    with (BASE/'input/validation.csv').open() as f:
        b=next(float(r['beta']) for r in csv.DictReader(f)
                if r['ref']=='G' and r['name']==name and r['chosen']=='1')
    tilt=-b*(g-g.mean())/g.std(ddof=1)
    p=BASE/'selected'
    offsets=np.load(p/(name+'_offsets.npz'))
    bonus=[offsets['G_forecast_'+str(i)] for i in (1,2)]
    check=dict(np.load(p/(name+'_test.npz')))
    rng=np.random.default_rng(5101)
    times={m:[] for m in ('rerank','terminal','forecast')}
    diff={m:[0,0] for m in times}
    answers={}
    for j in range(n+10):
        for mode in rng.permutation(list(times)):
            torch.cuda.synchronize()
            start=time.perf_counter()
            ids,route=decode(model,a,arrays,items,h[j],tilt,bonus,mode)
            torch.cuda.synchronize()
            if j>=10:times[mode].append(1000*(time.perf_counter()-start))
            key='G_forecast_' if mode=='forecast' else 'G_raw_'
            for depth in (0,1):
                diff[mode][depth]+=int(set(route[depth])!=set(check[key+str(depth+1)][j]))
            answers[mode+str(j)]=ids.tolist()
    out={'ms':times,'disagreements':diff,'top':answers}
    (BASE/(name+'_finite.json')).write_text(json.dumps(out))
    print(json.dumps([name,n,{k:[round(statistics.median(v),3),round(float(np.percentile(v,95)),3)] for k,v in times.items()},diff]),flush=True)

if __name__=='__main__':
    seed_all(0)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.35)
    for d in sys.argv[1:] or ['beauty','sports','toys','beauty_11','beauty_12']:
        run(d,128 if '_' not in d else 32)
