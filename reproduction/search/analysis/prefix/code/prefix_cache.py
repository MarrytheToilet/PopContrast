"""Cache the unpruned prefix tree to evaluate many width-20 policies.
The cached tree is used only for replay. Deployment expands the surviving nodes.
Inputs contain no test labels. The full last step here is only for the offline bank.
"""
from pathlib import Path
import time
import json
import numpy as np
import torch
from experiments.benchmark.common import load_model, tokens_for_histories, sha256, seed_all
from experiments.benchmark.search import encode, score_items

ROOT=Path(__file__).resolve().parent
CHECKS=json.loads((ROOT/'input/provenance.json').read_text())
CACHE=ROOT/'cache'
CACHE.mkdir(exist_ok=True)
def tensor(x):
    return torch.as_tensor(x, device='cuda', dtype=torch.long)

def cache_select(m, owners):
    return tuple(tuple(tuple(t.index_select(0,owners) for t in pair)
                       for pair in layer) for layer in m)

@torch.inference_mode()
def cache(name):
    src=ROOT/'input'/name
    for f,k in [('checkpoint.pt','checkpoint'),('references.npz','references')]:
        assert sha256(src/f)==CHECKS[name][k]
    dest=CACHE/(name+'.npz')
    if dest.exists(): return
    model=load_model(src/'checkpoint.pt').eval()
    d=dict(np.load(src/'inputs.npz'))
    a=d['item_tokens']
    p2,lidx=np.unique(a[:,:2],axis=0,return_inverse=True)
    p1,parents=np.unique(p2[:,0],return_inverse=True)
    p1,p2,parents,leaf,idx=map(tensor,(p1,p2,parents.flatten(),a,lidx.flatten()))
    h=np.concatenate([d[k] for k in ('train','valid','test')])
    out1=np.empty((len(h),len(p1)),np.float32)
    out2=np.empty((len(h),len(p2)),np.float32)
    ref=np.empty((len(d['train']),len(a)),np.float32)
    assert len(ref)==512
    start=time.perf_counter()
    def step(x,mask,ids,mem=None):
        out=model(encoder_outputs=(x,),attention_mask=mask,decoder_input_ids=ids[:,None],
                  past_key_values=mem,use_cache=True)
        return out.logits[:,-1].float().log_softmax(-1),out.past_key_values
    # For the 512 histories use cached cross-attention views at the final step.
    for lo in range(0,len(h),8):
        n=min(8,len(h)-lo)
        x,mask=tokens_for_histories(h[lo:lo+n],a,'cuda')
        enc=encode(model,x,mask)
        root,m0=step(enc,mask,torch.zeros(n,device='cuda',dtype=torch.long))
        one=root[:,p1]
        who=torch.arange(n,device='cuda').repeat_interleave(len(p1))
        two,m1=step(enc[who],mask[who],p1.repeat(n),cache_select(m0,who))
        two=two.reshape(n,len(p1),-1)[:,parents,p2[:,1]]+one[:,parents]
        out1[lo:lo+n]=one.cpu().numpy()
        out2[lo:lo+n]=two.cpu().numpy()
        if lo<len(ref):
            for j in range(n):
                sel=parents+j*len(p1)
                mem=tuple(tuple(tuple(t.index_select(0,sel) if i==0 else
                    t[j*len(p1):j*len(p1)+1].expand(len(p2),*t.shape[1:])
                    for t in pair) for i,pair in enumerate(layer)) for layer in m1)
                last,_=step(enc[j:j+1].expand(len(p2),-1,-1),mask[j:j+1].expand(len(p2),-1),
                            p2[:,1],mem)
                v=two[j,idx]+last[idx,leaf[:,2]]
                if (lo+j)%128==0:
                    direct=score_items(model,enc[j:j+1],mask[j:j+1],leaf[::53].contiguous(),256)
                    assert (v[::53]-direct).abs().max().item()<1e-4
                ref[lo+j]=v.cpu().numpy()
                del mem,last,_
        del m1,m0
        if lo in [0,504] or (lo+8)%2000==0:
            print(name,lo+n,'seconds',round(time.perf_counter()-start,1),flush=True)
    refs=dict(np.load(src/'references.npz'))
    stats=dict(G=float(np.max(abs(ref.mean(0,dtype=np.float64)-refs['G']))),
               A=float(np.max(abs(np.log(np.exp(ref.astype('d')).mean(0))-refs['A']))))
    print(name,'reference max errors',stats,flush=True)
    assert stats['G']<.1 and stats['A']<1e-4 and np.isfinite(out2).all()
    np.savez(dest,one=out1,two=out2,ref=ref)
if __name__=='__main__':
    seed_all(0)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.45)
    print(torch.cuda.get_device_name(),torch.__version__,np.__version__,flush=True)
    for name in CHECKS: cache(name)
