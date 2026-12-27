"""Qwen2.5-1.5B full-catalog evaluation. Run from the PopContrast repository."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

try:
    from experiments.benchmark.lcrec import Examples, tokenizer_and_codes, init_model
    from experiments.benchmark.common import seed_all, sha256
except ModuleNotFoundError:
    from experiments.review2026.lcrec import Examples, tokenizer_and_codes, init_model
    from experiments.review2026.common import seed_all, sha256


class Branch(DynamicCache):
    """Gather parent key/value states one layer at a time for sibling tokens."""
    def __init__(self, previous, parent, keep):
        super().__init__()
        self.previous = previous
        self.parent = parent
        self.keep = keep

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        k, v = self.previous[layer_idx]
        keys = torch.cat((k.index_select(0, self.parent), key_states), dim=-2)
        values = torch.cat((v.index_select(0, self.parent), value_states), dim=-2)
        if self.keep:
            return super().update(keys, values, layer_idx, cache_kwargs)
        return keys, values

    def get_seq_length(self, layer_idx=0):
        return self.previous.get_seq_length(layer_idx)


@torch.inference_mode()
def run(args):
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    seed_all(20260927)
    src = args.run
    ev = src/'evaluation'
    config = json.loads((src/'config.json').read_text())
    model_dir = config['base_model']
    adapter = src/'best_adapter'
    fingerprint = sha256(adapter/'adapter_model.safetensors')
    assert json.loads((ev/'config.json').read_text())['adapter_sha256'] == fingerprint
    data = dict(np.load(args.data))
    tokenizer, code = tokenizer_and_codes(model_dir, 3)
    assert config['sid_codes'] == code.tolist()
    bank = dict(np.load(ev/'sampled_history_scores.npz'))
    train = Examples(data, 'train', tokenizer, code, bank['indices'], 'compact')
    ids = data['legacy_test_idx'][:args.users]
    test = Examples(data, 'test', tokenizer, code, ids, 'compact')
    assert len(train)==32 and len(test)==args.users
    model = init_model(model_dir, tokenizer, code, str(adapter)).eval().float()
    model = model.merge_and_unload().eval()
    torch.backends.cuda.matmul.allow_tf32 = not args.ieee
    def gpu(a):
        return torch.as_tensor(a, device='cuda', dtype=torch.long)
    sid = train.item_ids
    one = np.unique(sid[:, 0])
    two, ix = np.unique(sid[:, :2], axis=0, return_inverse=True)
    ix = ix.ravel()
    first = gpu(one)
    parent = gpu(np.searchsorted(one,two[:,0]))
    second = gpu(two[:,1])
    assert len(sid)==12101 and len(two)==7689
    chunks = []
    for start in range(0, len(two), args.chunk):
        stop = min(start+args.chunk, len(two))
        select = np.flatnonzero((ix >= start) & (ix < stop))
        chunks.append((slice(start, stop), gpu(select), gpu(ix[select]-start),
                       gpu(sid[select,2])))
    args.out.mkdir(exist_ok=True, parents=True)
    metadata = dict(precision='float32' if args.ieee else 'float32 with TF32 matmul',
                    users=args.users, adapter_sha256=fingerprint, data_sha256=sha256(args.data),
                    chunk=args.chunk, torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    mf = args.out/'config.json'
    if mf.exists():
        assert json.loads(mf.read_text())==metadata
    else:
        mf.write_text(json.dumps(metadata,indent=2)+'\n')
    print('ready',metadata,'seconds',time.perf_counter()-t0, flush=True)
    # Each prefix is scored once. No normalization over a restricted vocabulary.
    def score(prompt, leaves):
        a = model(input_ids=gpu(prompt)[None], use_cache=True, logits_to_keep=1)
        l1 = a.logits[0,-1].log_softmax(-1)[first]
        cache = Branch(a.past_key_values, torch.zeros_like(first), True)
        b = model(input_ids=first[:,None], past_key_values=cache, use_cache=True)
        l2 = l1[parent] + b.logits[:,0].log_softmax(-1)[parent,second]
        if not leaves:
            return l1.cpu().numpy(), l2.cpu().numpy()
        scores = torch.empty(len(sid),device='cuda')
        # Use a standard cache view here. The saved first-token states include the prompt.
        base = DynamicCache()
        base.layers = cache.layers
        for sub,select,loc,tok in chunks:
            child = Branch(base,parent[sub],False)
            out = model(input_ids=second[sub,None], past_key_values=child, use_cache=True)
            scores[select] = l2[sub][loc] + out.logits[:,0].log_softmax(-1)[loc,tok]
            del out
        return l1.cpu().numpy(), l2.cpu().numpy(), scores.cpu().numpy()
    ref_file = args.out/'training.npz'
    if not ref_file.exists():
        refs = [score(train[i][0], i==0) for i in range(len(train))]
        err = np.abs(refs[0][2] - bank['scores'][0])
        print('training max/mean error',float(err.max()),float(err.mean()),flush=True)
        assert err.mean()<0.1
        np.savez(ref_file,one=np.stack([r[0] for r in refs]),two=np.stack([r[1] for r in refs]),
                 audit_max=err.max(),audit_mean=err.mean())
    start = time.perf_counter()
    candidates = dict(np.load(ev/'test_candidates.npz'))
    assert np.array_equal(ids,candidates['indices'][:len(ids)])
    for i in range(len(test)):
        f = args.out/f'row_{i:04}.npz'
        if f.exists():
            continue
        x,y,z = score(test[i][0],True)
        s,e = candidates['offsets'][i:i+2]
        err = np.abs(z[candidates['items'][s:e]]-candidates['raw'][s:e])
        assert np.isfinite(z).all() and err.mean()<0.1, (i,err.max(),err.mean())
        np.savez(f,one=x,two=y,items=z,audit_max=err.max(),audit_mean=err.mean())
        if i<3 or (i+1)%16==0:
            print('row',i+1, 's',round(time.perf_counter()-start,2),'err',float(err.max()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,default=Path('runs/lcrec_qwen1p5b_beauty_s1_compact'))
    p.add_argument('--data',type=Path,default=Path('results/benchmark/data/beauty.npz'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--users',type=int,default=512)
    p.add_argument('--chunk',type=int,default=8192)
    p.add_argument('--ieee',action='store_true')
    run(p.parse_args())
